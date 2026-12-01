"""Gemini agent with native function calling and a bounded tool loop."""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, field

import pandas as pd
from google import genai
from google.genai import errors, types

from .grounding import reply_language, ungrounded_numbers
from .memory import ConversationMemory
from .prompts import build_system_prompt, build_user_message
from .schema import build_schema_summary
from .tool_registry import Artifact, ToolExecutor, tool_declarations

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
MAX_ROUNDS = 6              # model <-> tools round trips per question
MAX_CALLS_PER_ROUND = 5
MAX_QUESTION_CHARS = 2000

_ARABIC = re.compile(r"[\u0600-\u06FF]")
RETRY_CODES = {429, 500, 503}

MESSAGES = {
    "no_key": ("The AI Assistant is not configured. Add GEMINI_API_KEY to your .env file "
               "and restart the app.",
               "المساعد الذكي غير مهيأ. أضف GEMINI_API_KEY إلى ملف ‎.env ثم أعد تشغيل التطبيق."),
    "rate_limit": ("The AI service is busy or the usage limit was reached. Please wait a "
                   "moment and try again.",
                   "خدمة الذكاء الاصطناعي مشغولة أو تم بلوغ حد الاستخدام. انتظر قليلاً ثم حاول مرة أخرى."),
    "auth": ("The AI service rejected the API key. Please check GEMINI_API_KEY.",
             "رفضت خدمة الذكاء الاصطناعي مفتاح الـ API. تحقق من GEMINI_API_KEY."),
    "unavailable": ("The AI service is temporarily unavailable. Please try again shortly.",
                    "خدمة الذكاء الاصطناعي غير متاحة مؤقتاً. حاول مرة أخرى بعد قليل."),
    "bad_request": ("The AI service could not process this request. Try rephrasing the question.",
                    "تعذر على خدمة الذكاء الاصطناعي معالجة الطلب. جرّب صياغة السؤال بشكل مختلف."),
    "unexpected": ("Something went wrong while analysing your question. Please try again.",
                   "حدث خطأ أثناء تحليل سؤالك. حاول مرة أخرى."),
    "too_many_steps": ("This question needed too many analysis steps. Try asking a simpler "
                       "or more specific question.",
                       "احتاج هذا السؤال خطوات تحليل كثيرة. جرّب سؤالاً أبسط أو أكثر تحديداً."),
    "empty": ("I could not produce an answer. Please rephrase the question.",
              "لم أتمكن من تقديم إجابة. حاول إعادة صياغة السؤال."),
    "too_long": ("The question is too long. Please shorten it.",
                 "السؤال طويل جداً. يرجى اختصاره."),
}


def is_arabic(text: str) -> bool:
    return bool(_ARABIC.search(text or ""))


def message(key: str, question: str = "") -> str:
    english, arabic = MESSAGES[key]
    return arabic if reply_language(question) == "Arabic" else english


@dataclass
class AgentReply:
    text: str
    artifacts: list[Artifact] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)   # name, arguments, status (for tests/debugging)
    error: bool = False
    unverified_numbers: list[str] = field(default_factory=list)  # numbers no tool produced
    data_caution: bool = False   # dataset looks like a report/dashboard, not a flat table
    language: str = "English"


def create_client() -> genai.Client | None:
    """Create a Gemini client from GEMINI_API_KEY, or None if it is not set."""
    api_key = os.environ.get("GEMINI_API_KEY")
    return genai.Client(api_key=api_key) if api_key else None


class DataAnalystAgent:
    def __init__(self, client, model: str | None = None, max_rounds: int = MAX_ROUNDS,
                 retry_delay: float = 2.0):
        self.client = client
        self.model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
        self.max_rounds = max_rounds
        self.retry_delay = retry_delay

    def ask(
        self,
        question: str,
        df: pd.DataFrame,
        memory: ConversationMemory,
        dataset_name: str = "dataset",
        ui_filtered_df: pd.DataFrame | None = None,
    ) -> AgentReply:
        question = (question or "").strip()
        if not question:
            return AgentReply(message("empty"), error=True)
        if len(question) > MAX_QUESTION_CHARS:
            return AgentReply(message("too_long", question), error=True)
        if self.client is None:
            return AgentReply(message("no_key", question), error=True)

        schema = build_schema_summary(df, dataset_name)
        language = reply_language(question)
        executor = ToolExecutor(df, ui_filtered_df, dataset_name, language)
        config = types.GenerateContentConfig(
            system_instruction=build_system_prompt(schema),
            tools=[types.Tool(function_declarations=tool_declarations())],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        contents = _history(memory)
        contents.append(types.Content(
            role="user",
            parts=[types.Part.from_text(text=build_user_message(
                question, memory.context_payload(), language))],
        ))

        reply = AgentReply(text="", language=language, data_caution=not schema["flat_table"])
        contexts: list[dict] = []
        sources: list = [question, schema, *(answer for _, answer in memory.turns)]
        try:
            for _ in range(self.max_rounds):
                response = self._generate(contents, config)
                calls = response.function_calls or []
                if not calls:
                    reply.text = (_response_text(response) or "").strip() or message("empty", question)
                    reply.error = not _response_text(response)
                    break
                # Keep the model's turn as-is (it carries Gemini's thought signatures).
                contents.append(response.candidates[0].content)
                parts = []
                for call in calls[:MAX_CALLS_PER_ROUND]:
                    outcome = executor.execute(call.name, call.args or {})
                    sources.append(outcome.result)
                    reply.tool_calls.append({"name": call.name, "arguments": dict(call.args or {}),
                                             "status": outcome.result.get("status")})
                    reply.artifacts.extend(outcome.artifacts)
                    if outcome.context:
                        contexts.append(outcome.context)
                    part = types.Part.from_function_response(name=call.name, response=outcome.result)
                    if call.id:
                        part.function_response.id = call.id
                    parts.append(part)
                for call in calls[MAX_CALLS_PER_ROUND:]:
                    parts.append(types.Part.from_function_response(
                        name=call.name,
                        response={"status": "error", "message": "Too many tool calls in one step."}))
                contents.append(types.Content(role="user", parts=parts))
            else:
                return AgentReply(message("too_many_steps", question), reply.artifacts,
                                  reply.tool_calls, error=True)
        except errors.APIError as exc:
            logger.warning("Gemini API error %s: %s", exc.code, exc.status)
            return AgentReply(message(_error_key(exc), question), error=True,
                              tool_calls=reply.tool_calls)
        except Exception:
            logger.exception("Agent failed")
            return AgentReply(message("unexpected", question), error=True,
                              tool_calls=reply.tool_calls)

        if not reply.error:
            # Numbers that no tool produced are flagged to the user, not hidden.
            reply.unverified_numbers = ungrounded_numbers(reply.text, sources)
            if reply.unverified_numbers:
                logger.warning("Answer contains unverified numbers: %s", reply.unverified_numbers)
            memory.add_turn(question, reply.text)
            memory.record(contexts)
        return reply


    def _generate(self, contents, config):
        """Call Gemini, retrying once after a short pause on rate limits or server errors."""
        try:
            return self.client.models.generate_content(
                model=self.model, contents=contents, config=config)
        except errors.APIError as exc:
            if exc.code not in RETRY_CODES:
                raise
            time.sleep(self.retry_delay)
            return self.client.models.generate_content(
                model=self.model, contents=contents, config=config)


def _history(memory: ConversationMemory) -> list[types.Content]:
    contents = []
    for question, answer in memory.turns:
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=question)]))
        contents.append(types.Content(role="model", parts=[types.Part.from_text(text=answer)]))
    return contents


def _response_text(response) -> str:
    """Join the text parts of a response (ignores thought parts)."""
    try:
        parts = response.candidates[0].content.parts or []
    except (AttributeError, IndexError, TypeError):
        return ""
    return "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False))


def _error_key(exc: errors.APIError) -> str:
    if exc.code == 429:
        return "rate_limit"
    if exc.code in (401, 403):
        return "auth"
    if exc.code is not None and exc.code >= 500:
        return "unavailable"
    if exc.code == 400 and "API key" in str(exc.message or ""):
        return "auth"
    return "bad_request"
