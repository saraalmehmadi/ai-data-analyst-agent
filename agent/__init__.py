"""Gemini-powered data analyst agent.

The agent turns a question into calls to registered, tested analysis tools
(see tool_registry.py). It never runs AI-generated code.
"""

from .gemini_agent import AgentReply, DataAnalystAgent, create_client, is_arabic
from .memory import ConversationMemory
from .schema import build_schema_summary, column_role
from .tool_registry import TOOLS, Artifact, ToolExecutor, tool_declarations

__all__ = [
    "TOOLS", "AgentReply", "Artifact", "ConversationMemory", "DataAnalystAgent",
    "ToolExecutor", "build_schema_summary", "column_role", "create_client", "is_arabic",
    "tool_declarations",
]
