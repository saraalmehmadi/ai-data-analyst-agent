"""Decides whether local (on-this-computer) storage features may be used.

Local storage has no user accounts, so it is only safe for a single person running the
app on their own computer. Each feature has an environment variable:

- "auto" (default): allowed only when the app is opened via localhost.
- "on": always allowed (only for single-user installations).
- "off": never allowed.
"""

from __future__ import annotations

import os

import streamlit as st

_ON = ("on", "true", "1", "yes")
_OFF = ("off", "false", "0", "no")


def local_feature_allowed(env_var: str) -> bool:
    mode = os.environ.get(env_var, "auto").strip().lower()
    if mode in _ON:
        return True
    if mode in _OFF:
        return False
    try:
        host = (st.context.headers.get("Host") or "").strip().lower()
    except Exception:
        return False
    host = host[1:host.index("]")] if host.startswith("[") and "]" in host else host.split(":")[0]
    return host in ("localhost", "127.0.0.1", "::1")
