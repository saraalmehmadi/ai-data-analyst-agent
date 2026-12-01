"""Session state: the dataset library, the active dataset/worksheet, and resetting the
analysis whenever the active data changes.

Dataset library ("My Datasets"):
- Every uploaded file is kept in the session, keyed by the SHA-256 of its content, so
  the same file is never listed twice and saved conversations can find it reliably.
- Each Excel workbook remembers its selected worksheet.
- Limits: at most MAX_LIBRARY_FILES files and MAX_LIBRARY_MB of file bytes in memory.
- Optionally (off by default) files are also saved on this computer (storage.DatasetStore)
  and restored after a restart.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from storage import DatasetStore
from tools import ToolError, file_type, list_sheets, load_file

from .local_access import local_feature_allowed

logger = logging.getLogger(__name__)

SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_sales.csv"
DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / ".local_datasets"

MAX_LIBRARY_FILES = 8
MAX_LIBRARY_MB = 300

# Keys with these prefixes survive a dataset change: the dataset library and uploader
# ("uploader"), user preferences ("pref_"), and a saved conversation waiting for its
# dataset ("keep_"). Everything else (chat, analysis context, filters, chart settings,
# widget values, current view) belongs to the old dataset and is cleared.
_PERSISTENT_PREFIXES = ("uploader", "pref_", "keep_")
LIBRARY_KEY = "uploader_library"      # {sha256: entry}
ACTIVE_KEY = "uploader_active"        # sha256 of the active file
SHEET_KEY = "uploader_sheet"          # worksheet picker of the active workbook
SAVE_DATASETS_KEY = "pref_save_datasets"


# ---------------------------------------------------------------------------
# Loading the active dataset
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False, max_entries=5)
def _load_bytes(data: bytes, name: str, sheet: str | None) -> pd.DataFrame:
    return load_file(data, name, sheet)


def set_dataset(data: bytes, name: str, sheet: str | None = None) -> bool:
    """Make this file/worksheet the active dataset. Returns False (keeping the old
    dataset and showing an error) if it cannot be loaded."""
    fingerprint = dataset_fingerprint(data, sheet)
    dataset_id = f"{fingerprint[:16]}|{name}|{sheet or ''}"
    if st.session_state.get("dataset_id") == dataset_id:
        return True
    try:
        df = _load_bytes(data, name, sheet)
    except ToolError as exc:
        where = f"'{name}' (sheet '{sheet}')" if sheet else f"'{name}'"
        st.session_state["load_error"] = f"Could not load {where}: {exc}"
        return False
    reset_state()
    st.session_state.update(df=df, dataset_name=name, dataset_sheet=sheet, dataset_id=dataset_id,
                            dataset_fingerprint=fingerprint)
    return True


def dataset_fingerprint(data: bytes, sheet: str | None) -> str:
    """Identifies the exact data, independent of the file name: SHA-256 of the file
    content plus the worksheet. Used to match saved conversations to datasets."""
    return f"{hashlib.sha256(data).hexdigest()}:{sheet or ''}"


def reset_state() -> None:
    for key in list(st.session_state.keys()):
        if not str(key).startswith(_PERSISTENT_PREFIXES):
            del st.session_state[key]


def get_df() -> pd.DataFrame | None:
    return st.session_state.get("df")


def get_filtered_df() -> pd.DataFrame | None:
    return st.session_state.get("filtered_df")


# ---------------------------------------------------------------------------
# Dataset library
# ---------------------------------------------------------------------------

def library() -> dict:
    return st.session_state.setdefault(LIBRARY_KEY, {})


def active_entry() -> dict | None:
    return library().get(st.session_state.get(ACTIVE_KEY))


def add_to_library(data: bytes, name: str) -> dict | None:
    """Add a file (deduplicated by content). Returns the entry, or None on error."""
    digest = hashlib.sha256(data).hexdigest()
    entries = library()
    if digest in entries:
        entry = entries[digest]
        entry["data"] = entry["data"] or data
        entry["added"] = time.time()
        return entry
    try:
        kind = file_type(data, name)
        sheets = list_sheets(data) if kind == "xlsx" else []
    except ToolError as exc:
        st.session_state["load_error"] = f"Could not load '{name}': {exc}"
        return None
    entry = {"id": digest, "name": name, "kind": kind, "data": data, "sheets": sheets,
             "sheet": sheets[0] if sheets else None, "size": len(data), "rows": None,
             "cols": None, "saved": False, "added": time.time()}
    entries[digest] = entry
    if dataset_saving_enabled():
        save_entry(entry, quiet=True)
    _enforce_limits()
    return entries.get(digest)


def activate(digest: str, sheet: str | None = None) -> bool:
    """Switch to a library dataset (and worksheet). Starts a fresh analysis session."""
    entry = library().get(digest)
    if entry is None:
        return False
    sheet = sheet or entry["sheet"] or (entry["sheets"][0] if entry["sheets"] else None)
    if entry["kind"] == "xlsx" and sheet not in entry["sheets"]:
        st.session_state["load_error"] = f"Worksheet '{sheet}' not found in '{entry['name']}'."
        return False
    data = entry_bytes(entry)
    if data is None or not set_dataset(data, entry["name"], sheet):
        if st.session_state.get(ACTIVE_KEY) == digest:
            st.session_state[SHEET_KEY] = entry["sheet"]  # picker shows the sheet still loaded
        return False
    df = get_df()
    entry.update(sheet=sheet, rows=len(df), cols=df.shape[1])
    st.session_state[ACTIVE_KEY] = digest
    st.session_state[SHEET_KEY] = sheet
    return True


def entry_bytes(entry: dict) -> bytes | None:
    """File bytes of a library entry, reloading (and re-verifying) a saved copy if needed."""
    if entry["data"] is None and entry["saved"]:
        store = dataset_store()
        try:
            entry["data"] = store.load(entry["id"]) if store else None
        except (KeyError, ValueError, OSError) as exc:
            st.session_state["load_error"] = f"Could not reopen '{entry['name']}': {exc}"
            return None
        _enforce_limits(keep=entry["id"])
    return entry["data"]


def remove_dataset(digest: str) -> None:
    """Remove a dataset from the list (a saved copy on this computer is kept)."""
    if st.session_state.get(ACTIVE_KEY) == digest:
        clear_dataset()
    library().pop(digest, None)


def clear_dataset() -> None:
    """Close the active dataset (it stays in My Datasets)."""
    st.session_state.pop(ACTIVE_KEY, None)
    st.session_state.pop(SHEET_KEY, None)
    _empty_uploader()
    reset_state()


def find_by_fingerprint(fingerprint: str) -> tuple[str, str | None] | None:
    """(digest, sheet) of a library dataset matching a saved conversation, if any."""
    digest, _, sheet = (fingerprint or "").partition(":")
    entry = library().get(digest)
    if entry is None:
        return None
    sheet = sheet or None
    if (entry["kind"] == "xlsx") != (sheet is not None) or (sheet and sheet not in entry["sheets"]):
        return None
    return digest, sheet


def _enforce_limits(keep: str | None = None) -> None:
    """Keep the library within the file-count and memory limits.

    Files saved on this computer just drop their bytes (reloaded on demand); others
    are removed, oldest first. The active dataset is never touched.
    """
    entries = library()
    protected = {st.session_state.get(ACTIVE_KEY), keep}

    def total_mb():
        return sum(len(e["data"] or b"") for e in entries.values()) / (1024 * 1024)

    for entry in sorted(entries.values(), key=lambda e: e["added"]):
        if len(entries) <= MAX_LIBRARY_FILES and total_mb() <= MAX_LIBRARY_MB:
            break
        if entry["id"] in protected:
            continue
        if entry["saved"] and len(entries) <= MAX_LIBRARY_FILES:
            entry["data"] = None
        else:
            entries.pop(entry["id"])


# ---------------------------------------------------------------------------
# Upload, worksheet, and sample callbacks
# ---------------------------------------------------------------------------

def uploader_key() -> str:
    return f"uploader_{st.session_state.get('uploader_version', 0)}"


def on_upload(key: str | None = None) -> None:
    """Callback for a file uploader: add the file to My Datasets and switch to it."""
    uploaded = st.session_state.get(key or uploader_key())
    if uploaded is None:
        return
    known = hashlib.sha256(uploaded.getvalue()).hexdigest() in library()
    entry = add_to_library(uploaded.getvalue(), uploaded.name)
    if entry and activate(entry["id"]):
        _empty_uploader()  # the file is in My Datasets; clear the upload box
        st.toast(f"Switched to {entry['name']}" if known else f"Added {entry['name']}",
                 icon=":material/check_circle:")


def on_sheet_change() -> None:
    """Callback for the worksheet picker: load the chosen sheet (resets the analysis)."""
    digest = st.session_state.get(ACTIVE_KEY)
    if digest:
        activate(digest, st.session_state.get(SHEET_KEY))


def load_sample() -> None:
    entry = add_to_library(SAMPLE_PATH.read_bytes(), SAMPLE_PATH.name)
    if entry:
        activate(entry["id"])


def _empty_uploader() -> None:
    # Giving the uploader a new key shows it empty again.
    st.session_state["uploader_version"] = st.session_state.get("uploader_version", 0) + 1


# ---------------------------------------------------------------------------
# Optional local dataset storage
# ---------------------------------------------------------------------------

def dataset_storage_allowed() -> bool:
    return local_feature_allowed("LOCAL_DATASET_STORAGE")


@st.cache_resource(show_spinner=False)
def _open_dataset_store(path: str) -> DatasetStore | None:
    try:
        return DatasetStore(path)
    except OSError:
        logger.exception("Local dataset folder could not be opened")
        return None


def dataset_store() -> DatasetStore | None:
    if not dataset_storage_allowed():
        return None
    return _open_dataset_store(os.environ.get("LOCAL_DATASET_DIR") or str(DEFAULT_DATASET_DIR))


def dataset_saving_enabled() -> bool:
    return dataset_store() is not None and bool(st.session_state.get(SAVE_DATASETS_KEY, False))


def save_entry(entry: dict, quiet: bool = False) -> None:
    store = dataset_store()
    if store and entry["data"] is not None:
        try:
            store.save(entry["data"], entry["name"], entry["kind"], entry["sheets"])
            entry["saved"] = True
            if not quiet:
                st.toast(f"Saved {entry['name']} on this computer", icon=":material/save:")
        except OSError:
            logger.exception("Could not save dataset")
            st.toast(f"'{entry['name']}' could not be saved on this computer.", icon=":material/error:")


def on_toggle_dataset_saving() -> None:
    """Turning saving on also saves the datasets already in the list."""
    if st.session_state.get(SAVE_DATASETS_KEY):
        for entry in library().values():
            if not entry["saved"]:
                save_entry(entry, quiet=True)
        st.toast("Datasets will be saved on this computer", icon=":material/save:")


def delete_saved_copy(digest: str) -> None:
    store = dataset_store()
    if store:
        store.delete(digest)
    entry = library().get(digest)
    if entry:
        entry["saved"] = False
        if entry["data"] is None:
            library().pop(digest, None)
    st.toast("Saved copy deleted", icon=":material/delete:")


def delete_all_saved_datasets() -> None:
    store = dataset_store()
    if store:
        store.clear()
    for digest, entry in list(library().items()):
        entry["saved"] = False
        if entry["data"] is None:
            library().pop(digest, None)
    st.session_state[SAVE_DATASETS_KEY] = False
    st.toast("All saved datasets deleted", icon=":material/delete:")


def init_library() -> None:
    """Once per session: list datasets saved on this computer (bytes load on demand)."""
    if st.session_state.get("uploader_library_ready"):
        return
    st.session_state["uploader_library_ready"] = True
    store = dataset_store()
    if not store:
        return
    entries = library()
    for saved in store.list()[:MAX_LIBRARY_FILES]:
        entries.setdefault(saved["id"], {
            "id": saved["id"], "name": saved["name"], "kind": saved["kind"], "data": None,
            "sheets": saved["sheets"], "sheet": saved["sheets"][0] if saved["sheets"] else None,
            "size": saved["size"], "rows": None, "cols": None, "saved": True,
            "added": saved["saved_at"],
        })
