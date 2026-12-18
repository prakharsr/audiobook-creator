"""
Audiobook Creator
Copyright (C) 2025 Prakhar Sharma

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import re
import os
import time
import json
import asyncio
import hashlib
import random
import traceback
import itertools
from typing import Any, List, Dict, Set, Tuple, Optional, Literal
from pydantic import BaseModel, Field
from pydantic_ai import Agent, NativeOutput
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from utils.llm_utils import (
    LlamaCppCompatibleChatModel,
    build_model_settings,
    is_schema_reasoning_enabled,
)
from utils.llm_settings import (
    LLM_REASONING_EFFORT,
    LLM_REASONING_EFFORT_SPEAKER_MATCHING,
    LLM_SCHEMA_REASONING_FIELDS,
    MAX_CONTEXT_WINDOW,
    MAX_BATCH_TOKENS,
    MAX_CONTEXT_TOKENS_PER_DIRECTION,
    MAX_CONTEXT_LINES,
    NAME_MAX_EDIT_DISTANCE,
    NAME_ABBREVIATION_MIN_TOKEN_LENGTH,
    CHAR_ID_CHECKPOINT_FLUSH_EVERY,
    CHAR_ID_BATCH_MAX_ATTEMPTS,
    CHAR_ID_BATCH_RETRY_BASE_DELAY_S,
    CHAR_ID_BATCH_RETRY_MAX_DELAY_S,
    deterministic_rng_seed,
)
from utils.prompts import (
    CHARACTER_EXTRACTION_PROMPT_VERSION as _CHARACTER_EXTRACTION_PROMPT_VERSION,
    DISAMBIGUATION_PROMPT_VERSION as _DISAMBIGUATION_PROMPT_VERSION,
    DISAMBIGUATION_SYSTEM_PROMPT as _DISAMBIGUATION_SYSTEM_PROMPT,
    CHARACTER_CONSOLIDATION_PROMPT_VERSION as _CONSOLIDATION_PROMPT_VERSION,
    render_character_extraction_system,
    render_character_consolidation_system,
    render_character_consolidation_user,
    render_character_extraction_user,
    render_speaker_matching_system,
    render_speaker_matching_user,
    DISAMBIGUATION_USER_HEADER_TEMPLATE,
    DISAMBIGUATION_OCCURRENCE_IN_BOOK,
    DISAMBIGUATION_OCCURRENCE_NOT_IN_BOOK,
    DISAMBIGUATION_CANDIDATE_TEMPLATE,
    DISAMBIGUATION_USER_SENTENCES_OPEN,
    DISAMBIGUATION_USER_SENTENCES_CLOSE,
    DISAMBIGUATION_USER_CANDIDATES_OPEN,
    DISAMBIGUATION_USER_CANDIDATES_CLOSE,
    DISAMBIGUATION_USER_TAIL,
)
from utils.file_utils import empty_file, write_json_to_file
import tiktoken
from dotenv import load_dotenv

load_dotenv()

# ── Resumable checkpoint for the two-pass run ────────────────────────────────
# Both passes take hours, so progress is persisted to two gitignored artifacts
# and a crash/power cut loses at most a small amount of work:
#   char_id_checkpoint.json        – small meta file, atomically rewritten after
#                                    every completed Pass 1 batch and every
#                                    consolidated character (Pass 2's full input
#                                    is the character_map inside it)
#   speaker_attributed_book.jsonl  – Pass 2 output, one line appended per item
#                                    and fsynced every CHAR_ID_CHECKPOINT_FLUSH_EVERY items
# A resume is exact: the fingerprint below hashes everything that determines
# the run, so any change (book text, model, config, prompts, pipeline logic)
# invalidates the old checkpoint and forces a fresh run.
CHAR_ID_CHECKPOINT_VERSION = "4"  # bump on any pipeline-logic change
CHAR_ID_CHECKPOINT_META_FILE = "char_id_checkpoint.json"


def char_id_fingerprint(text: str, model_name: str) -> str:
    """sha256 over everything that determines this run's output.

    Keyed the same way an LLM-response cache key is: any change (book text,
    model, batch/context sizes, sampling params, reasoning effort, schema
    flags, system prompt, pipeline version) changes the hash, so a stale
    checkpoint is a natural miss rather than a manual invalidation.

    The two `model_settings` entries carry more than the sampling values their
    name suggests: `build_model_settings` puts `LLM_TIMEOUT` in that dict
    (utils/llm_utils.py), so a timeout is hashed here by inclusion and nothing
    in this payload names it. Worth stating beside the payload because the
    consequence reads like a bug when it is hit - raising `LLM_TIMEOUT` to get
    past a slow endpoint changes the fingerprint, so the next run re-extracts
    every character map with no prompt, model or book moved to explain it. The
    key is kept rather than filtered out: a filtered copy would have to be
    maintained by hand beside `build_model_settings`, and the day it drifted it
    would let a real sampling change reuse an old map in silence, which is the
    failure this hash exists to prevent.
    """
    payload = {
        "version": CHAR_ID_CHECKPOINT_VERSION,
        "text": text,
        "model": model_name,
        "max_batch_tokens": MAX_BATCH_TOKENS,
        "max_context_tokens_per_direction": MAX_CONTEXT_TOKENS_PER_DIRECTION,
        "max_context_lines": MAX_CONTEXT_LINES,
        "model_settings": build_model_settings("deterministic"),
        "model_settings_speaker_matching": build_model_settings(
            "deterministic", reasoning_effort=LLM_REASONING_EFFORT_SPEAKER_MATCHING
        ),
        "llm_reasoning_effort": LLM_REASONING_EFFORT,
        "llm_reasoning_effort_speaker_matching": LLM_REASONING_EFFORT_SPEAKER_MATCHING,
        "llm_schema_reasoning_fields": LLM_SCHEMA_REASONING_FIELDS,
        "extraction_prompt_version": _CHARACTER_EXTRACTION_PROMPT_VERSION,
        "system_prompt": _CHARACTER_EXTRACTION_SYSTEM_PROMPT,
        "disambiguation_system_prompt": _DISAMBIGUATION_SYSTEM_PROMPT,
        "consolidation_prompt_version": _CONSOLIDATION_PROMPT_VERSION,
        "consolidation_system_prompt": _CONSOLIDATION_SYSTEM_PROMPT,
        "name_max_edit_distance": NAME_MAX_EDIT_DISTANCE,
        "name_abbreviation_min_token_length": NAME_ABBREVIATION_MIN_TOKEN_LENGTH,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def save_char_id_checkpoint(
    fingerprint: str,
    *,
    pass1_done_batches: int,
    pass1_total_batches: int,
    pass1_complete: bool,
    character_map: Dict[str, Dict],
    consolidation_done: Optional[List[str]] = None,
    consolidation_complete: bool = False,
    pass1_failed_batches: Optional[List[int]] = None,
) -> None:
    """Atomically persist run progress (tmp + os.replace, same pattern as
    PipelineTaskRunner._save_state). Called after each completed Pass 1 batch
    and after each consolidated character. The consolidation fields default to
    (empty, incomplete) so Pass 1 batch saves reset them correctly.
    pass1_failed_batches holds the 0-based indices of batches whose extraction
    failed after the bounded retry budget; a resume re-executes exactly those."""
    meta = {
        "fingerprint": fingerprint,
        "pass1_done_batches": pass1_done_batches,
        "pass1_total_batches": pass1_total_batches,
        "pass1_complete": pass1_complete,
        "character_map": character_map,
        "consolidation_done": consolidation_done if consolidation_done is not None else [],
        "consolidation_complete": consolidation_complete,
        "pass1_failed_batches": list(pass1_failed_batches) if pass1_failed_batches is not None else [],
        "updated_at": time.time(),
    }
    tmp_path = CHAR_ID_CHECKPOINT_META_FILE + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())  # persist the meta content before the rename (vs power loss)
    os.replace(tmp_path, CHAR_ID_CHECKPOINT_META_FILE)


def _load_char_id_meta() -> Optional[dict]:
    """Read the meta file; None if absent or unparseable."""
    if not os.path.exists(CHAR_ID_CHECKPOINT_META_FILE):
        return None
    try:
        with open(CHAR_ID_CHECKPOINT_META_FILE, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    required = ("fingerprint", "pass1_done_batches", "pass1_total_batches", "pass1_complete", "character_map")
    if not isinstance(meta, dict) or not all(key in meta for key in required):
        return None
    return meta


def _read_pass2_jsonl_prefix():
    """Read speaker_attributed_book.jsonl as the Pass 2 resume prefix.

    A torn trailing line (power cut mid-write) is dropped - exactly that item
    gets re-done on resume. Any parse failure earlier in the file means the
    file is corrupt and the checkpoint is unusable (fresh start).

    Returns (entries, n_nonempty_lines, ok).
    """
    path = "speaker_attributed_book.jsonl"
    if not os.path.exists(path):
        return [], 0, True
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    lines = [line for line in raw.split("\n") if line.strip()]
    entries = []
    for i, line in enumerate(lines):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            if i < len(lines) - 1:
                return entries, len(lines), False
            # Torn trailing line: drop it; that item is re-done on resume.
            continue
        # Every durable line is a {"speaker", "line"} dict (we are the sole
        # writer). A parseable line that isn't - a scalar, or a dict missing
        # those keys - is corrupt data, not a torn write, and makes the
        # checkpoint unusable (fresh start).
        if not isinstance(entry, dict) or "line" not in entry or "speaker" not in entry:
            return entries, len(lines), False
        entries.append(entry)
    return entries, len(lines), True


def load_char_id_checkpoint(text: str, model_name: str) -> Optional[dict]:
    """Verify the existing checkpoint against the current run and return it,
    or None when absent / mismatched / corrupt (callers then start fresh).

    A resume is exact only when the fingerprint still matches (same book text,
    model, and config) and the persisted state is internally consistent:
    meta parses, Pass 1 done-batch count is sane, and the jsonl prefix length
    is bounded by the total item count. On success the returned meta carries
    a derived 'line_map_prefix' (the jsonl prefix) used as the initial Pass 2
    state.
    """
    meta = _load_char_id_meta()
    if meta is None:
        return None
    if meta["fingerprint"] != char_id_fingerprint(text, model_name):
        return None
    # New fields read with defaults (the fingerprint already invalidates any
    # meta written before the consolidation stage existed). pass1_failed_batches
    # defaults to [] so a meta written before the field existed stays valid and
    # behaviour-identical (no checkpoint version bump needed for it).
    meta["consolidation_done"] = meta.get("consolidation_done", [])
    meta["consolidation_complete"] = meta.get("consolidation_complete", False)
    meta["pass1_failed_batches"] = list(meta.get("pass1_failed_batches", []))
    done = meta["pass1_done_batches"]
    total = meta["pass1_total_batches"]
    if not (isinstance(done, int) and isinstance(total, int) and 0 <= done <= total):
        return None
    prefix, n_lines, ok = _read_pass2_jsonl_prefix()
    if not ok:
        return None
    if not meta["pass1_complete"]:
        # Pass 2 has not started, so the jsonl must be empty (fresh runs clear
        # it and Pass 2 is the only writer of it).
        if n_lines:
            return None
        return meta
    total_items = len(preprocess_text_into_lines(text))
    if len(prefix) > total_items:
        return None
    meta["line_map_prefix"] = prefix
    return meta


def clear_char_id_checkpoint() -> None:
    """Delete checkpoint state for a fresh run: drop the meta file and empty
    the Pass 2 jsonl so the new run cannot inherit stale lines."""
    if os.path.exists(CHAR_ID_CHECKPOINT_META_FILE):
        os.remove(CHAR_ID_CHECKPOINT_META_FILE)
    empty_file("speaker_attributed_book.jsonl")


def get_char_id_checkpoint_summary(model_name: str) -> Optional[dict]:
    """UI-facing checkpoint summary, called while the step is
    interrupted/failed, and while a completed run's checkpoint still records
    failed Pass 1 batches (the Resume row). Returns None when no checkpoint
    exists at all (nothing to resume); otherwise {resumable, stage, detail,
    pct, reason} - the resumable branches also carry pass1_failed_count.
    """
    if not os.path.exists("converted_book.txt"):
        return None
    with open("converted_book.txt", "r", encoding="utf-8") as f:
        text = f.read()
    checkpoint = load_char_id_checkpoint(text, model_name)
    if checkpoint is None:
        if _load_char_id_meta() is None:
            return None
        return {
            "resumable": False,
            "stage": "unknown",
            "detail": "",
            "pct": 0.0,
            "reason": "Checkpoint does not match the current book text or LLM config (or is corrupt) - start a fresh run.",
        }
    total_items = len(preprocess_text_into_lines(text))
    failed = checkpoint.get("pass1_failed_batches", [])
    if checkpoint["pass1_complete"]:
        if not checkpoint["consolidation_complete"]:
            total_chars = sum(1 for k in checkpoint["character_map"] if k not in ("narrator", "unknown"))
            n = len(checkpoint["consolidation_done"])
            detail = f"Consolidating descriptions: {n}/{total_chars} characters"
            pct = (100.0 * n / total_chars) if total_chars else 0.0
            stage = "consolidation"
        else:
            n = len(checkpoint["line_map_prefix"])
            detail = f"Pass 2: {n}/{total_items} lines"
            pct = (100.0 * n / total_items) if total_items else 0.0
            stage = "pass2"
        if failed:
            detail += f" ({len(failed)} failed Pass 1 batch(es) pending retry)"
        return {
            "resumable": True,
            "stage": stage,
            "detail": detail,
            "pct": pct,
            "pass1_failed_count": len(failed),
            "reason": None,
        }
    done = checkpoint["pass1_done_batches"]
    total = checkpoint["pass1_total_batches"]
    detail = f"Pass 1: {done}/{total} batches"
    if failed:
        detail += f" ({len(failed)} failed - will retry on resume)"
    return {
        "resumable": True,
        "stage": "pass1",
        "detail": detail,
        "pct": (100.0 * done / total) if total else 0.0,
        "pass1_failed_count": len(failed),
        "reason": None,
    }


def get_recorded_pass1_failures() -> List[int]:
    """The 0-based Pass 1 batch indices recorded as failed in the current
    checkpoint meta, or [] when no checkpoint exists / none recorded failures.
    The entry point's completion message uses it to carry a durable failure
    note: the runner keeps the last yielded string as the step's completed
    progress, so the note has to be in that string to survive in the UI."""
    meta = _load_char_id_meta()
    if not meta:
        return []
    return list(meta.get("pass1_failed_batches", []))


class Pass2LineWriter:
    """Appends Pass 2 results to speaker_attributed_book.jsonl one item at a
    time, fsyncing every CHAR_ID_CHECKPOINT_FLUSH_EVERY items. A power cut can
    lose at most N-1 items; a torn trailing line is dropped on load."""

    def __init__(self, prefix_entries=None):
        self._file = None
        self._written_since_flush = 0
        if prefix_entries:
            # Resume: the jsonl may end in a torn trailing line (a power cut mid-
            # write). Rewrite it to exactly the durable prefix so this run appends
            # cleanly after it - the torn tail is dropped and its item re-done.
            with open("speaker_attributed_book.jsonl", "w", encoding="utf-8") as f:
                for entry in prefix_entries:
                    f.write(json.dumps(entry) + "\n")
                f.flush()
                os.fsync(f.fileno())  # persist the rewritten prefix now, not at the next flush boundary
            self._file = open("speaker_attributed_book.jsonl", "a", encoding="utf-8")

    def append(self, entry: Dict) -> None:
        if self._file is None:
            self._file = open("speaker_attributed_book.jsonl", "a", encoding="utf-8")
        self._file.write(json.dumps(entry) + "\n")
        self._written_since_flush += 1
        if self._written_since_flush >= CHAR_ID_CHECKPOINT_FLUSH_EVERY:
            self.flush()
            self._written_since_flush = 0

    def flush(self) -> None:
        if self._file is not None:
            self._file.flush()
            os.fsync(self._file.fileno())

    def close(self) -> None:
        if self._file is not None:
            self.flush()
            self._file.close()
            self._file = None


# Active Pass 2 writer (module-level so the shutdown hook can flush it).
_PASS2_WRITER: Optional[Pass2LineWriter] = None


def flush_pass2_checkpoint() -> None:
    """Flush pending Pass 2 jsonl writes (graceful-shutdown hook).
    No-op when no Pass 2 is running."""
    if _PASS2_WRITER is not None:
        _PASS2_WRITER.flush()

_TOKENIZER = None

def get_tokenizer():
    """
    Get or initialize the global tokenizer.
    Uses cl100k_base encoding (GPT-4/GPT-3.5) as a good approximation for most LLMs.
    """
    global _TOKENIZER
    if _TOKENIZER is None:
        try:
            # Use cl100k_base encoding (used by GPT-4, GPT-3.5-turbo, etc.)
            # Provides good approximation for most modern LLMs
            _TOKENIZER = tiktoken.get_encoding("cl100k_base")
            print("Initialized tiktoken (cl100k_base) for token counting")
            print("Token Configuration:")
            print(f"   API Context Window: {MAX_CONTEXT_WINDOW} tokens")
        except Exception as e:
            print(f" Failed to initialize tokenizer: {e}")
    return _TOKENIZER

def count_tokens(text: str) -> int:
    """
    Count tokens in text using tiktoken. Returns 0 if tokenizer unavailable.
    Note: Uses cl100k_base encoding as approximation - actual count may vary by model.
    """
    tokenizer = get_tokenizer()
    if tokenizer is None:
        return 0
    try:
        return len(tokenizer.encode(text))
    except Exception:
        return 0


def is_context_overflow_error(error: Exception) -> bool:
    """
    Check if an error is due to context window overflow (typically from LLM repetition loops).
    
    Returns True if the error indicates context size exceeded.
    """
    if isinstance(error, ModelHTTPError):
        # Check for 400 status code and context size error messages
        if error.status_code == 400:
            error_msg = str(error).lower()
            return any(phrase in error_msg for phrase in [
                'exceed_context_size',
                'context size',
                'context length',
                'too many tokens',
                'maximum context'
            ])
    return False


def is_systemic_llm_failure(error: Exception) -> bool:
    """
    Check whether an LLM failure is SYSTEMIC - the endpoint itself failed to
    serve the request (server down, connection reset, request timeout, or an
    HTTP 5xx).

    Systemic failures cannot be cured per-item: the next call will fail the
    same way until the LLM server is restarted, so the caller re-raises and
    the whole run stops (the step is marked failed and the checkpoint lets
    the run resume after the server is back). Content-level failures (a bad
    schema after retries, a context overflow, a 4xx response) are NOT
    systemic and keep their existing per-item handling.
    """
    import openai
    if isinstance(error, (openai.APIConnectionError, openai.APITimeoutError)):
        # Connection-level: refused / reset / DNS / timeout - the server is down.
        return True
    if isinstance(error, ModelHTTPError):
        # HTTP status returned: server-side 5xx is systemic; 4xx is a
        # payload/content-level problem and keeps its per-item handling.
        return error.status_code >= 500
    if isinstance(error, ModelAPIError):
        # pydantic-ai's transport wrapper (e.g. "Connection error.") - the
        # endpoint produced no HTTP response at all.
        return True
    return False


class CharacterBatchExtractionFailed(Exception):
    """A Pass 1 batch failed at the content level after the bounded retry
    budget (bad schema after the agent's own retries, a 4xx, a persistent
    context overflow, or an unclassified error). Carries the last underlying
    cause. The caller records the batch as FAILED in the checkpoint (never as
    complete) and a resume re-executes recorded batches. Systemic endpoint
    failures never reach this class - they re-raise unchanged and stop the run
    (is_systemic_llm_failure)."""

    def __init__(self, cause: BaseException):
        super().__init__(
            f"Pass 1 batch extraction failed after {CHAR_ID_BATCH_MAX_ATTEMPTS} attempts: {cause}"
        )
        self.cause = cause


# Pydantic models for structured outputs

_INCLUDE_REASONING_FIELDS = is_schema_reasoning_enabled()

# Built once at module load so the system prompt is a true constant — see
# _CHARACTER_EXTRACTION_SYSTEM_PROMPT below. Variable parts (character list,
# batch text) live in the user prompt so the system prompt prefix stays
# byte-identical across calls and llama.cpp can cache-reuse it.

_CHARACTER_EXTRACTION_SYSTEM_PROMPT = render_character_extraction_system(_INCLUDE_REASONING_FIELDS)
_CONSOLIDATION_SYSTEM_PROMPT = render_character_consolidation_system()


class _CharacterInfoWithReason(BaseModel):
    reason: str = Field(description="Brief explanation: 1) What mentions/clues found, 2) Operation type justification, 3) Key distinguishing details")

class CharacterInfo(_CharacterInfoWithReason if _INCLUDE_REASONING_FIELDS else BaseModel):
    """Information about a single character with explicit operation type."""
    operation: Literal["insert", "update", "merge"] = Field(description="Operation type: MUST be exactly 'insert' (brand new character), 'update' (same name, add info), or 'merge' (a more complete name for a known character)")
    name: str = Field(description="Canonical character name (lowercase) - use most complete form available")
    age: Literal["child", "adult", "elderly"] = Field(description="Age category: MUST be exactly 'child', 'adult', or 'elderly'")
    gender: Literal["male", "female", "unknown"] = Field(description="Gender: MUST be exactly 'male', 'female', or 'unknown'")
    description: str = Field(description="Accumulated description of who the character is as a person (role, relationships, demeanor, appearance). For an existing character, carry forward all previously known facts and add new ones. Max 6 sentences.")
    age_description: str = Field(
        default="adult",
        description=(
            "Specific age estimate that must be fully consistent with the 'age' field and never contradict it. "
            "If age='child', use only child descriptions (e.g. 'around 8 years old', 'about 11'). "
            "If age='adult', use only adult descriptions (e.g. 'mid-20s', 'around 35', 'late 40s'). "
            "If age='elderly', use only elderly descriptions (e.g. 'around 70 years old', 'mid-80s'). "
            "Base the estimate on text clues whenever possible. If no clues exist, default to 'adult'."
        ),
    )
    personality_traits: List[str] = Field(default_factory=lambda: ["neutral"], description="2-4 personality traits that would influence how the character sounds when speaking, e.g. ['brave', 'curious', 'nervous']", min_length=1, max_length=4)
    speaking_style: str = Field(default="neutral", description="How the character speaks based on text evidence, e.g. 'formal and measured', 'energetic and fast-paced', 'soft and hesitant', 'gruff and commanding'")


class CharacterExtractionResult(BaseModel):
    """Result from character information extraction."""
    characters: List[CharacterInfo] = Field(
        default_factory=list,
        description="List of characters found or updated in the text"
    )


class ConsolidatedCharacter(BaseModel):
    """Final per-character description from the consolidation stage
    (description-only: personality_traits and speaking_style are untouched)."""
    description: str = Field(description="The character's final, scene-independent identity description (at most 6 sentences)")


class _SpeakerAttributionWithReasoning(BaseModel):
    reasoning: str = Field(description="Structured explanation of how the speaker was identified. Include: 1) Dialogue tag scan results, 2) Character matching process, 3) Final decision rationale")

class SpeakerAttributionResult(_SpeakerAttributionWithReasoning if _INCLUDE_REASONING_FIELDS else BaseModel):
    """Result from dialogue speaker attribution."""
    speaker: str = Field(description="Canonical character name who is speaking (lowercase)")
    is_new_character: bool = Field(description="Whether this is a newly identified character")
    character_info: Optional[CharacterInfo] = Field(
        default=None,
        description="Character information if this is a new character"
    )


def has_dialogue(line: str) -> bool:
    """Check if a line contains dialogue (text in quotes)."""
    return bool(re.search(r'"[^"]+"', line))


def preprocess_text_into_lines(text: str) -> List[Dict]:
    """
    Preprocess text by splitting lines with mixed dialogue/narrator content into separate lines.
    This simplifies downstream processing by making everything a simple sequence.
    
    Args:
        text: The full book text
        
    Returns:
        List of dicts with structure:
        {
            "type": "narrator" | "dialogue",
            "content": str,
            "original_line_idx": int,  # Which original line this came from
            "original_line": str        # The full original line (for context)
        }
    
    Example:
        Input line: 'He said, "Hello," and walked away.'
        Output: [
            {"type": "narrator", "content": "He said,", "original_line_idx": 5, "original_line": 'He said...'},
            {"type": "dialogue", "content": '"Hello,"', "original_line_idx": 5, "original_line": 'He said...'},
            {"type": "narrator", "content": "and walked away.", "original_line_idx": 5, "original_line": 'He said...'}
        ]
    """
    original_lines = text.split("\n")
    processed_items = []
    
    for line_idx, line in enumerate(original_lines):
        # Empty lines remain as narrator lines
        if not line.strip():
            processed_items.append({
                "type": "narrator",
                "content": line,
                "original_line_idx": line_idx,
                "original_line": line
            })
            continue
        
        # Check if line has dialogue
        if has_dialogue(line):
            # Split into parts
            last_end = 0
            
            for match in re.finditer(r'"[^"]+"', line):
                start, end = match.span()
                
                # Add narrator text before this dialogue (if any)
                if start > last_end:
                    narrator_text = line[last_end:start].strip()
                    if narrator_text:
                        processed_items.append({
                            "type": "narrator",
                            "content": narrator_text,
                            "original_line_idx": line_idx,
                            "original_line": line
                        })
                
                # Add the dialogue itself
                dialogue_text = match.group(0)
                processed_items.append({
                    "type": "dialogue",
                    "content": dialogue_text,
                    "original_line_idx": line_idx,
                    "original_line": line
                })
                
                last_end = end
            
            # Add any remaining narrator text after the last dialogue
            if last_end < len(line):
                narrator_text = line[last_end:].strip()
                if narrator_text:
                    processed_items.append({
                        "type": "narrator",
                        "content": narrator_text,
                        "original_line_idx": line_idx,
                        "original_line": line
                    })
        else:
            # Pure narrator line
            processed_items.append({
                "type": "narrator",
                "content": line,
                "original_line_idx": line_idx,
                "original_line": line
            })
    
    return processed_items


def calculate_gender_score(age: str, gender: str, fingerprint: str = "", name: str = "") -> int:
    """
    Calculate gender score based on age and gender.
    Returns a score from 1-10 where 1 is completely masculine and 10 is completely feminine.

    The pick within each (age, gender) band is deterministic: the RNG is seeded by
    (book fingerprint, character name) so a re-run of the same book reproduces the
    same scores while different characters keep their variety.
    """
    gender_score = 5  # Default to neutral/unknown
    rng = random.Random(deterministic_rng_seed(fingerprint, name))

    if gender == "male":
        if age == "child":
            gender_score = 4  # Slightly masculine for male children
        elif age == "adult":
            gender_score = rng.choice([1, 2, 3])  # Mostly to completely masculine for male adults
        elif age == "elderly":
            gender_score = rng.choice([1, 2])  # Mostly to completely masculine for elderly males
    elif gender == "female":
        if age == "child":
            gender_score = 10  # Completely feminine for female children
        elif age == "adult":
            gender_score = rng.choice([7, 8, 9])  # Mostly to completely feminine for female adults
        elif age == "elderly":
            gender_score = rng.choice([6, 7])  # Slightly to moderately feminine for elderly females

    return gender_score


def get_context_for_item(
    processed_items: List[Dict],
    current_idx: int,
    line_map: List[Dict],
    max_tokens: int = MAX_CONTEXT_TOKENS_PER_DIRECTION,
    items_limit: int = MAX_CONTEXT_LINES * 3  # More items since lines are split
) -> Tuple[str, str]:
    """
    Get context window around a dialogue item with speaker annotations.
    Works with preprocessed items from preprocess_text_into_lines().
    
    Args:
        processed_items: List of preprocessed items
        current_idx: Index of current dialogue item
        line_map: Already processed items with speaker attributions
        max_tokens: Maximum tokens for context in each direction
        items_limit: Maximum number of items to include
    
    Returns:
        Tuple of (context_before_text, context_after_text) as formatted strings
    """
    context_before_parts = []
    context_after_parts = []
    
    # Get context before (working backwards)
    token_count = 0
    for i in range(current_idx - 1, max(0, current_idx - items_limit) - 1, -1):
        if i < 0:
            break
        
        item = processed_items[i]
        content = item["content"]
        
        # Format with speaker info if already processed
        if i < len(line_map):
            speaker = line_map[i].get("speaker", "narrator")
            if speaker != "narrator" and item["type"] == "dialogue":
                formatted = f"[{speaker}]: {content}"
            else:
                formatted = content
        else:
            formatted = content
        
        # Count tokens
        line_tokens = count_tokens(formatted)
        if token_count + line_tokens > max_tokens:
            break
        
        context_before_parts.insert(0, formatted)
        token_count += line_tokens
    
    # Get context after (working forwards)
    token_count = 0
    for i in range(current_idx + 1, min(len(processed_items), current_idx + items_limit + 1)):
        if i >= len(processed_items):
            break
        
        item = processed_items[i]
        content = item["content"]
        
        # Count tokens
        line_tokens = count_tokens(content)
        if token_count + line_tokens > max_tokens:
            break
        
        context_after_parts.append(content)
        token_count += line_tokens
    
    context_before_text = "\n".join(context_before_parts) if context_before_parts else "[No previous context]"
    context_after_text = "\n".join(context_after_parts) if context_after_parts else "[No following context]"
    
    return context_before_text, context_after_text


def format_character_map_for_prompt(character_map: Dict[str, Dict]) -> str:
    """Format character map as a readable string for LLM prompts."""
    character_list = []
    for char_name, char_info in character_map.items():
        character_list.append(
            f"- {char_name}: {char_info.get('description', 'No description yet')} "
            f"(Age: {char_info.get('age', 'unknown')}, Gender: {char_info.get('gender', 'unknown')})"
        )
    return "\n".join(character_list) if character_list else "No characters identified yet."


# ── Per-batch name resolution (typo correction + duplicate merge) ──────────
# The extractor corrupts rare proper nouns when copying them into the
# structured fields (the free-text description in the same record usually
# spells them correctly). Resolution therefore never trusts the structured
# name at face value: deterministic candidate-finding against the current
# map, an exact key resolving directly, one small LLM same-person call on
# any near candidate (one or more) that decides the match using the book
# occurrence count, a guaranteed INSERT when none exist, and a pure
# book-grounding rename (ground_character_names) that runs BEFORE every Pass 1
# batch extraction and after Pass 1 - so a typo'd canonical (which a
# guaranteed INSERT can create on a character's first corrupted appearance) is
# renamed to the book's own spelling before the next batch, and per-batch
# resolution always resolves onto the book-correct key.


def levenshtein_at_most(a: str, b: str, threshold: int) -> bool:
    """Classic DP Levenshtein with early exit (whole names, already
    lowercased; spaces are regular characters)."""
    if abs(len(a) - len(b)) > threshold:
        return False
    if a == b:
        return True
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        row = [i]
        row_min = i
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            v = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost)
            row.append(v)
            if v < row_min:
                row_min = v
        if row_min > threshold:
            # Row minima are non-decreasing row over row, so the final
            # distance is already above the threshold.
            return False
        prev = row
    return prev[-1] <= threshold


def find_name_candidates(name: str, character_map: Dict[str, Dict]) -> List[str]:
    """Deterministic candidate keys for a lowercased extracted name.

    Chain: (a) exact case-insensitive match first; else (b) whole-token
    containment (the name token set subset or superset of the key token set),
    (c) whole-name Levenshtein <= NAME_MAX_EDIT_DISTANCE, or (d) an
    abbreviation/nickname link (one whole token is a strict prefix or suffix of
    a whole token on the other side, the shorter side >= NAME_ABBREVIATION_MIN_
    TOKEN_LENGTH - a nickname is a truncation). Containment and distance are
    computed on the WHOLE name, never per token, so a multi-token name cannot
    match on one similar token ("ziarenko javid" never matches "ziarenka
    valefor"); abbreviation is per whole token but only strict truncation, so a
    merely shared token (a surname or title like "baron") never links two
    characters on its own. Pseudo-entries 'narrator'/'unknown' are excluded;
    the order follows the map (deterministic).
    """
    if name in character_map:
        return [name]
    name_tokens = set(name.split())
    candidates = []
    for key in character_map:
        if key in ("narrator", "unknown"):
            continue
        key_tokens = set(key.split())
        if name_tokens <= key_tokens or name_tokens >= key_tokens:
            candidates.append(key)
        elif levenshtein_at_most(name, key, NAME_MAX_EDIT_DISTANCE):
            candidates.append(key)
        elif _abbreviation_linked(name_tokens, key_tokens):
            candidates.append(key)
    return candidates


def _is_strict_token_superset(name: str, canonical: str) -> bool:
    """True when `name` carries strictly more name tokens than `canonical`
    (e.g. 'ziarenko javid' vs. 'javid') - the MERGE-rename gate."""
    return set(canonical.split()) < set(name.split())


def _abbreviation_linked(name_tokens: Set[str], key_tokens: Set[str]) -> bool:
    """True when a name token and a key token are the same word under
    abbreviation/nickname: one is a strict prefix or suffix of the other (a
    truncation - 'zia'~'ziarenka', either direction), the shorter side at
    least NAME_ABBREVIATION_MIN_TOKEN_LENGTH characters. Equal-length tokens
    do not count (identical is not a truncation), and a merely shared token -
    a surname or title like 'baron' - never links two characters on its own."""
    for a in name_tokens:
        for b in key_tokens:
            if len(a) == len(b):
                continue
            short = a if len(a) < len(b) else b
            long = b if len(a) < len(b) else a
            if len(short) >= NAME_ABBREVIATION_MIN_TOKEN_LENGTH and (long.startswith(short) or long.endswith(short)):
                return True
    return False


def gather_name_sentences(batch_text: str, name: str) -> List[str]:
    """Sentences from the batch that mention the name (disambiguation
    evidence): primary = the full name as a case-insensitive substring;
    fallback (no full-name hits) = sentences containing a word within
    NAME_MAX_EDIT_DISTANCE of a name token. Deduplicated, no cap."""
    sentences = [s.strip() for s in re.split(r"(?:[.!?]\s+)|\n+", batch_text) if s.strip()]
    name_l = name.strip().lower()
    out: List[str] = []
    seen = set()

    def add(sentence: str) -> None:
        if sentence not in seen:
            seen.add(sentence)
            out.append(sentence)

    if name_l:
        for sentence in sentences:
            if name_l in sentence.lower():
                add(sentence)
    if not out:
        name_tokens = name_l.split()
        for sentence in sentences:
            words = set(re.findall(r"[a-z]+", sentence.lower()))
            if any(
                levenshtein_at_most(token, word, NAME_MAX_EDIT_DISTANCE)
                for token in name_tokens
                for word in words
            ):
                add(sentence)
    return out


def ground_character_names(character_map: Dict[str, Dict], book_text: str, fingerprint: str = "") -> None:
    """Pure book grounding (no LLM), run before each Pass 1 batch extraction
    and once after Pass 1.

    A canonical name with ZERO occurrences in the book text is almost
    certainly a corrupted spelling. It is renamed to the book's own spelling
    when exactly one variant of it (per-token options from the book
    vocabulary, gated on whole-name distance <= NAME_MAX_EDIT_DISTANCE) HAS
    occurrences; zero or multiple qualifying variants keep the name.
    Renames in place + logs; idempotent (a grounded name occurs in the book,
    so a re-run is a no-op). When the grounded name already exists in the map
    (one batch listed a character under both its corrupted and book spelling),
    the two entries are info-merged, never silently overwritten."""
    book_lower = book_text.lower()
    book_vocab = set(re.findall(r"[a-z]+", book_lower))
    for key in list(character_map):
        if key in ("narrator", "unknown"):
            continue
        if book_lower.count(key):
            continue  # the canonical spelling occurs in the book - keep it
        options_per_token = []
        for token in key.split():
            options = {token}
            for word in book_vocab:
                if abs(len(word) - len(token)) <= NAME_MAX_EDIT_DISTANCE and levenshtein_at_most(token, word, NAME_MAX_EDIT_DISTANCE):
                    options.add(word)
            options_per_token.append(options)
        candidates = set()
        for combo in itertools.product(*options_per_token):
            candidate = " ".join(combo)
            if levenshtein_at_most(key, candidate, NAME_MAX_EDIT_DISTANCE):
                candidates.add(candidate)
        qualifying = sorted(candidate for candidate in candidates if book_lower.count(candidate))
        if len(qualifying) == 1:
            new_name = qualifying[0]
            entry = character_map.pop(key)
            if new_name in character_map:
                character_map[new_name] = _merge_character_entry(entry, character_map[new_name], new_name, fingerprint)
                print(f"Book grounding: merged '{key}' into existing '{new_name}' (zero occurrences of the old spelling)")
            else:
                entry["name"] = new_name
                character_map[new_name] = entry
                print(f"Book grounding: renamed '{key}' -> '{new_name}' (zero occurrences of the old spelling)")
        elif len(qualifying) > 1:
            print(f" Book grounding: '{key}' has zero occurrences and multiple qualifying book spellings {qualifying} - kept")
        else:
            print(f"Book grounding: no occurrence-backed variant for '{key}' - kept")


class _NameDisambiguationWithReason(BaseModel):
    reasoning: str = Field(description="Which person clues from the sentences decide the match: the names/roles that identify the individual, and why they align with one candidate or with none")


class NameDisambiguation(_NameDisambiguationWithReason if _INCLUDE_REASONING_FIELDS else BaseModel):
    """Same-person judgment between an extracted name and near candidates."""
    candidate_id: int = Field(description="Id of the candidate that is the same person as the extracted name; 0 when none of them is")


_DISAMBIGUATION_CACHE: Dict[str, Optional[str]] = {}


def build_disambiguation_user_prompt(
    char_name: str,
    candidate_keys: List[str],
    character_map: Dict[str, Dict],
    batch_text: str,
    book_text: str,
) -> str:
    """Assemble the same-person question with the context the LLM needs to
    decide: the batch sentences, plus - for the extracted name and every
    candidate - the whole-book occurrence count. That count is what separates
    a misspelling the book never uses (not spelled in the book) from a real
    character that merely looks like an existing one (spelled in the book).
    Pure (no LLM); the test seam pins this context."""
    sentences = gather_name_sentences(batch_text, char_name)
    book_lower = book_text.lower()

    def occurrences(name: str) -> str:
        n = book_lower.count(name)
        return DISAMBIGUATION_OCCURRENCE_IN_BOOK.format(n=n) if n else DISAMBIGUATION_OCCURRENCE_NOT_IN_BOOK

    candidate_block = "\n".join(
        DISAMBIGUATION_CANDIDATE_TEMPLATE.format(
            i=i, key=key,
            desc=character_map[key].get("description", "No description yet"),
            age=character_map[key].get("age", "unknown"),
            gender=character_map[key].get("gender", "unknown"),
            occ=occurrences(key),
        )
        for i, key in enumerate(candidate_keys, start=1)
    )
    return (
        DISAMBIGUATION_USER_HEADER_TEMPLATE.format(name=char_name, occurrences=occurrences(char_name))
        + DISAMBIGUATION_USER_SENTENCES_OPEN + "\n".join(sentences) + DISAMBIGUATION_USER_SENTENCES_CLOSE
        + DISAMBIGUATION_USER_CANDIDATES_OPEN + candidate_block + DISAMBIGUATION_USER_CANDIDATES_CLOSE
        + DISAMBIGUATION_USER_TAIL
    )


async def disambiguate_character_name(
    char_name: str,
    candidate_keys: List[str],
    character_map: Dict[str, Dict],
    batch_text: str,
    book_text: str,
    async_openai_client,
    model_name: str,
) -> Optional[str]:
    """LLM same-person call for a non-exact name with 1+ near candidates.

    The prompt carries the batch sentences and, for the extracted name and every
    candidate, the whole-book occurrence count - the signal that separates a
    misspelling the book never uses (0 occurrences) from a real character.
    Returns the resolved canonical name, or None when the model answers
    'none of these' (0) or an out-of-range id - the caller then INSERTs a
    new entry, which keeps the case recoverable. Cached in-process on the
    rendered prompt + model + settings + schema (deterministic key)."""
    user_prompt = build_disambiguation_user_prompt(
        char_name, candidate_keys, character_map, batch_text, book_text
    )

    settings = build_model_settings("deterministic")
    cache_key = hashlib.sha256(
        json.dumps(
            {
                "version": _DISAMBIGUATION_PROMPT_VERSION,
                "system_prompt": _DISAMBIGUATION_SYSTEM_PROMPT,
                "user_prompt": user_prompt,
                "model": model_name,
                "model_settings": settings,
                "schema": NameDisambiguation.__name__,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()
    if cache_key in _DISAMBIGUATION_CACHE:
        resolved = _DISAMBIGUATION_CACHE[cache_key]
        print(f"Name disambiguation cache hit for '{char_name}' -> {resolved or 'none of these'}")
        return resolved

    print(f"Name disambiguation (cache miss) for '{char_name}': candidates {', '.join(candidate_keys)}")
    provider = OpenAIProvider(openai_client=async_openai_client)
    model = LlamaCppCompatibleChatModel(model_name, provider=provider)
    agent = Agent(
        model=model,
        output_type=NativeOutput(NameDisambiguation),
        retries=3,
        model_settings=settings,
        system_prompt=_DISAMBIGUATION_SYSTEM_PROMPT,
    )
    result = await agent.run(user_prompt)
    token_usage = result.usage()
    print(f"Name Disambiguation - Usage: {token_usage.input_tokens} input, {token_usage.output_tokens} output, {token_usage.total_tokens} total")

    candidate_id = result.output.candidate_id
    if 1 <= candidate_id <= len(candidate_keys):
        resolved = candidate_keys[candidate_id - 1]
    elif candidate_id == 0:
        resolved = None
    else:
        print(f" Name disambiguation returned out-of-range candidate_id={candidate_id} for '{char_name}' - treating as none of these")
        resolved = None
    _DISAMBIGUATION_CACHE[cache_key] = resolved
    print(f" Name disambiguation for '{char_name}' -> {resolved or 'none of these'}")
    return resolved


# ── Description consolidation (final per-character identity rewrite) ────────
# Pass 1 builds each description batch-by-batch: every UPDATE carries the
# accumulated facts forward and _merge_character_entry keeps the LONGER text,
# so a shipped description is the LAST batch's rewrite, anchored to the scenes
# it just read ("in this batch she distrusts X", "in this scene he is at Y").
# The consolidation stage rewrites each description once, after Pass 1, into a
# final scene-independent identity. Per-character MAP step (no reduce): one LLM
# call per non-pseudo character, resumable per character, cacheable. It runs
# after ground_character_names and before character_gender_map.json is saved,
# so both the shipped map and Pass 2 speaker matching (which matches dialogue
# against these descriptions) get clean identities.

_CONSOLIDATION_CACHE: Dict[str, str] = {}


def build_consolidation_user_prompt(entry: Dict[str, Any]) -> str:
    """Assemble the consolidation question from a character's accumulated entry
    (name, age, gender, description, traits, style). Pure (no LLM); the test
    seam pins this context."""
    return render_character_consolidation_user(
        name=entry.get("name", ""),
        age=entry.get("age", "unknown"),
        gender=entry.get("gender", "unknown"),
        description=entry.get("description", ""),
        personality_traits=", ".join(entry.get("personality_traits", [])),
        speaking_style=entry.get("speaking_style", "neutral"),
    )


async def consolidate_character_descriptions(
    character_map: Dict[str, Dict],
    checkpoint: Optional[dict],
    async_openai_client,
    model_name: str,
    fingerprint: str,
):
    """Consolidation stage: rewrite every non-pseudo character's accumulated
    description into a final scene-independent identity.

    Targets = non-pseudo keys (narrator/unknown are pseudo entries, never
    rewritten). Characters whose names are in the checkpoint's
    consolidation_done are skipped (resume). After every completed character
    the checkpoint meta is rewritten (per-character resume unit); the terminal
    state (consolidation_complete) is persisted even when the resume loop has
    nothing left to do. In-process cache keyed on rendered prompt + model +
    settings + schema + version (same pattern as _DISAMBIGUATION_CACHE).
    Systemic failures re-raise (stop the run, resume from the checkpoint);
    content-level failures keep the character's accumulated description and
    continue (the degrade-and-continue handling of the existing call sites).
    """
    targets = [k for k in character_map if k not in ("narrator", "unknown")]
    done = set(checkpoint.get("consolidation_done", [])) if checkpoint else set()
    # Pass 1 state is invariant during consolidation: take it from the
    # checkpoint meta (resume) or the meta this run wrote after Pass 1 (fresh).
    meta = checkpoint or _load_char_id_meta()
    pass1_done = meta.get("pass1_done_batches", 0)
    pass1_total = meta.get("pass1_total_batches", 0)
    pass1_complete = meta.get("pass1_complete", True)
    # Carried through every consolidation save, or the first one would erase
    # the recorded failed batches (Pass 1 is invariant during consolidation).
    pass1_failed = list(meta.get("pass1_failed_batches", []))

    def _save():
        save_char_id_checkpoint(
            fingerprint,
            pass1_done_batches=pass1_done,
            pass1_total_batches=pass1_total,
            pass1_complete=pass1_complete,
            character_map=character_map,
            consolidation_done=list(done),
            consolidation_complete=(len(done) == len(targets)),
            pass1_failed_batches=pass1_failed,
        )

    yield f"Consolidating character descriptions: {len(targets) - len(done)} of {len(targets)} remaining."

    for name in targets:
        if name in done:
            continue
        entry = character_map[name]
        user_prompt = build_consolidation_user_prompt(entry)
        settings = build_model_settings("deterministic")
        cache_key = hashlib.sha256(
            json.dumps(
                {
                    "version": _CONSOLIDATION_PROMPT_VERSION,
                    "system_prompt": _CONSOLIDATION_SYSTEM_PROMPT,
                    "user_prompt": user_prompt,
                    "model": model_name,
                    "model_settings": settings,
                    "schema": ConsolidatedCharacter.__name__,
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
        description = _CONSOLIDATION_CACHE.get(cache_key)
        if description is None:
            try:
                print(f"Consolidating description for '{name}'")
                provider = OpenAIProvider(openai_client=async_openai_client)
                model = LlamaCppCompatibleChatModel(model_name, provider=provider)
                agent = Agent(
                    model=model,
                    output_type=NativeOutput(ConsolidatedCharacter),
                    retries=3,
                    model_settings=settings,
                    system_prompt=_CONSOLIDATION_SYSTEM_PROMPT,
                )
                result = await agent.run(user_prompt)
                token_usage = result.usage()
                print(f"Description Consolidation - Usage: {token_usage.input_tokens} input, {token_usage.output_tokens} output, {token_usage.total_tokens} total")
                description = result.output.description.strip()
            except Exception as e:
                if is_systemic_llm_failure(e):
                    # The endpoint itself failed: retrying this character cannot
                    # help. Stop the run so the user can restart the LLM and
                    # resume from the checkpoint.
                    print(f"Systemic LLM failure - stopping run: {e}")
                    raise
                # Content-level failure (bad schema after retries, 4xx, ...):
                # degrade to the accumulated description and continue, like the
                # per-item handling in Pass 1 / Pass 2.
                print(f" Consolidation failed for '{name}' - keeping the accumulated description: {e}")
                traceback.print_exc()
            else:
                _CONSOLIDATION_CACHE[cache_key] = description
            if description is None:
                description = entry.get("description", "")
        entry["description"] = description
        done.add(name)
        _save()
        yield f"Consolidated '{name}' ({len(done)}/{len(targets)} total)"

    # Persist the terminal state even when the resume loop had nothing to do.
    if not (checkpoint and checkpoint.get("consolidation_complete")):
        _save()


def _merge_character_entry(new_values: Dict[str, Any], existing: Dict[str, Any], name: str, fingerprint: str = "") -> Dict[str, Any]:
    """Info-merge a new extraction's field values into an existing entry (the
    UPDATE pattern): keep the known age/gender, prefer the longer
    description, and keep the existing age_description/traits/style when the
    new values are the placeholder defaults. Never overwrites known values
    with fresh ones."""
    age = new_values["age"]
    gender = new_values["gender"]
    if existing.get("age") != "unknown":
        age = existing.get("age", age)
    if existing.get("gender") != "unknown":
        gender = existing.get("gender", gender)
    existing_desc = existing.get("description", "")
    description = new_values["description"] if len(new_values["description"]) > len(existing_desc) else existing_desc
    age_description = new_values["age_description"]
    if age_description == "adult" and existing.get("age_description", "adult") != "adult":
        age_description = existing["age_description"]
    personality_traits = new_values["personality_traits"]
    if personality_traits == ["neutral"] and existing.get("personality_traits", ["neutral"]) != ["neutral"]:
        personality_traits = existing["personality_traits"]
    speaking_style = new_values["speaking_style"]
    if speaking_style == "neutral" and existing.get("speaking_style", "neutral") != "neutral":
        speaking_style = existing["speaking_style"]
    return {
        "name": name,
        "age": age,
        "gender": gender,
        "gender_score": calculate_gender_score(age, gender, fingerprint, name),
        "description": description,
        "age_description": age_description,
        "personality_traits": personality_traits,
        "speaking_style": speaking_style,
    }


def _merge_character_fields(char: CharacterInfo, existing: Dict[str, Any], name: str, fingerprint: str = "") -> Dict[str, Any]:
    """Info-merge a new CharacterInfo extraction into an existing entry."""
    return _merge_character_entry(
        {
            "age": char.age,
            "gender": char.gender,
            "description": char.description,
            "age_description": char.age_description,
            "personality_traits": char.personality_traits,
            "speaking_style": char.speaking_style,
        },
        existing,
        name,
        fingerprint,
    )


async def resolve_and_apply_characters(
    extraction_result: CharacterExtractionResult,
    character_map: Dict[str, Dict],
    batch_text: str,
    book_text: str,
    async_openai_client,
    model_name: str,
    fingerprint: str = "",
) -> Tuple[Dict[str, Dict], Dict[str, str]]:
    """Resolve each extracted name against the current character map and
    build this batch's (updates, renames).

    An exact key resolves directly (the same character). Otherwise candidate-finding is
    deterministic (containment ∪ whole-name Levenshtein ∪ whole-token abbreviation,
    multi-token guard) and never decides on its own: one or more near candidates go to
    the LLM same-person call, which returns the matched canonical key or 0 (→ INSERT,
    recoverable). UPDATE/MERGE with zero finder candidates is judged against the WHOLE
    map (all non-pseudo keys) so a same-person pair outside the finder's rules still
    reaches the LLM; INSERT with zero candidates INSERTs a new entry (cost guard - the
    finder's abbreviation rule covers the nickname cases for INSERTs). A Python
    heuristic must not merge two distinct characters whose names merely look alike.
    A resolved name info-merges into the canonical entry (never overwrites); a MERGE to a
    strict token-superset renames it (renames maps old_key -> new_key, applied by
    apply_extraction_updates).
    """
    updates: Dict[str, Dict] = {}
    renames: Dict[str, str] = {}

    for char in extraction_result.characters:
        char_name = char.name.strip().lower()
        if not char_name:
            continue

        operation = char.operation
        age = char.age
        gender = char.gender

        if char_name in character_map:
            resolved = char_name  # Exact key - the same character, no disambiguation needed.
        else:
            candidates = find_name_candidates(char_name, character_map)
            if not candidates and operation != "insert":
                # UPDATE/MERGE the deterministic finder could not link: judge the whole
                # map (all non-pseudo keys) so a same-person pair outside the finder's
                # rules still reaches the LLM. INSERT keeps the zero-candidate INSERT
                # (cost guard; the finder's abbreviation rule covers nickname INSERTs).
                candidates = [k for k in character_map if k not in ("narrator", "unknown")]
                if candidates:
                    print(f"{operation.upper()} '{char_name}': no finder candidates - judging the whole map ({len(candidates)} keys)")
                    resolved = await disambiguate_character_name(
                        char_name, candidates, character_map, batch_text, book_text, async_openai_client, model_name
                    )
                else:
                    resolved = None
                    print(f" {operation.upper()} for '{char_name}' but the map has no real keys - creating a new entry instead")
            elif not candidates:
                # INSERT with zero candidates: a new entry (the recoverable escape).
                resolved = None
            else:
                # One or more near candidates: the LLM decides same-person (it alone can
                # tell a misspelling of a known character from a real, distinct one).
                resolved = await disambiguate_character_name(
                    char_name, candidates, character_map, batch_text, book_text, async_openai_client, model_name
                )

        if resolved is None:
            print(f"INSERT: New character '{char_name}'")
            updates[char_name] = {
                "name": char_name,
                "age": age,
                "gender": gender,
                "gender_score": calculate_gender_score(age, gender, fingerprint, char_name),
                "description": char.description,
                "age_description": char.age_description,
                "personality_traits": char.personality_traits,
                "speaking_style": char.speaking_style,
            }
            continue

        entry_name = resolved
        if operation == "merge" and _is_strict_token_superset(char_name, resolved):
            renames[resolved] = char_name
            entry_name = char_name
            print(f"MERGE rename: '{resolved}' -> '{char_name}' (strict token superset)")
        elif resolved != char_name:
            print(f"Resolving '{char_name}' -> '{resolved}' ({operation})")
        updates[entry_name] = _merge_character_fields(char, character_map[resolved], entry_name, fingerprint)

    return updates, renames


async def extract_character_info_from_batch(
    batch_lines: List[str],
    character_map: Dict[str, Dict],
    async_openai_client,
    model_name: str,
    book_text: str = "",
    fingerprint: str = "",
) -> Tuple[Dict[str, Dict], Dict[str, str]]:
    """
    Extract character information from a batch of non-dialogue lines using Pydantic AI.
    Returns (updates, renames): updates keyed by the character the map gains
    or updates (already name-resolved against the current map), renames
    mapping old_key -> new_key for MERGE renames.

    book_text is the full book text, the occurrence-count evidence the name
    resolver's LLM same-person call uses to separate a misspelling from a real name.
    fingerprint is this run's fingerprint (seeds the deterministic gender-score
    picks, so a re-run of the same book reproduces the same scores).

    Failure policy (uniform, bounded - operator decision 2026-12-18): systemic
    endpoint failures re-raise immediately and stop the run. Any other
    exception (schema failure after the agent's own retries, a 4xx incl.
    429/408, a persistent context overflow, an unclassified error) is retried
    with exponential backoff + jitter, up to CHAR_ID_BATCH_MAX_ATTEMPTS total
    attempts (the agent's own retries=3 still applies inside each attempt);
    when the budget runs out the prompts are dumped to the server log and
    CharacterBatchExtractionFailed is raised - the caller records the batch as
    failed in the checkpoint and a resume re-executes it. This deliberately
    retries failures the error taxonomy classifies as non-retryable: the
    recorded decision trades the extra attempts for never losing a batch's
    characters silently.
    """
    # Prompt building stays outside the retry loop: the exhausted-budget dump
    # below prints both prompts, and a rendering failure must surface as itself
    # (a bug, not a retryable batch failure).
    batch_text = "\n".join(batch_lines)

    character_context = format_character_map_for_prompt(character_map)

    system_prompt = _CHARACTER_EXTRACTION_SYSTEM_PROMPT

    user_prompt = render_character_extraction_user(character_context, batch_text)

    last_error: Optional[Exception] = None
    for attempt in range(CHAR_ID_BATCH_MAX_ATTEMPTS):
        try:
            if attempt > 0:
                print(f"Character Extraction - Retry attempt {attempt + 1}/{CHAR_ID_BATCH_MAX_ATTEMPTS}")

            provider = OpenAIProvider(openai_client=async_openai_client)
            model = LlamaCppCompatibleChatModel(model_name, provider=provider)
            agent = Agent(
                model=model,
                output_type=NativeOutput(CharacterExtractionResult),
                retries=3,
                model_settings=build_model_settings("deterministic"),
                system_prompt=system_prompt
            )

            result = await agent.run(user_prompt)

            token_usage = result.usage()
            print(f"Character Extraction - Usage: {token_usage.input_tokens} input, {token_usage.output_tokens} output, {token_usage.total_tokens} total")

            # Per-character name resolution: deterministic candidate-finding, then the
            # LLM same-person call decides between them (or 0 -> INSERT); an exact key
            # resolves directly. See resolve_and_apply_characters. Inside the retry
            # loop on purpose: a content-level failure here (a disambiguation call
            # that keeps failing) loses this batch's characters the same way, so it
            # gets the same bounded retry and the same recorded-failure path.
            extraction_result: CharacterExtractionResult = result.output

            updates, renames = await resolve_and_apply_characters(
                extraction_result,
                character_map,
                batch_text,
                book_text,
                async_openai_client,
                model_name,
                fingerprint,
            )
            return updates, renames

        except Exception as e:
            if is_systemic_llm_failure(e):
                # The endpoint itself failed (server down / 5xx): retrying this
                # batch cannot help. Stop the run so the user can restart the
                # LLM and resume from the checkpoint.
                print(f"Systemic LLM failure - stopping run: {e}")
                raise
            last_error = e
            if attempt < CHAR_ID_BATCH_MAX_ATTEMPTS - 1:
                # Exponential backoff + jitter, the project's existing shape
                # (generate_audio_with_retry): wait the failure out instead of
                # hammering it.
                delay = min(
                    CHAR_ID_BATCH_RETRY_BASE_DELAY_S * (2 ** attempt),
                    CHAR_ID_BATCH_RETRY_MAX_DELAY_S,
                )
                jitter = random.uniform(0, 0.1) * delay
                total_delay = delay + jitter
                print(
                    f"Character Extraction - attempt {attempt + 1}/{CHAR_ID_BATCH_MAX_ATTEMPTS} "
                    f"failed ({e}); retrying in {total_delay:.2f}s"
                )
                await asyncio.sleep(total_delay)

    # Budget exhausted: dump the prompts (server-log debug aid) and signal the
    # failure to the caller, which records the batch as failed. The old
    # behaviour here was `return {}, {}` - a fabricated empty result the
    # checkpoint then marked complete, silently losing the batch's characters.
    print(f"Error extracting character info: {last_error}")
    print(f"\n{'='*80}")
    print("SYSTEM PROMPT:")
    print(f"{'='*80}")
    print(system_prompt)
    print(f"\n{'='*80}")
    print("USER PROMPT:")
    print(f"{'='*80}")
    print(user_prompt)
    print(f"{'='*80}\n")
    traceback.print_exception(type(last_error), last_error, last_error.__traceback__)
    raise CharacterBatchExtractionFailed(last_error)


async def identify_speaker_for_dialogue_matching_only(
    dialogue_line: str,
    context_before: str,
    context_after: str,
    character_map: Dict[str, Dict],
    async_openai_client,
    model_name: str
) -> str:
    """
    PASS 2 VERSION: Identify speaker by matching to existing characters only.
    All characters have been pre-extracted, so this is purely a matching problem.
    NO character creation - returns "unknown" if can't match.
    
    Args:
        dialogue_line: The dialogue line to identify speaker for
        context_before: Formatted string with context and dialogue tags
        context_after: Formatted string with following context
        character_map: Complete character database from Pass 1
        async_openai_client: OpenAI client
        model_name: Name of the model to use
    
    Returns:
        speaker_name (string) - canonical name from character_map or "unknown"
    """
    try:
        # Build list of valid speaker names (including narrator and unknown)
        valid_speakers = ["narrator", "unknown"] + [
            char_name for char_name in character_map.keys() if char_name != "narrator"
        ]
        
        # Format character map for LLM (exclude narrator)
        character_list = []
        for char_name, char_info in character_map.items():
            if char_name == "narrator":
                continue
            character_list.append(
                f"- {char_name}: {char_info.get('description', 'No description')} "
                f"(Age: {char_info.get('age', 'unknown')}, Gender: {char_info.get('gender', 'unknown')})"
            )
        character_context = "\n".join(character_list) if character_list else "No characters identified yet."
        
        # Create numbered list of EXACT valid names for emphasis
        exact_names_list = "\n".join([f"{i+1}. {name}" for i, name in enumerate(valid_speakers)])
        
        # Strengthened system prompt emphasizing EXACT name matching
        system_prompt = render_speaker_matching_system(character_context, exact_names_list)
        
        # Create user prompt
        user_prompt = render_speaker_matching_user(context_before, dialogue_line, context_after)
        
        # Create dynamic Enum for speaker validation based on character_map
        # This creates a Pydantic enum that only accepts valid speaker names
        from enum import Enum
        SpeakerEnum = Enum('SpeakerEnum', {name.replace(' ', '_').replace('.', '_').replace('-', '_'): name for name in valid_speakers})
        
        class _SpeakerMatchWithReasoning(BaseModel):
            reasoning: str = Field(description="Brief explanation: 1) What dialogue tag/clue found, 2) Which character it matches from the list, 3) EXACT name being returned")

        class SpeakerMatch(_SpeakerMatchWithReasoning if _INCLUDE_REASONING_FIELDS else BaseModel):
            speaker: SpeakerEnum = Field(description="EXACT canonical character name from valid speakers list - copy character-by-character without any modification")
        
        # Manual retry logic
        max_retries = 3
        result = None
        
        for attempt in range(max_retries):
            try:
                if attempt > 0:
                    print(f"Speaker Matching - Retry attempt {attempt + 1}/{max_retries}")
                
                provider = OpenAIProvider(openai_client=async_openai_client)
                model = LlamaCppCompatibleChatModel(model_name, provider=provider)
                agent = Agent(
                    model=model,
                    output_type=NativeOutput(SpeakerMatch),
                    retries=3,
                    model_settings=build_model_settings("deterministic", reasoning_effort=LLM_REASONING_EFFORT_SPEAKER_MATCHING),
                    system_prompt=system_prompt
                )
                
                result = await agent.run(user_prompt)
                token_usage = result.usage()
                print(f"Speaker Matching - Usage: {token_usage.input_tokens} input, {token_usage.output_tokens} output, {token_usage.total_tokens} total")
                
                break
                
            except Exception as e:
                if is_context_overflow_error(e):
                    if attempt < max_retries - 1:
                        print(" Context overflow detected. Retrying...")
                        continue
                    else:
                        print(f"Context overflow persisted after {max_retries} retries.")
                        raise
                else:
                    raise
        
        if result is None:
            raise Exception("Failed to get result after retries")
    
        match: SpeakerMatch = result.output
        # Extract the actual speaker name from the enum (the enum value is the character name)
        speaker = match.speaker.value if hasattr(match.speaker, 'value') else str(match.speaker)
        
        # Logging
        reasoning_log = f" | Reasoning: {match.reasoning[:100]}..." if _INCLUDE_REASONING_FIELDS else ""
        print(f"Matched dialogue to: {speaker}{reasoning_log}")
        
        return speaker
    
    except Exception as e:
        if is_systemic_llm_failure(e):
            # The endpoint itself failed (server down / 5xx): retrying this
            # line cannot help. Stop the run so the user can restart the
            # LLM and resume from the checkpoint.
            print(f"Systemic LLM failure - stopping run: {e}")
            raise
        print(f"Error matching speaker: {e}")
        traceback.print_exc()
        return "unknown"


async def llm_identify_characters_and_output_to_jsonl(
    text: str,
    async_openai_client,
    model_name: str,
    checkpoint: Optional[dict] = None,
) -> Tuple[List[Dict], Set[str], Dict[str, Dict]]:
    """
    TWO-PASS APPROACH: Extract all characters first, then attribute dialogue.

    Pass 1: Extract ALL characters from entire text (including dialogue)
    Consolidation: rewrite each character's accumulated description into a
    final scene-independent identity (per-character, resumable)
    Pass 2: Attribute speakers to dialogue (pure matching, no character creation)

    Resumable: when `checkpoint` is a verified checkpoint meta (see
    load_char_id_checkpoint), Pass 1 skips its already-completed batches,
    consolidation skips its already-consolidated characters, and Pass 2 starts
    from the persisted jsonl prefix. speaker_attributed_book.jsonl is written
    incrementally by the Pass 2 writer, never in one bulk write.

    Args:
        text: The full book text
        async_openai_client: OpenAI client for LLM calls
        model_name: Name of the LLM model to use
        checkpoint: Verified checkpoint meta from a prior run (None = fresh run)

    Returns:
        Tuple of (line_map, found_characters_set, character_map)
        - line_map: List of dicts with {"speaker": str, "line": str}
        - found_characters_set: Set of all character names found
        - character_map: Dict mapping character names to their demographic info
    """
    print("\nStarting TWO-PASS character identification...")
    
    # Preprocess text into simple sequence of items
    print("Preprocessing text (splitting mixed lines)...")
    processed_items = preprocess_text_into_lines(text)
    total_items = len(processed_items)
    print(f"Preprocessed into {total_items} items")

    # Fingerprint identifies this run (book text + model + config + prompts);
    # on a resume the stored one is reused (already verified against these inputs).
    fingerprint = checkpoint["fingerprint"] if checkpoint else char_id_fingerprint(text, model_name)

    # ==================== PASS 1: Extract ALL characters ====================
    print(f"\n{'='*80}")
    print("PASS 1: Extracting characters from ENTIRE text (narrator + dialogue)")
    print(f"{'='*80}")

    pass1_start = time.perf_counter()
    character_map = None
    # Resume-recovery detection: the failures recorded when this run started,
    # and a snapshot of the checkpoint's character map. Both are empty/None on
    # a fresh run, so a fresh run's recorded failures never trigger a redo -
    # there is no downstream state to redo yet.
    failed_before = set(checkpoint.get("pass1_failed_batches", [])) if checkpoint else set()
    map_before = (
        json.dumps(checkpoint["character_map"], sort_keys=True, ensure_ascii=False)
        if checkpoint else None
    )
    async for update in extract_all_characters_from_full_text(
        processed_items,
        async_openai_client,
        model_name,
        book_text=text,
        checkpoint=checkpoint,
        fingerprint=fingerprint,
    ):
        yield update
        character_map = update
    pass1_elapsed = time.perf_counter() - pass1_start

    # Pure book grounding (no LLM): rename canonicals that never occur in the
    # book text to the book's own spelling. Idempotent, so a resumed run is
    # safe (a grounded name occurs in the book -> second pass is a no-op).
    ground_character_names(character_map, text, fingerprint)

    # Failed-batch recovery (operator decision 2026-12-18): a retry that
    # succeeded AND changed the character map makes every shipped description
    # and speaker attribution stale - a recovered batch's UPDATEs can merge
    # new facts into already-consolidated entries. Reset consolidation and
    # invalidate Pass 2's output so both are redone against the recovered map.
    # A retry that legitimately extracts nothing changes no map and triggers
    # no redo; a batch that failed and failed again is not "recovered". (A
    # grounding self-heal rename between snapshot and loop end counts as a map
    # change - the safe direction: an extra redo, never a stale ship.)
    meta_after = _load_char_id_meta() or {}
    failed_after = set(meta_after.get("pass1_failed_batches", []))
    recovered = failed_before - failed_after
    map_changed = (
        map_before is not None
        and json.dumps(character_map, sort_keys=True, ensure_ascii=False) != map_before
    )
    redo_downstream = bool(recovered) and map_changed
    if checkpoint is not None:
        # Keep the in-memory checkpoint in step with the meta the Pass 1 loop
        # just wrote: consolidation's per-character saves read these fields
        # back, and a stale pass1_done_batches there would rewind the durable
        # record on the next save.
        for _key in ("pass1_done_batches", "pass1_total_batches", "pass1_complete"):
            if _key in meta_after:
                checkpoint[_key] = meta_after[_key]
        checkpoint["pass1_failed_batches"] = sorted(failed_after)
    if redo_downstream:
        print(
            f"Recovered {len(recovered)} failed Pass 1 batch(es) - redoing description "
            "consolidation and speaker attribution against the recovered map."
        )
        checkpoint["consolidation_done"] = []
        checkpoint["consolidation_complete"] = False
        checkpoint["line_map_prefix"] = []
        save_char_id_checkpoint(
            fingerprint,
            pass1_done_batches=checkpoint["pass1_done_batches"],
            pass1_total_batches=checkpoint["pass1_total_batches"],
            pass1_complete=checkpoint["pass1_complete"],
            character_map=character_map,
            consolidation_done=[],
            consolidation_complete=False,
            pass1_failed_batches=checkpoint["pass1_failed_batches"],
        )
        # Pass2LineWriter only truncates the jsonl on a non-empty prefix, so
        # empty the file explicitly or the redo would append to the stale
        # speaker attribution written against the pre-recovery map.
        empty_file("speaker_attributed_book.jsonl")
        yield (
            f"Recovered {len(recovered)} failed Pass 1 batch(es) - redoing description "
            "consolidation and speaker attribution against the recovered character map."
        )

    print("\nPASS 1 Complete!")
    print(f" PASS 1 (Character Extraction) took {pass1_elapsed:.2f}s ({pass1_elapsed/60:.2f} min)")
    print(f"Extracted {len(character_map) - 1} characters (excluding narrator)")

    # ==================== CONSOLIDATION: final scene-independent descriptions ====================
    # Rewrites each character's batch-accumulated description into a final
    # scene-independent identity, before the map ships and Pass 2 matches
    # dialogue against it. Resumable per character via the checkpoint.
    print(f"\n{'='*80}")
    print("CONSOLIDATION: Rewriting character descriptions into final identities")
    print(f"{'='*80}")
    if checkpoint and checkpoint.get("consolidation_complete"):
        print("Consolidation already complete (checkpoint) - skipping")
    else:
        consolidation_start = time.perf_counter()
        async for update in consolidate_character_descriptions(
            character_map, checkpoint, async_openai_client, model_name, fingerprint
        ):
            yield update
        consolidation_elapsed = time.perf_counter() - consolidation_start
        print(f" Consolidation took {consolidation_elapsed:.2f}s ({consolidation_elapsed/60:.2f} min)")

    # Save character_gender_map (final consolidated descriptions) before Pass 2
    print("Saving character_gender_map.json...")
    character_gender_map_pass1 = {
        "legend": {
            "1": "completely masculine",
            "2": "mostly masculine",
            "3": "moderately masculine",
            "4": "slightly masculine",
            "5": "neutral/unknown",
            "6": "slightly feminine",
            "7": "moderately feminine",
            "8": "mostly feminine",
            "9": "almost completely feminine",
            "10": "completely feminine"
        },
        "scores": character_map
    }
    write_json_to_file(character_gender_map_pass1, "character_gender_map.json")
    print("Character map saved")
    
    # ==================== PASS 2: Attribute speakers ====================
    print(f"\n{'='*80}")
    print("PASS 2: Attributing speakers to dialogue")
    print(f"{'='*80}")

    # On a resume this is the jsonl prefix loaded from the prior run; Pass 2
    # starts after it and appends only the remaining items.
    initial_line_map = checkpoint.get("line_map_prefix", []) if checkpoint else []

    pass2_start = time.perf_counter()
    line_map = None
    async for update in attribute_speakers_to_dialogue(
        processed_items,
        character_map,
        async_openai_client,
        model_name,
        initial_line_map=initial_line_map
    ):
        yield update
        line_map = update
    pass2_elapsed = time.perf_counter() - pass2_start

    print("\nPASS 2 Complete!")
    print(f" PASS 2 (Speaker Attribution) took {pass2_elapsed:.2f}s ({pass2_elapsed/60:.2f} min)")
    print(f"Attributed {sum(1 for item in line_map if item['speaker'] != 'narrator')} dialogue lines")
    
    # Build found_characters set (exclude special characters)
    found_characters = set(character_map.keys())
    found_characters.discard("narrator")
    found_characters.discard("unknown")
    
    # ==================== VALIDATION: Check for mismatches ====================
    print(f"\n{'='*80}")
    print("VALIDATION: Checking for speaker mismatches...")
    print(f"{'='*80}")
    
    # Extract all unique speakers from line_map
    speakers_in_output = set(item['speaker'] for item in line_map)
    speakers_in_character_map = set(character_map.keys())
    
    # Find speakers in output but not in character map
    invalid_speakers = speakers_in_output - speakers_in_character_map
    
    if invalid_speakers:
        print("MISMATCH DETECTED!")
        print(f"   Speakers in output NOT in character map: {sorted(invalid_speakers)}")
        print(f"   Count: {len(invalid_speakers)}")
        
        # Show sample occurrences
        print("\n   Sample occurrences:")
        for speaker in sorted(invalid_speakers)[:5]:  # Show first 5
            sample_lines = [item['line'][:60] + "..." if len(item['line']) > 60 else item['line'] 
                          for item in line_map if item['speaker'] == speaker][:2]
            print(f"   - '{speaker}':")
            for line in sample_lines:
                print(f"     • {line}")
    else:
        print("NO MISMATCHES FOUND!")
        print("   All speakers in output exist in character map.")

    # The jsonl is built incrementally by the Pass 2 writer (one append per
    # item, fsynced every CHAR_ID_CHECKPOINT_FLUSH_EVERY), so no bulk write
    # is needed here - the file already holds every line.

    print("\nStatistics:")
    print(f"   - Speakers in character map: {len(speakers_in_character_map)}")
    print(f"   - Unique speakers in output: {len(speakers_in_output)}")
    print(f"   - Invalid speakers: {len(invalid_speakers)}")
    print(f"{'='*80}\n")
    
    print(f"\n{'='*80}")
    print("TWO-PASS PROCESSING COMPLETE!")
    print(f"Total characters: {len(found_characters)}")
    print(f"Total items processed: {len(line_map)}")
    print(" Timing summary:")
    print(f"   - PASS 1 (Character Extraction): {pass1_elapsed:.2f}s ({pass1_elapsed/60:.2f} min)")
    print(f"   - PASS 2 (Speaker Attribution): {pass2_elapsed:.2f}s ({pass2_elapsed/60:.2f} min)")
    print(f"   - Total: {pass1_elapsed + pass2_elapsed:.2f}s ({(pass1_elapsed + pass2_elapsed)/60:.2f} min)")
    print(f"{'='*80}\n")

    # Durable failure summary: the runner keeps the last yielded string as the
    # step's completed progress, so a run that finished with batches still
    # recorded as failed says so here (the entry point's completion message
    # carries the same note for the UI). A redo run that cleared the failures
    # records nothing and yields no summary.
    meta_final = _load_char_id_meta() or {}
    failed_final = sorted(meta_final.get("pass1_failed_batches", []))
    if failed_final:
        listing = ", ".join(str(i + 1) for i in failed_final)  # 1-based for the human
        yield (
            f"Character identification finished with {len(failed_final)} failed Pass 1 "
            f"batch(es) still recorded (batch {listing}): characters from those batches may "
            "be missing; a resume retries them."
        )

    yield line_map, found_characters, character_map


def compute_pass1_batches(processed_items: List[Dict]) -> List[Tuple[int, int, List[str]]]:
    """Pure (no LLM) Pass 1 batcher using the exact token accumulation of the
    run loop: items are appended to a batch and it fires once the joined batch
    reaches MAX_BATCH_TOKENS. Boundaries depend only on the text, tokenizer,
    and MAX_BATCH_TOKENS, so a batch index is a stable item id across resumes
    of the same input (guarded by the checkpoint fingerprint).

    Returns [(start_idx, end_idx, batch), ...] where batch holds the non-empty
    content strings and [start_idx, end_idx) is the item range the batch
    covers (empty lines included), so progress yields match the original
    per-item sequence.
    """
    batches: List[Tuple[int, int, List[str]]] = []
    batch: List[str] = []
    start_idx = 0
    for idx, item in enumerate(processed_items):
        content = item["content"]
        if not content.strip():
            continue
        batch.append(content)
        if count_tokens("\n".join(batch)) >= MAX_BATCH_TOKENS:
            batches.append((start_idx, idx + 1, batch))
            batch = []
            start_idx = idx + 1
    if batch:
        batches.append((start_idx, len(processed_items), batch))
    return batches


def apply_extraction_updates(
    character_map: Dict[str, Dict],
    updates: Dict[str, Dict],
    renames: Dict[str, str],
) -> None:
    """Apply one Pass 1 batch's extraction result to the character map
    (drop renamed old keys, then add/update characters)."""
    for old_key in renames:
        if old_key in character_map:
            del character_map[old_key]
    character_map.update(updates)


async def extract_all_characters_from_full_text(
    processed_items: List[Dict],
    async_openai_client,
    model_name: str,
    book_text: str,
    checkpoint: Optional[dict] = None,
    fingerprint: str = "",
) -> Dict[str, Dict]:
    """
    PASS 1: Extract all characters from the entire text (narrator + dialogue).
    Processes ALL text content to build a complete character database.

    Resumable: batches with index below checkpoint['pass1_done_batches'] are
    skipped (their result is already folded into the checkpoint's
    character_map) - except batches recorded in checkpoint['pass1_failed_batches'],
    which a resume re-executes. A batch that fails after the bounded retry
    budget is recorded as failed (never as complete), surfaced as a yielded
    message, and the run continues; the checkpoint meta is rewritten after
    every newly completed batch and after every recorded failure. Before every
    batch extraction the map is book-grounded (ground_character_names), so
    per-batch name resolution always resolves onto the book-correct spelling
    of a character name.

    Args:
        processed_items: List of preprocessed items from preprocess_text_into_lines()
        async_openai_client: OpenAI client
        model_name: Model name
        book_text: Full book text (the grounding evidence for character names)
        checkpoint: Verified checkpoint meta from a prior run (None = fresh run)
        fingerprint: This run's fingerprint (checkpoint meta writes + seeding the
        deterministic gender-score picks in name resolution)

    Returns:
        Complete character_map with all characters and their demographics
    """
    character_map: Dict[str, Dict] = {}
    done_batches = 0
    if checkpoint is not None:
        character_map = dict(checkpoint["character_map"])
        done_batches = checkpoint["pass1_done_batches"]
    else:
        character_map = {
            "narrator": {
                "name": "narrator",
                "age": "adult",
                "gender": "female",
                "gender_score": 0,
                "description": "The narrator of the story"
            },
            "unknown": {
                "name": "unknown",
                "age": "adult",
                "gender": "unknown",
                "gender_score": 5,
                "description": "Unknown or ambiguous speaker"
            }
        }

    batches = compute_pass1_batches(processed_items)
    total_items = len(processed_items)

    # Recorded failures (0-based indices - the meta stores 0-based, the
    # user-facing message below prints 1-based): a resume re-executes exactly
    # these, even when they sit below the done frontier.
    failed_set: Set[int] = (
        set(checkpoint.get("pass1_failed_batches", [])) if checkpoint is not None else set()
    )
    # Consolidation state is invariant during Pass 1 - except on a resume that
    # re-executes a recorded failure below the done frontier (a completed
    # run's retry), where every save below happens AFTER consolidation ran.
    # Carry the checkpoint's consolidation fields through every save, or such
    # a save would erase consolidation progress the run already paid for. A
    # fresh run / mid-Pass-1 resume carries the (empty, incomplete) defaults,
    # identical to not passing them.
    cons_done_carry = (
        list(checkpoint.get("consolidation_done", [])) if checkpoint is not None else None
    )
    cons_complete_carry = (
        bool(checkpoint.get("consolidation_complete", False)) if checkpoint is not None else False
    )
    retried_below_done = False

    for batch_idx, (start_idx, end_idx, batch) in enumerate(batches):
        for item_idx in range(start_idx, end_idx):
            progress_pct = int((item_idx + 1) * 100 / total_items)
            yield (f"Pass 1: Extracting Characters. Progress: {item_idx + 1}/{total_items} ({progress_pct}%)")
            print(f"Pass 1 Progress: {item_idx + 1}/{total_items} ({progress_pct}%)")

        if batch_idx < done_batches and batch_idx not in failed_set:
            continue  # Completed in a prior run; result already in the checkpoint map.
        if batch_idx < done_batches:
            retried_below_done = True  # A recorded failure re-executed below the done frontier.

        # Ground the map before every extraction: a typo'd canonical (which a
        # guaranteed INSERT can create on a character's first corrupted
        # appearance) is renamed to the book's own spelling first, so per-batch
        # name resolution always resolves onto the book-correct key, this
        # batch's prompt and the checkpoint persisted after it carry grounded
        # names, and a resume of a poisoned checkpoint self-heals here.
        # Pure and idempotent; cheap against a minutes-long LLM batch.
        ground_character_names(character_map, book_text, fingerprint)

        try:
            updates, renames = await extract_character_info_from_batch(
                batch,
                character_map,
                async_openai_client,
                model_name,
                book_text,
                fingerprint,
            )
        except CharacterBatchExtractionFailed as e:
            # Content-level failure after the bounded retry budget: record the
            # batch as FAILED (never as complete), surface it in the step log
            # (yielded strings are the app's only channel), and keep going -
            # a resume re-executes recorded batches.
            cause = str(e.cause)
            cause_short = cause[:200] + ("..." if len(cause) > 200 else "")
            message = (
                f"Pass 1: batch {batch_idx + 1}/{len(batches)} failed - {cause_short}. "
                "Characters from this batch may be missing (recorded; a resume retries it)."
            )
            print(message)
            yield message
            failed_set.add(batch_idx)
            save_char_id_checkpoint(
                fingerprint,
                pass1_done_batches=batch_idx + 1,
                pass1_total_batches=len(batches),
                pass1_complete=(batch_idx + 1) == len(batches),
                character_map=character_map,
                consolidation_done=cons_done_carry,
                consolidation_complete=cons_complete_carry,
                pass1_failed_batches=sorted(failed_set),
            )
            continue

        apply_extraction_updates(character_map, updates, renames)
        if batch_idx in failed_set:
            # A resumed retry of a recorded failure succeeded: clear it.
            failed_set.discard(batch_idx)
        save_char_id_checkpoint(
            fingerprint,
            pass1_done_batches=batch_idx + 1,
            pass1_total_batches=len(batches),
            pass1_complete=(batch_idx + 1) == len(batches),
            character_map=character_map,
            consolidation_done=cons_done_carry,
            consolidation_complete=cons_complete_carry,
            pass1_failed_batches=sorted(failed_set),
        )

    if retried_below_done:
        # The loop has now scanned every batch (skipped or re-executed), so the
        # done frontier is the total. A retry's per-batch save below the old
        # frontier would otherwise leave the meta claiming an incomplete Pass 1
        # (done < total) while the jsonl may already hold Pass 2's output - a
        # state the resume loader rejects, turning the next resume into a fresh
        # re-run. Only fires when a recorded failure was re-executed below the
        # frontier (a fresh run's last batch save already wrote done=total).
        save_char_id_checkpoint(
            fingerprint,
            pass1_done_batches=len(batches),
            pass1_total_batches=len(batches),
            pass1_complete=True,
            character_map=character_map,
            consolidation_done=cons_done_carry,
            consolidation_complete=cons_complete_carry,
            pass1_failed_batches=sorted(failed_set),
        )

    # Degenerate case (no batchable text): still persist a complete Pass 1 so
    # the Pass 2 progress written afterwards is checkpointed too.
    if checkpoint is None and not batches:
        save_char_id_checkpoint(
            fingerprint,
            pass1_done_batches=0,
            pass1_total_batches=0,
            pass1_complete=True,
            character_map=character_map,
        )

    # Return character_map for downstream processing
    yield character_map


async def attribute_speakers_to_dialogue(
    processed_items: List[Dict],
    character_map: Dict[str, Dict],
    async_openai_client,
    model_name: str,
    initial_line_map: Optional[List[Dict]] = None
) -> List[Dict]:
    """
    PASS 2: Attribute speakers to dialogue lines.
    Pure matching problem - all characters have been pre-extracted.

    Resumable: `initial_line_map` is the jsonl prefix loaded from a prior run;
    the loop starts at len(initial_line_map) and every entry (narrator and
    dialogue) is appended to speaker_attributed_book.jsonl as it is produced,
    fsynced every CHAR_ID_CHECKPOINT_FLUSH_EVERY items. get_context_for_item
    keeps working unchanged because the in-memory line_map is exactly the
    loaded prefix.

    Args:
        processed_items: List of preprocessed items
        character_map: Complete character database from Pass 1
        async_openai_client: OpenAI client
        model_name: Model name
        initial_line_map: Entries already persisted to the jsonl (resume), or None

    Returns:
        line_map with speaker attributions for all items
    """
    global _PASS2_WRITER

    line_map: List[Dict] = list(initial_line_map) if initial_line_map else []
    total_items = len(processed_items)
    start_idx = len(line_map)

    # Pass the loaded prefix so a resume rewrites the jsonl to the durable
    # prefix (dropping any torn trailing line) before appending new items.
    writer = Pass2LineWriter(prefix_entries=initial_line_map)
    _PASS2_WRITER = writer
    try:
        for idx in range(start_idx, total_items):
            progress_pct = int((idx + 1) * 100 / total_items)
            yield (f"Pass 2: Attributing Speakers. Progress: {idx + 1}/{total_items} ({progress_pct}%)")
            print(f"Pass 2 Progress: {idx + 1}/{total_items} ({progress_pct}%)")

            item = processed_items[idx]
            item_type = item["type"]
            content = item["content"]

            # Narrator items - no speaker attribution needed
            if item_type == "narrator" or not content.strip():
                entry = {"speaker": "narrator", "line": content}
            else:
                # Dialogue items - identify speaker
                context_before_text, context_after_text = get_context_for_item(
                    processed_items,
                    idx,
                    line_map,
                    MAX_CONTEXT_TOKENS_PER_DIRECTION
                )

                # Add full original line to context for dialogue tag extraction
                full_original_line = item["original_line"]
                enhanced_context_before = f"{context_before_text}\n\n[CURRENT LINE WITH DIALOGUE TAGS]: {full_original_line}"

                # Identify speaker (now purely matching - no character creation)
                speaker = await identify_speaker_for_dialogue_matching_only(
                    content,  # dialogue fragment
                    enhanced_context_before,
                    context_after_text,
                    character_map,
                    async_openai_client,
                    model_name
                )
                entry = {"speaker": speaker, "line": content}

            line_map.append(entry)
            writer.append(entry)
        writer.flush()
    finally:
        writer.close()
        _PASS2_WRITER = None

    yield line_map