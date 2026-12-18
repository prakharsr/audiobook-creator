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

Central settings module (centralize-tunables-in-settings).

Every LLM / TTS env knob is read exactly ONCE here and imported by its
consumers, so the "single source of truth" really is single. Values were moved
verbatim from the feature files (move, don't alter) — no default changed.

Conventions:
  - Env-overridable knobs are read with their original env var name and
    original default here.
  - Knobs that were plain module constants (e.g. the retry backoff values) are
    kept as named constants so behaviour is unchanged; they are not newly
    env-overridable.
  - Derived values that depend on other knobs (INTER_LINE_SILENCE_MS,
    REF_CLIP_SPEECH_BUDGET_S) are computed here, once.

Not moved here (intentionally left at their call sites):
  - Serving-stack deployment knobs in scripts/serve_qwen3_tts.py (the vLLM-omni
    server itself: device, deploy profile, per-role URLs).
  - Probe / verification / test scripts (probe_*, live_check_*, verify_*,
    test_*), which are dev tools, not the production pipeline.

One exception to that last item, recorded rather than left implicit:
  - GUARD_SUBPROCESS_TIMEOUT, the bound on the guard suites' own subprocess
    calls. It is a dev-tool knob, not an LLM or TTS knob, and it lives here
    because two guard files read it (`tests/test_app_dependency_lock.py` and,
    since it bounds that file's `git ls-files` listing,
    `tests/test_character_name_resolution.py`; a third consumer,
    `tests/test_handoff_runbook_claims.py`, was retired 2026-12-14 when its
    document left the repo): left
    at their call sites it would be a literal per call, which is the absence
    (one call bounded at 300 s, one at 120 s, one unbounded) that the bound
    closed on 2026-12-01. centralize-tunables-
    in-settings wants one home for a knob that has more than one consumer,
    and this is the project's settings module.
"""

import hashlib
import os
from dotenv import load_dotenv

load_dotenv()


# ─────────────────────────────────────────────────────────────────────────────
# Shared text-LLM knobs (was utils/llm_utils.py)
# ─────────────────────────────────────────────────────────────────────────────

# Legacy no-thinking toggle for non-thinking models. ONE canonical parse here;
# the per-request wire logic (get_thinking_extra_body) reads it from llm_utils,
# which imports this. The probe script keeps its own "true" default (it forces
# thinking ON for coverage) and does not import this.
NO_THINK_MODE = os.environ.get("NO_THINK_MODE", "false")

# Hosted-provider mode (the "no GPU" route, issue #40). Strict hosted OpenAI-compatible
# endpoints reject the vLLM / llama.cpp-specific fields the local stack needs: measured
# 2026-12-18 against Gemini's compatibility endpoint, a request carrying
# chat_template_kwargs / top_k / min_p / repetition_penalty fails with 400 "Unknown name",
# and the default reasoning level (xhigh) is rejected by gemini-3.5-flash-lite too.
# When this is exactly "true" (same lower-case convention as NO_THINK_MODE), the wire
# sends none of those fields - no chat_template_kwargs, no reasoning_effort, no
# top_k / min_p / repetition_penalty. temperature and top_p still go out: standard
# OpenAI fields every compatible endpoint accepts. NO_THINK_MODE is inert on this
# route (its only wire and fingerprint effect runs through these fields). Default
# "false" keeps local-stack payloads byte-identical.
HOSTED_PROVIDER = os.environ.get("HOSTED_PROVIDER", "false")

# Whether to include reasoning/thinking fields in pydantic output schemas.
LLM_SCHEMA_REASONING_FIELDS = os.environ.get("LLM_SCHEMA_REASONING_FIELDS", "false")

# Per-request reasoning level for thinking-capable models (Qwen3.8 family on
# llama.cpp, started WITHOUT reasoning baked into the chat template).
#   LLM_REASONING_EFFORT                  - global default level for all tasks
#   LLM_REASONING_EFFORT_SPEAKER_MATCHING - stage-2 per-line speaker matching (hot path)
LLM_REASONING_EFFORT = os.environ.get("LLM_REASONING_EFFORT", "xhigh")
LLM_REASONING_EFFORT_SPEAKER_MATCHING = os.environ.get("LLM_REASONING_EFFORT_SPEAKER_MATCHING", "high")

# Sampling parameters (was utils/llm_utils.py get_sampling_params()). Values
# follow the Qwen3.8-27B model card, Thinking Mode set, and are verified on the recommended
# Qwen4-35B-A3B; each is env-overridable.
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", 1.0))
LLM_TOP_P = float(os.environ.get("LLM_TOP_P", 0.95))
LLM_TOP_K = int(os.environ.get("LLM_TOP_K", 20))
LLM_MIN_P = float(os.environ.get("LLM_MIN_P", 0.0))
LLM_REPETITION_PENALTY = float(os.environ.get("LLM_REPETITION_PENALTY", 1.0))

# Retry configuration (was utils/llm_utils.py module constants; values unchanged,
# not env-overridable — kept as constants to preserve current behaviour exactly).
MAX_RETRIES = 3
BASE_DELAY = 0.1  # Base delay in seconds
MAX_DELAY = 10  # Maximum delay in seconds

# Global request timeouts (agent-parameters). One knob for text-based LLM calls,
# one for audio-generation calls; both env-overridable per deployment.
LLM_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "1800"))
TTS_TIMEOUT = int(os.environ.get("TTS_TIMEOUT", "600"))

# The bound on a guard's own subprocess calls (the runbook filter stages and the `git` / `uv` reads in
# the dependency guard). One knob, not a per-file literal: an unbounded `subprocess.run` lets one
# wedged `grep -E` / `sed -E` / `git` hang the guard, its printed tally, and the workflow step that
# runs it — measured 2026-12-01 with step 0's `sed` replaced by a looping program, the run printed
# nothing at all and had to be killed. A single bounded attempt with no retry: these are local,
# idempotent reads over fixed input, so a hang is a wedged binary to surface by name, not a transient
# provider failure to wait out (retry-backoff-and-error-taxonomy's "single failure bubbles up" case).
# How its value reads, both measured: an empty or non-numeric value aborts this module's import — the
# same `int()` sharpness every knob here carries, and it reaches the app and the four guard files that
# import settings, not just the guards; 0 or a negative number is a bound that fires at once rather
# than "no bound", and a fired bound names both readings (a wedge, or this knob below what the call
# needs) because a healthy `git` and a healthy `uv` trip it at 0. Importing this module also runs
# `load_dotenv()` above, so a guard that reads this knob reads the untracked `.env` too. That union
# still reaches this value: `tests/test_app_dependency_lock.py` now denies the `UV_*` namespace to its
# `uv export` child (measured 2026-12-01: `UV_PROJECT` there otherwise sends uv to another directory's
# lock, which fails the guard for a reason that is not in the repo), and filtering a child process says
# nothing about what this module itself imports from the environment.
GUARD_SUBPROCESS_TIMEOUT = int(os.environ.get("GUARD_SUBPROCESS_TIMEOUT", "300"))


# ─────────────────────────────────────────────────────────────────────────────
# Character identification / extraction (was utils/character_extraction_llm.py)
# ─────────────────────────────────────────────────────────────────────────────

MAX_CONTEXT_WINDOW = int(os.environ.get("MAX_CONTEXT_WINDOW", "90000"))  # Total API context window
MAX_BATCH_TOKENS = int(os.environ.get("MAX_BATCH_TOKENS", "40000"))  # Tokens per batch (before overhead)
MAX_CONTEXT_TOKENS_PER_DIRECTION = int(os.environ.get("MAX_CONTEXT_TOKENS_PER_DIRECTION", "3000"))  # Tokens per direction
MAX_CONTEXT_LINES = int(os.environ.get("MAX_CONTEXT_LINES", "15"))  # Fallback line limit
NAME_MAX_EDIT_DISTANCE = int(os.environ.get("NAME_MAX_EDIT_DISTANCE", "2"))  # Whole-name typo threshold (name resolution + book grounding)
NAME_ABBREVIATION_MIN_TOKEN_LENGTH = int(os.environ.get("NAME_ABBREVIATION_MIN_TOKEN_LENGTH", "3"))  # Abbreviation/nickname link: minimum length of the shorter token (whole-token prefix/suffix, name resolution)

# jsonl items per fsync for the resumable two-pass checkpoint.
CHAR_ID_CHECKPOINT_FLUSH_EVERY = int(os.environ.get("CHAR_ID_CHECKPOINT_FLUSH_EVERY", "5"))

# Bounded retry for a Pass 1 batch's content-level failures (schema failure after
# the agent's own retries, a 4xx, a persistent context overflow, unclassified):
# exponential backoff with jitter between attempts, and the batch is recorded as
# failed in the checkpoint when the budget runs out. Systemic endpoint failures
# bypass this loop entirely (the run stops; the checkpoint resumes it). Plain
# constants, matching the MAX_RETRIES / BASE_DELAY / MAX_DELAY precedent above.
CHAR_ID_BATCH_MAX_ATTEMPTS = 3
CHAR_ID_BATCH_RETRY_BASE_DELAY_S = 1.0
CHAR_ID_BATCH_RETRY_MAX_DELAY_S = 10.0


# ─────────────────────────────────────────────────────────────────────────────
# Per-task LLM endpoints (base URL / api key / model)
# ─────────────────────────────────────────────────────────────────────────────

# Character identification (Pass 1 extraction + Pass 2 speaker matching). The model-name
# defaults name the identifier the maintainer's verified server serves; another server may
# name the same model differently — set the env var to match what yours serves.
CHARACTER_IDENTIFICATION_LLM_BASE_URL = os.environ.get("CHARACTER_IDENTIFICATION_LLM_BASE_URL", "http://localhost:1234/v1")
CHARACTER_IDENTIFICATION_LLM_API_KEY = os.environ.get("CHARACTER_IDENTIFICATION_LLM_API_KEY", "lm-studio")
CHARACTER_IDENTIFICATION_LLM_MODEL_NAME = os.environ.get("CHARACTER_IDENTIFICATION_LLM_MODEL_NAME", "Qwen4-35B-A3B RadixArk NVFP4")

# Voice design generation. Falls back to the character-identification endpoint
# when its own VOICE_DESIGN_LLM_* vars are unset (same chain as before).
VOICE_DESIGN_LLM_BASE_URL = os.environ.get(
    "VOICE_DESIGN_LLM_BASE_URL",
    os.environ.get("CHARACTER_IDENTIFICATION_LLM_BASE_URL", "http://localhost:1234/v1"),
)
VOICE_DESIGN_LLM_API_KEY = os.environ.get(
    "VOICE_DESIGN_LLM_API_KEY",
    os.environ.get("CHARACTER_IDENTIFICATION_LLM_API_KEY", "lm-studio"),
)
VOICE_DESIGN_LLM_MODEL_NAME = os.environ.get(
    "VOICE_DESIGN_LLM_MODEL_NAME",
    os.environ.get("CHARACTER_IDENTIFICATION_LLM_MODEL_NAME", "Qwen4-35B-A3B RadixArk NVFP4"),
)
# Concurrency cap for the voice design stage. The prompt's differentiation
# constraint binds only within a gender, so characters of different genders run
# as independent sequential chains (one LLM call in flight per chain) and 2 is
# the natural default; 1 degrades the stage back to fully sequential.
VOICE_DESIGN_LLM_MAX_PARALLEL_REQUESTS_BATCH_SIZE = int(os.environ.get("VOICE_DESIGN_LLM_MAX_PARALLEL_REQUESTS_BATCH_SIZE", 2))

# Emotion-tag addition.
EMOTION_TAG_ADDITION_LLM_BASE_URL = os.environ.get("EMOTION_TAG_ADDITION_LLM_BASE_URL", "http://localhost:1234/v1")
EMOTION_TAG_ADDITION_LLM_API_KEY = os.environ.get("EMOTION_TAG_ADDITION_LLM_API_KEY", "lm-studio")
EMOTION_TAG_ADDITION_LLM_MODEL_NAME = os.environ.get("EMOTION_TAG_ADDITION_LLM_MODEL_NAME", "Qwen4-35B-A3B RadixArk NVFP4")
EMOTION_TAG_ADDITION_LLM_MAX_PARALLEL_REQUESTS_BATCH_SIZE = int(os.environ.get("EMOTION_TAG_ADDITION_LLM_MAX_PARALLEL_REQUESTS_BATCH_SIZE", 1))
MAX_INPUT_TOKENS = int(os.environ.get("MAX_INPUT_TOKENS", "500"))  # Max tokens per chunk for emotion processing
EMOTION_CONTEXT_WINDOW_SIZE = int(os.environ.get("EMOTION_CONTEXT_WINDOW_SIZE", "2"))  # Number of lines before/after emotion keyword


# ─────────────────────────────────────────────────────────────────────────────
# TTS core (was generate_audiobook.py)
# ─────────────────────────────────────────────────────────────────────────────

TTS_BASE_URL = os.environ.get("TTS_BASE_URL", "http://localhost:8880/v1")
TTS_API_KEY = os.environ.get("TTS_API_KEY", "not-needed")
TTS_MODEL = os.environ.get("TTS_MODEL", "kokoro")
TTS_SPEED = float(os.environ.get("TTS_SPEED", "0.85"))  # Playback speed multiplier (Kokoro/Orpheus); not used for Qwen3-TTS
TTS_MAX_PARALLEL_REQUESTS_BATCH_SIZE = int(os.environ.get("TTS_MAX_PARALLEL_REQUESTS_BATCH_SIZE", 1))

# Qwen3-TTS VoiceDesign endpoint.
QWEN3_TTS_MODEL_NAME = os.environ.get("QWEN3_TTS_MODEL_NAME", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
QWEN3_TTS_LANGUAGE = os.environ.get("QWEN3_TTS_LANGUAGE", "English")
QWEN3_TTS_MAX_NEW_TOKENS = int(os.environ.get("QWEN3_TTS_MAX_NEW_TOKENS", 4096))

# Qwen3-TTS Base (voice cloning) endpoint.
QWEN3_TTS_CLONE_BASE_URL = os.environ.get("QWEN3_TTS_CLONE_BASE_URL", "http://localhost:8092/v1")
QWEN3_TTS_CLONE_API_KEY = os.environ.get("QWEN3_TTS_CLONE_API_KEY", "not-needed")
QWEN3_TTS_CLONE_MODEL_NAME = os.environ.get("QWEN3_TTS_CLONE_MODEL_NAME", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")

# Hard ceiling on the voice-design instruction length. The Qwen3-TTS VoiceDesign
# server rejects `instructions` longer than this (vLLM-omni default 500; served
# with a raised --tts-max-instructions-length). Single source of truth shared by
# the serve script, the voice-design prompt + schema guard, and the client-side
# guard in reference_clip_generation.py.
MAX_INSTRUCTION_CHARS = int(os.environ.get("QWEN3_TTS_MAX_INSTRUCTION_CHARS", "1000"))

# Hard upper bound on reference-clip length. Clips longer than this garble the
# Base model's cloned output. Shared by generate_audiobook.py (rejecting
# over-long narrator voices) and reference_clip_generation.py (capping clips).
MAX_REF_CLIP_DURATION_S = float(os.environ.get("QWEN3_TTS_MAX_REF_CLIP_DURATION_S", "10.0"))

# Inter-line silence, applied only for the qwen3-tts engine (derived from TTS_MODEL).
INTER_LINE_SILENCE_MS = int(os.environ.get("INTER_LINE_SILENCE_MS", "800" if TTS_MODEL == "qwen3-tts" else "0"))


# ─────────────────────────────────────────────────────────────────────────────
# Reference-clip generation extras (was utils/reference_clip_generation.py)
# ─────────────────────────────────────────────────────────────────────────────

# VoiceDesign endpoint used to RENDER reference clips (distinct from the
# generate_audiobook.py QWEN3_TTS_* client; both default to the same VoiceDesign model).
QWEN3_TTS_VOICE_DESIGN_BASE_URL = os.environ.get("QWEN3_TTS_VOICE_DESIGN_BASE_URL", "http://localhost:8091/v1")
QWEN3_TTS_VOICE_DESIGN_API_KEY = os.environ.get("QWEN3_TTS_VOICE_DESIGN_API_KEY", "not-needed")
QWEN3_TTS_VOICE_DESIGN_MODEL_NAME = os.environ.get("QWEN3_TTS_VOICE_DESIGN_MODEL_NAME", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")

# Concurrency for VoiceDesign rendering of reference clips: LOCKED at 1,
# deliberately NOT env-tunable. Measured (A/B 2026-10-04, full KV floor
# 95,136 tokens / 23.23x): c=1 clean across all 63 clips, while c=23 flipped
# the top-of-band male (goyle) into a female draw and the low female
# (fat lady) into a male draw. QWEN3_TTS_REF_CLIP_CONCURRENCY is therefore
# ignored by the clip path; the audiobook stage keeps its own knob
# (TTS_MAX_PARALLEL_REQUESTS_BATCH_SIZE) pending its own A/B.
REF_CLIP_CONCURRENCY = 1

# Trailing silence appended to each clip to prevent voice bleed-over; counts
# toward MAX_REF_CLIP_DURATION_S.
REF_CLIP_SILENCE_S = float(os.environ.get("QWEN3_TTS_REF_CLIP_SILENCE_S", "1.0"))

# Hard cap on the SPOKEN content of a generated clip. Kept well under the absolute
# ceiling because the Base cloner intermittently bleeds a reference's trailing
# words into generated audio, and shorter references bleed less. A render over
# this budget falls through to the next, shorter candidate text. Clamped so it
# can never exceed the absolute duration cap.
REF_CLIP_SPEECH_BUDGET_S = min(
    float(os.environ.get("QWEN3_TTS_REF_CLIP_SPEECH_BUDGET_S", "7.5")),
    MAX_REF_CLIP_DURATION_S - REF_CLIP_SILENCE_S,
)

# Fixed reference text spoken by every character's clip (the cloned voice's
# timbre comes from voice_design_instruction, not the words spoken). Three tiers
# of decreasing length are tried longest-first; a render over REF_CLIP_SPEECH_BUDGET_S
# falls through to the next, shorter tier.
REFERENCE_CLIP_TEXT = os.environ.get(
    "QWEN3_TTS_REF_CLIP_TEXT",
    "The calm evening settled in and the small quiet room felt warm and still.",
)
REFERENCE_CLIP_TEXT_FALLBACK_1 = os.environ.get(
    "QWEN3_TTS_REF_CLIP_TEXT_FALLBACK_1",
    "The calm evening settled in and the quiet room felt warm.",
)
REFERENCE_CLIP_TEXT_FALLBACK_2 = os.environ.get(
    "QWEN3_TTS_REF_CLIP_TEXT_FALLBACK_2",
    "The calm evening settled over the quiet room.",
)


# ─────────────────────────────────────────────────────────────────────────────
# Audio quality analysis (was utils/audio_quality_analysis.py)
# ─────────────────────────────────────────────────────────────────────────────

ENABLE_AUDIO_QUALITY_CHECK = os.getenv("ENABLE_AUDIO_QUALITY_CHECK", "true").lower() == "true"
AUDIO_QUALITY_MAX_RETRIES = int(os.getenv("AUDIO_QUALITY_MAX_RETRIES", "3"))
ENABLE_AUDIO_QUALITY_DEBUG = os.getenv("ENABLE_AUDIO_QUALITY_DEBUG", "false").lower() == "true"
AUDIO_QUALITY_DEBUG_DIR = os.getenv("AUDIO_QUALITY_DEBUG_DIR", "debug_audio_errors")


def deterministic_rng_seed(*parts: str) -> str:
    """Stable per-item RNG seed for deterministic random selection (N1).

    sha256 over the identifying parts (e.g. book fingerprint + character name) so a
    re-run with identical inputs picks the same value while different characters
    keep independent variety. Pure function - never seeded from wall-clock time or
    process state, so results reproduce across runs and processes.
    """
    return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
