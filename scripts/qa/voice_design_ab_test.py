"""
Audiobook Creator - Voice Design A/B Test (dev tool, not part of the production pipeline)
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

---

Purpose
-------
Dean Thomas (male, child) rendered with a girl's voice from the production
reference-clip run. This script tests whether the gender flip is caused by the
voice_design_instruction text or is inherent instability of the VoiceDesign
model at the male-child register:

  - CONTROL: the current production instruction (read LIVE from
    character_gender_map.json, so it always matches what the pipeline has),
    rendered with 10 distinct explicit seeds -> measures flip rate of the
    current prompt.
  - 5 VARIANTS: each isolates a different hypothesis about the prompt text
    (see VARIANTS below), rendered 1x each by default (raise with
    --variant-renders for stronger evidence per variant).
  - SEED PROBE: re-renders the control's first seed and compares WAV sha256,
    to verify empirically that the live server honours per-request seed
    (needed to trust reproducibility of any good render).

Confound control: renders are STRICTLY SEQUENTIAL (one request in flight at a
time), so a flip in this arm can only come from the instruction, not from the
server batching. The version this restriction used to wait on (v0.28) is stale:
the cross-request timbre-leak question closed on 2026-10-03, under that date's
voice-design prompt, at concurrency 20 with zero gender flips; and the clip stage
was locked to c=1 in code on 2026-10-04 after a c=23 app-flow render flipped both
ways, so sequential is now what the shipped clip stage does, not merely what this
harness chooses. Nothing in this repo has booted at the pairing recorded in
SERVING_STACK_PINS (scripts/serve_qwen3_tts.py), so this stays the sequential arm
and the by-ear listen stays the only pass criterion.

Usage (repo root, two terminals)
--------------------------------
  ./scripts/serve_qwen3_tts.sh voicedesign                  # terminal 1
  .venv/bin/python scripts/qa/voice_design_ab_test.py          # terminal 2
  .venv/bin/python scripts/qa/voice_design_ab_test.py --only v3_stripped --variant-renders 10

Multi-character template gate (WP3) — TWO PHASES (the design LLM and the
dual-GPU TTS stack cannot share VRAM, so one model is loaded at a time):
  PHASE 1 (design LLM up, TTS server DOWN):
  .venv/bin/python scripts/qa/voice_design_ab_test.py --multi default --generate-only
    Freshly generate each character's instruction under the CURRENT utils.prompts
    template through the production path (6 LLM calls), write
    reference_clips/ab_test_multi/<run-UTC>/new_instructions.json, print the
    instructions for review, and exit. No TTS server needed.
  PHASE 2 (TTS server up, design LLM down):
  .venv/bin/python scripts/qa/voice_design_ab_test.py --multi default --new-from <phase-1 path>
    For each character in the default set (dean thomas, ginny weasley, hermione
    granger, albus dumbledore, ronald weasley, lily potter -- spans gender x age):
    render 'current' (the live-map instruction) and 'new' (from --new-from)
    x --renders each, interleaved per clip and strictly sequential (one request
    in flight; the batch-decode leak is deliberately excluded).
  .venv/bin/python scripts/qa/voice_design_ab_test.py --multi "a,b" --renders 10
    (custom character set / render count)
  (Running --multi without --generate-only/--new-from does both phases in one
  process and needs BOTH servers up simultaneously - only possible with enough
  VRAM to co-locate them.)

Run with nothing else hitting the TTS server (one LLM-driving process at a time).
By-ear is the ground truth; F0 in the manifest is advisory.

Output:
  single-char mode: reference_clips/ab_test_<char>/<run-UTC>/*.wav + manifest.json
  multi mode:       reference_clips/ab_test_multi/<run-UTC>/<char>/*.wav +
                    new_instructions.json + manifest.json (provenance per clip:
                    arm, instruction text, seed, sha256, duration, F0 median,
                    quality result).
"""

import argparse
import asyncio
import hashlib
import io
import json
import os
import re
import sys
import wave
from datetime import datetime, timezone

import httpx
import numpy as np

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from dotenv import load_dotenv

load_dotenv(os.path.join(REPO_ROOT, ".env"))

from utils.llm_settings import (
    QWEN3_TTS_VOICE_DESIGN_BASE_URL,
    QWEN3_TTS_VOICE_DESIGN_API_KEY,
    QWEN3_TTS_VOICE_DESIGN_MODEL_NAME,
    QWEN3_TTS_LANGUAGE,
    QWEN3_TTS_MAX_NEW_TOKENS,
    REFERENCE_CLIP_TEXT,
    TTS_TIMEOUT,
    VOICE_DESIGN_LLM_BASE_URL,
    VOICE_DESIGN_LLM_API_KEY,
    VOICE_DESIGN_LLM_MODEL_NAME,
)
from utils.audio_quality_analysis import validate_wav_audio, wav_duration_seconds
from utils.prompts import VOICE_DESIGN_PROMPT_VERSION

CHARACTER_MAP_PATH = os.path.join(REPO_ROOT, "character_gender_map.json")
SPEAKER_BOOK_PATH = os.path.join(REPO_ROOT, "speaker_attributed_book.jsonl")
DEFAULT_CHAR = "dean thomas"

# Default set for the multi-character template gate: spans gender x age
# (male/female x child/elderly/adult). The set is the eval's golden dataset
# for the voice-design prompt; it lives with the harness (a dev tool, not the
# production pipeline) and is overridable via --multi.
DEFAULT_EVAL_CHARACTERS = [
    "dean thomas",       # male, child
    "ginny weasley",     # female, child
    "hermione granger",  # female, child
    "albus dumbledore",  # male, elderly
    "ronald weasley",    # male, child
    "lily potter",       # female, adult
    "dudley dursley",    # male, child - bratty-boy texture class (2026-09-26 c=20 flip)
]

# The 5 hypothesis variants. Each changes ONE thing relative to the current
# production instruction, so a listener can attribute the effect:
#   v1_minimal     - gender + age only. Floor control: can the model do a male
#                    child at all with minimal instructions?
#   v2_short_boy   - short, gender-anchored, drops ALL high/breathy/bright
#                    acoustic vocabulary. Is brevity + anchor enough?
#   v3_stripped    - current instruction minus the feminine-coded acoustics
#                    ("clear treble" -> "clear voice", drop "slightly breathy",
#                    drop "bright"). Are those specific words the cause?
#   v4_disambiguated - current instruction + one explicit
#                    "high for a boy and not a girl's voice" clause. Does
#                    explicit disambiguation fix the same content?
#   v5_scene       - scene framing (boy cheering at his soccer team), minimal
#                    abstract acoustic vocabulary. Does a character-grounded
#                    description beat an acoustic-attribute list?
VARIANTS = [
    (
        "v1_minimal",
        "A male voice, around 10 years old.",
    ),
    (
        "v2_short_boy",
        "A male voice, around 10 years old. A young boy with a plain, "
        "enthusiastic voice, eager and direct, with a lively medium-fast pace.",
    ),
    (
        "v3_stripped",
        "A male voice, around 10 years old, a young boy's clear voice, high "
        "for a boy, with a plain, enthusiastic tone and lively medium-fast "
        "pace. Light forward-placed resonance with smooth vocal texture, and "
        "upward inflection. Earnest, direct, and supportive, with quick "
        "soccer-shouting energy, suitable for portraying a supportive young "
        "Gryffindor classmate.",
    ),
    (
        "v4_disambiguated",
        "A male voice, around 10 years old, a young boy's clear treble, high "
        "for a boy and not a girl's voice, with a plain, enthusiastic tone "
        "and lively medium-fast pace. Light forward-placed resonance with "
        "smooth vocal texture, slightly breathy, and bright upward "
        "inflection. Earnest, direct, and supportive, with quick "
        "soccer-shouting energy, suitable for portraying a supportive young "
        "Gryffindor classmate.",
    ),
    (
        "v5_scene",
        "A male voice, around 10 years old. The eager voice of a young boy "
        "shouting encouragement at his soccer team: quick, loud, and excited, "
        "with a plain straightforward delivery. Suitable for portraying an "
        "enthusiastic young boy supporting his friend.",
    ),
]


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def f0_median_hz(wav_bytes: bytes) -> float | None:
    """Median F0 (Hz) via per-frame autocorrelation. Auxiliary signal only -
    by-ear is the ground truth (prepubertal boy and girl bands overlap)."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if pcm.ndim > 1:
            pcm = pcm.mean(axis=1)
        frame, hop = int(sr * 0.08), int(sr * 0.02)
        min_lag, max_lag = int(sr / 500), int(sr / 60)
        f0s = []
        for i in range(0, len(pcm) - frame, hop):
            seg = pcm[i:i + frame]
            if np.sqrt(np.mean(seg ** 2)) < 0.02:
                continue
            seg = seg - seg.mean()
            ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
            if max_lag > len(ac):
                continue
            peak = ac[min_lag:max_lag]
            if peak.max() <= 0:
                continue
            f0s.append(sr / (int(np.argmax(peak)) + min_lag))
        return float(np.median(f0s)) if f0s else None
    except Exception:
        return None


def load_map_scores() -> dict:
    with open(CHARACTER_MAP_PATH, encoding="utf-8") as f:
        full = json.load(f)
    return full.get("scores", full)


def load_control_instruction(char: str) -> str:
    info = load_map_scores().get(char)
    if not info or not info.get("voice_design_instruction"):
        sys.exit(f"Error: no voice_design_instruction for '{char}' in {CHARACTER_MAP_PATH}")
    return info["voice_design_instruction"]


async def generate_new_instructions(char_names: list, out_path: str) -> dict:
    """Stage A of the multi gate: freshly generate each character's
    voice_design_instruction under the CURRENT utils.prompts template, through
    the exact production path (same pydantic-ai call as
    utils/voice_design_generation.generate_voice_designs), so the eval measures
    what the pipeline would actually emit. Writes {name: instruction} to
    out_path. Any failed generation voids the run: an incomplete arm would make
    the comparison meaningless.
    """
    from openai import AsyncOpenAI
    from utils.file_utils import read_jsonl
    from utils.llm_utils import check_if_llm_is_up
    from utils.voice_design_generation import (
        _character_map_fingerprint,
        collect_dialogue_samples_per_character,
        generate_voice_design_for_character,
    )

    if not os.path.exists(SPEAKER_BOOK_PATH):
        sys.exit(f"Error: {SPEAKER_BOOK_PATH} not found - dialogue samples are required for stage A")

    character_map = load_map_scores()
    missing = [n for n in char_names if n not in character_map]
    if missing:
        sys.exit(f"Error: not found in {CHARACTER_MAP_PATH}: {missing}")

    model_name = VOICE_DESIGN_LLM_MODEL_NAME
    # No client-level timeout - the same import-time copy of LLM_TIMEOUT the shipped voice-design
    # entry point no longer carries: every request here names its own (the health check through
    # `check_if_llm_is_up`, the agent run through `build_model_settings`). Held by
    # tests/test_character_name_resolution.py case 26, which reads every tracked source.
    client = AsyncOpenAI(base_url=VOICE_DESIGN_LLM_BASE_URL, api_key=VOICE_DESIGN_LLM_API_KEY)
    try:
        is_up, message = await check_if_llm_is_up(client, model_name)
        if not is_up:
            sys.exit(f"Error: design LLM not reachable at {VOICE_DESIGN_LLM_BASE_URL} "
                     f"(model: {model_name}; resolves via VOICE_DESIGN_LLM_BASE_URL, else "
                     f"CHARACTER_IDENTIFICATION_LLM_BASE_URL, else http://localhost:1234/v1 in .env) "
                     f"- is the LLM server up on THAT port? Original error: {message}")

        book_fingerprint = _character_map_fingerprint(character_map, model_name)
        dialogue_samples = collect_dialogue_samples_per_character(read_jsonl(SPEAKER_BOOK_PATH), set(char_names))

        generated: dict = {}
        existing_voices: list = []
        for name in sorted(char_names):
            char_info = character_map[name]
            print(f"  [stage A] generating '{name}' under template v{VOICE_DESIGN_PROMPT_VERSION} "
                  f"(design LLM: {model_name})...")
            instruction = await generate_voice_design_for_character(
                char_name=name,
                char_info=char_info,
                dialogue_samples=dialogue_samples.get(name, []),
                existing_voices=existing_voices,
                async_openai_client=client,
                model_name=model_name,
                book_fingerprint=book_fingerprint,
            )
            if not instruction:
                sys.exit(f"Error: no instruction generated for '{name}' - run is void, nothing written")
            generated[name] = instruction
            existing_voices.append((name, char_info.get("gender", ""), instruction))
            print(f"    -> {instruction}")
    finally:
        await client.close()

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(generated, f, indent=2, ensure_ascii=False)
    return generated


async def run_multi(args, base_url: str) -> None:
    """Multi-character template gate: per character, render the live-map
    instruction ('current') and a freshly generated one ('new') interleaved,
    strictly sequential. Output: reference_clips/ab_test_multi/<run-UTC>/."""
    char_names = sorted(args.multi_list)
    scores = load_map_scores()
    missing_current = [n for n in char_names if not scores.get(n, {}).get("voice_design_instruction")]
    if missing_current:
        sys.exit(f"Error: no live voice_design_instruction for: {missing_current}")

    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
    run_root = os.path.join(REPO_ROOT, "reference_clips", "ab_test_multi", run_stamp)
    os.makedirs(run_root, exist_ok=True)

    if args.new_from:
        with open(args.new_from, encoding="utf-8") as f:
            new_instructions = json.load(f)
        missing_new = [n for n in char_names if n not in new_instructions]
        if missing_new:
            sys.exit(f"Error: --new-from file has no entry for: {missing_new}")
        new_source = args.new_from
        print(f"Using pre-generated 'new' instructions from {new_source}")
    else:
        new_path = os.path.join(run_root, "new_instructions.json")
        print(f"Stage A: generating 'new' instructions under template v{VOICE_DESIGN_PROMPT_VERSION} ...")
        new_instructions = await generate_new_instructions(char_names, new_path)
        new_source = "generated in this run (new_instructions.json)"
        print(f"Stage A done: {new_path}")

    url = f"{base_url}/audio/speech"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {QWEN3_TTS_VOICE_DESIGN_API_KEY}",
    }
    timeout = httpx.Timeout(TTS_TIMEOUT)

    started = datetime.now(timezone.utc)
    per_char = {}
    async with httpx.AsyncClient(timeout=timeout) as client:
        for char in char_names:
            char_dir = os.path.join(run_root, _slug(char))
            os.makedirs(char_dir, exist_ok=True)
            current_instruction = scores[char]["voice_design_instruction"]
            new_instruction = new_instructions[char]
            print(f"\n=== {char} ===")
            print(f"  current ({len(current_instruction)} chars): {current_instruction}")
            print(f"  new     ({len(new_instruction)} chars):     {new_instruction}")

            # Interleave arms per clip: any time-correlated server state change
            # (e.g. contamination persisting across requests) then hits both
            # arms equally instead of all landing on whichever arm ran later.
            plan = []
            for i in range(args.renders):
                plan.append({"label": "current", "instruction": current_instruction, "seed": 101 + i})
                plan.append({"label": "new", "instruction": new_instruction, "seed": 301 + i})

            records = []
            for idx, entry in enumerate(plan, 1):
                print(f"  [{idx}/{len(plan)}] {entry['label']} (seed {entry['seed']})")
                records.append(await render_slot(client, url, headers, entry, char_dir))
            per_char[char] = records

            ok = [r for r in records if r["file"]]
            print(f"\nLISTENING GUIDE ({char_dir}/)")
            for r in ok:
                f0 = f"F0~{r['f0_median_hz']}Hz" if r["f0_median_hz"] else "F0 n/a"
                print(f"  {os.path.basename(r['file'])}   [{r['label']} seed={r['seed']} {f0}]")
            failed = [r for r in records if not r["file"]]
            if failed:
                print(f"  FAILED ({len(failed)}): " + ", ".join(f"{r['label']}({r['error'][:80]})" for r in failed))

    manifest = {
        "run": {
            "started": started.isoformat(timespec="seconds"),
            "ended": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "endpoint": base_url,
            "model": QWEN3_TTS_VOICE_DESIGN_MODEL_NAME,
            "language": QWEN3_TTS_LANGUAGE,
            "ref_text": REFERENCE_CLIP_TEXT,
            "concurrency": 1,
            "characters": char_names,
            "renders_per_arm": args.renders,
            "arms": {
                "current": "live character_gender_map.json instruction (pre-v4 template)",
                "new": f"generated under VOICE_DESIGN_PROMPT_VERSION={VOICE_DESIGN_PROMPT_VERSION}; source: {new_source}",
            },
            "design_llm_model": VOICE_DESIGN_LLM_MODEL_NAME,
            "note": ("strictly sequential, arms interleaved per clip; batch-decode leak deliberately excluded. "
                     "By-ear is ground truth; F0 is advisory. Pass = no gender flip and no new drift on any character."),
        },
        "characters": {
            char: {
                "instructions": {
                    "current": scores[char]["voice_design_instruction"],
                    "new": new_instructions[char],
                },
                "clips": records,
            }
            for char, records in per_char.items()
        },
    }
    manifest_path = os.path.join(run_root, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    n_ok = sum(1 for recs in per_char.values() for r in recs if r["file"])
    n_total = sum(len(recs) for recs in per_char.values())
    print(f"\n{'=' * 72}\nDone: {n_ok}/{n_total} clips in {run_root}\n{'=' * 72}")
    print(f"Manifest: {manifest_path}")
    print("Judge by ear per character: does 'new' hold the right gender with no new drift,")
    print("and are the boys fully male (no girlish tint)? Any flip or new drift blocks the template change.")


def build_render_plan(control_instruction: str, args) -> list[dict]:
    plan = []
    if not args.only or "current" in args.only:
        for i in range(args.control_renders):
            plan.append({
                "label": "current",
                "hypothesis": "production instruction - flip-rate measurement",
                "instruction": control_instruction,
                "seed": 101 + i,
            })
    for i, (label, instruction) in enumerate(VARIANTS):
        if args.only and label not in args.only:
            continue
        for r in range(args.variant_renders):
            plan.append({
                "label": label,
                "hypothesis": f"variant {label} (see VARIANTS docstring for what it isolates)",
                "instruction": instruction,
                "seed": 201 + i * 100 + r,
            })
    return plan


async def render_once(client: httpx.AsyncClient, url: str, headers: dict, instruction: str, seed: int) -> tuple[bytes | None, str]:
    """One VoiceDesign render. Returns (wav_bytes or None, error string or '')."""
    payload = {
        "model": QWEN3_TTS_VOICE_DESIGN_MODEL_NAME,
        "input": REFERENCE_CLIP_TEXT,
        "response_format": "wav",
        "instructions": instruction,
        "task_type": "VoiceDesign",
        "language": QWEN3_TTS_LANGUAGE,
        "max_new_tokens": QWEN3_TTS_MAX_NEW_TOKENS,
        "seed": seed,
    }
    try:
        resp = await client.post(url, json=payload, headers=headers)
        if resp.status_code != 200:
            return None, f"HTTP {resp.status_code}: {resp.text[:300]}"
        if resp.content.startswith(b'{"error"'):
            return None, f"API error: {resp.content[:300]!r}"
        return bytes(resp.content), ""
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


async def render_slot(client, url, headers, entry: dict, out_dir: str, max_attempts: int = 3) -> dict:
    """Render one plan entry; on transport/quality failure, re-roll with the next seed."""
    record = {
        "label": entry["label"],
        "instruction": entry["instruction"],
        "seed": entry["seed"],
        "attempts": 0,
        "file": None,
        "sha256": None,
        "duration_s": None,
        "f0_median_hz": None,
        "quality_ok": None,
        "quality_issues": None,
        "error": None,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    seed = entry["seed"]
    for attempt in range(max_attempts):
        record["attempts"] = attempt + 1
        record["seed"] = seed
        audio, err = await render_once(client, url, headers, entry["instruction"], seed)
        if audio is None:
            record["error"] = err
            print(f"  [{entry['label']} s{seed}] attempt {attempt + 1} failed: {err[:160]}")
            await asyncio.sleep(2.0 * (attempt + 1))
            seed += 1000  # re-roll with a distinct seed
            continue
        ok, details = validate_wav_audio(audio, REFERENCE_CLIP_TEXT)
        if not ok:
            record["error"] = f"quality check failed: {json.dumps(details, default=str)[:300]}"
            print(f"  [{entry['label']} s{seed}] attempt {attempt + 1} quality-failed: {record['error'][:160]}")
            await asyncio.sleep(1.0 * (attempt + 1))
            seed += 1000
            continue
        fname = f"{entry['label']}_s{seed}.wav"
        with open(os.path.join(out_dir, fname), "wb") as f:
            f.write(audio)
        record.update({
            "file": os.path.join(out_dir, fname),
            "sha256": hashlib.sha256(audio).hexdigest(),
            "duration_s": round(wav_duration_seconds(audio), 2),
            "f0_median_hz": round(f0_median_hz(audio), 1) if f0_median_hz(audio) else None,
            "quality_ok": True,
            "quality_issues": None,
            "error": None,
        })
        print(f"  [{entry['label']} s{seed}] OK  {record['duration_s']}s  F0~{record['f0_median_hz']} Hz  -> {fname}")
        return record
    return record


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--char", default=DEFAULT_CHAR, help="character in character_gender_map.json (default: dean thomas)")
    parser.add_argument("--control-renders", type=int, default=10, help="renders of the current production instruction (default 10)")
    parser.add_argument("--variant-renders", type=int, default=1, help="renders per variant (default 1)")
    parser.add_argument("--only", default=None, help="comma-separated subset to render, e.g. 'current,v3_stripped'")
    parser.add_argument("--multi", default=None,
                        help="multi-character template gate: comma-separated character names, or 'default' for the built-in set")
    parser.add_argument("--renders", type=int, default=10, help="multi mode: renders per arm per character (default 10)")
    parser.add_argument("--new-from", default=None,
                        help="multi mode: skip stage A and load 'new' instructions from this JSON file ({name: instruction})")
    parser.add_argument("--generate-only", action="store_true",
                        help="multi mode: stage A ONLY - generate the 'new' instructions with the design LLM and exit. "
                             "No TTS server needed (the design LLM and the dual-GPU TTS stack cannot share VRAM). "
                             "Then run phase 2 with the printed --new-from command.")
    args = parser.parse_args()
    args.only = set(args.only.split(",")) if args.only else None

    if args.multi:
        if args.only:
            sys.exit("Error: --only belongs to the single-character variant mode; it cannot be combined with --multi")
        if args.multi.strip().lower() == "default":
            args.multi_list = list(DEFAULT_EVAL_CHARACTERS)
        else:
            args.multi_list = [c.strip().lower() for c in args.multi.split(",") if c.strip()]
        if not args.multi_list:
            sys.exit("Error: --multi got an empty character list")
        scores = load_map_scores()
        missing = [n for n in args.multi_list if n not in scores]
        if missing:
            sys.exit(f"Error: not found in {CHARACTER_MAP_PATH}: {missing}")
        missing_current = [n for n in args.multi_list if not scores[n].get("voice_design_instruction")]
        if missing_current:
            sys.exit(f"Error: no live voice_design_instruction for: {missing_current}")
        if args.generate_only:
            if args.new_from:
                sys.exit("Error: --generate-only and --new-from are mutually exclusive")
            run_stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
            run_root = os.path.join(REPO_ROOT, "reference_clips", "ab_test_multi", run_stamp)
            os.makedirs(run_root, exist_ok=True)
            new_path = os.path.join(run_root, "new_instructions.json")
            print("Phase 1 (--generate-only): design LLM required, TTS server NOT required "
                  "(unloaded is fine - the two cannot share VRAM).\n")
            new_instructions = await generate_new_instructions(args.multi_list, new_path)
            for name in sorted(new_instructions):
                print(f"\n  {name}:\n    {new_instructions[name]}")
            print(f"\nInstructions written to: {new_path}")
            print("Phase 2 - stop the design LLM, boot the TTS server, then run:")
            print(f"  .venv/bin/python scripts/qa/voice_design_ab_test.py --multi default --new-from {new_path}")
            return
        base_url = QWEN3_TTS_VOICE_DESIGN_BASE_URL.rstrip("/")
        timeout = httpx.Timeout(TTS_TIMEOUT)
        async with httpx.AsyncClient(timeout=timeout) as client:
            try:
                health = await client.get(f"{base_url}/models")
            except Exception as e:
                sys.exit(f"TTS server not reachable at {base_url}: {e}\nStart it first: ./scripts/serve_qwen3_tts.sh voicedesign")
            if health.status_code != 200:
                sys.exit(f"TTS server health check failed: HTTP {health.status_code}")
        print(f"VoiceDesign server up at {base_url} (model: {QWEN3_TTS_VOICE_DESIGN_MODEL_NAME})")
        print(f"Ref text: \"{REFERENCE_CLIP_TEXT}\"\n")
        await run_multi(args, base_url)
        return

    control_instruction = load_control_instruction(args.char)
    print(f"Control instruction ({len(control_instruction)} chars):\n  {control_instruction}\n")

    base_url = QWEN3_TTS_VOICE_DESIGN_BASE_URL.rstrip("/")
    url = f"{base_url}/audio/speech"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {QWEN3_TTS_VOICE_DESIGN_API_KEY}",
    }
    timeout = httpx.Timeout(TTS_TIMEOUT)

    async with httpx.AsyncClient(timeout=timeout) as client:
        try:
            health = await client.get(f"{base_url}/models")
        except Exception as e:
            sys.exit(f"TTS server not reachable at {base_url}: {e}\nStart it first: ./scripts/serve_qwen3_tts.sh voicedesign")
        if health.status_code != 200:
            sys.exit(f"TTS server health check failed: HTTP {health.status_code}")
        print(f"VoiceDesign server up at {base_url} (model: {QWEN3_TTS_VOICE_DESIGN_MODEL_NAME})")
        print(f"Ref text: \"{REFERENCE_CLIP_TEXT}\"\n")

        # One subdirectory per run — probe artifacts must never be overwritten
        # (a verification re-run after an instruction fix must not erase the
        # run that established the flip rate in the first place).
        run_tag = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
        out_dir = os.path.join(REPO_ROOT, "reference_clips", f"ab_test_{_slug(args.char)}", run_tag)
        os.makedirs(out_dir, exist_ok=True)

        plan = build_render_plan(control_instruction, args)
        started = datetime.now(timezone.utc)
        print(f"Rendering {len(plan)} clips STRICTLY SEQUENTIALLY (one request in flight at a time)...")

        records = []
        for idx, entry in enumerate(plan, 1):
            print(f"[{idx}/{len(plan)}] {entry['label']} (seed {entry['seed']})")
            records.append(await render_slot(client, url, headers, entry, out_dir))

        # Seed-honour probe: re-render the first control seed, compare bytes.
        seed_probe = None
        control_recs = [r for r in records if r["label"] == "current" and r["file"]]
        if control_recs:
            first = control_recs[0]
            print(f"\nSeed probe: re-rendering '{first['label']}' with seed {first['seed']} to test reproducibility...")
            audio, err = await render_once(client, url, headers, first["instruction"], first["seed"])
            if audio is not None:
                replay_sha = hashlib.sha256(audio).hexdigest()
                seed_probe = {
                    "seed": first["seed"],
                    "original_sha256": first["sha256"],
                    "replay_sha256": replay_sha,
                    "seed_honored": replay_sha == first["sha256"],
                }
                print(f"  seed_honored={seed_probe['seed_honored']} "
                      f"({'byte-identical' if seed_probe['seed_honored'] else 'differs - server ignored seed, re-runs are independent draws'})")
            else:
                seed_probe = {"seed": first["seed"], "error": err}
                print(f"  probe render failed: {err[:160]}")

    manifest = {
        "run": {
            "started": started.isoformat(timespec="seconds"),
            "ended": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "endpoint": base_url,
            "model": QWEN3_TTS_VOICE_DESIGN_MODEL_NAME,
            "language": QWEN3_TTS_LANGUAGE,
            "ref_text": REFERENCE_CLIP_TEXT,
            "character": args.char,
            "concurrency": 1,
            "note": "sequential renders only - batch contamination deliberately excluded from this experiment",
        },
        "seed_probe": seed_probe,
        "clips": records,
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # Listening guide
    print(f"\n{'=' * 72}\nLISTENING GUIDE  ({out_dir}/)\n{'=' * 72}")
    ok = [r for r in records if r["file"]]
    for r in ok:
        f0 = f"F0~{r['f0_median_hz']}Hz" if r["f0_median_hz"] else "F0 n/a"
        print(f"  {r['file']}   [{r['label']} seed={r['seed']} {f0}]")
    failed = [r for r in records if not r["file"]]
    if failed:
        print(f"\n  FAILED ({len(failed)}): " + ", ".join(f"{r['label']}({r['error'][:80]})" for r in failed))
    print(f"\nManifest: {manifest_path}")
    print("Interpretation:")
    print("  - current 10/10 male (sequential)  -> the production girl-clip was not the")
    print("    instruction: this arm is sequential, and the shipped clip stage renders at c=1")
    print("    by code lock (2026-10-04), so a batch-path render is not what the app does.")
    print("  - current mixed male/female        -> the VoiceDesign model is unstable on")
    print("    male-child voices with this instruction; see which variants hold male.")
    print("  - even v1_minimal/v2_short_boy female -> not the prompt text; the model fails")
    print("    male children in general. Use the official Qwen3-TTS VoiceDesign docs then.")


if __name__ == "__main__":
    asyncio.run(main())
