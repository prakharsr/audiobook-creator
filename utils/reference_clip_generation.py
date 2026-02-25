"""
Audiobook Creator - Reference Clip Generation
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

import os
import asyncio
import traceback
import unicodedata
import re
import hashlib
import json
import wave
from typing import Dict
import httpx
from utils.file_utils import read_json, write_json_to_file
from dotenv import load_dotenv

load_dotenv()

from utils.llm_settings import (
    QWEN3_TTS_VOICE_DESIGN_BASE_URL,
    QWEN3_TTS_VOICE_DESIGN_API_KEY,
    QWEN3_TTS_VOICE_DESIGN_MODEL_NAME,
    QWEN3_TTS_LANGUAGE,
    QWEN3_TTS_MAX_NEW_TOKENS,
    MAX_INSTRUCTION_CHARS,
    REF_CLIP_CONCURRENCY,
    MAX_REF_CLIP_DURATION_S,
    REF_CLIP_SILENCE_S,
    REF_CLIP_SPEECH_BUDGET_S,
    TTS_TIMEOUT,
    REFERENCE_CLIP_TEXT,
    REFERENCE_CLIP_TEXT_FALLBACK_1,
    REFERENCE_CLIP_TEXT_FALLBACK_2,
)

REFERENCE_CLIPS_DIR = "reference_clips"
REFERENCE_CLIPS_MAPPING = os.path.join(REFERENCE_CLIPS_DIR, "mapping.json")

# Tried in order, longest first; each shorter tier is the backup for the one above it.
REFERENCE_CLIP_CANDIDATE_TEXTS = [
    REFERENCE_CLIP_TEXT,
    REFERENCE_CLIP_TEXT_FALLBACK_1,
    REFERENCE_CLIP_TEXT_FALLBACK_2,
]


def _slugify_char_name(name: str) -> str:
    """Return an ASCII-safe, collision-free filename slug for a character name.
    Normalises Unicode (NFKD) and drops combining marks for a readable stem, then
    appends a short hash of the ORIGINAL name. The hash guarantees that distinct
    names which share an ASCII form (e.g. "leto" vs "letô", which both reduce to
    "leto") never collapse onto the same .wav file and overwrite each other."""
    normalized = unicodedata.normalize("NFKD", name)
    ascii_safe = normalized.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", ascii_safe).strip("_") or "character"
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{digest}"


def append_silence_to_wav(wav_path: str, silence_duration_s: float = 1.0):
    """Append trailing silence to a WAV file to prevent bleed-over artifacts."""
    with wave.open(wav_path, "rb") as wf:
        params = wf.getparams()
        original_frames = wf.readframes(params.nframes)

    silence_nframes = int(params.framerate * silence_duration_s)
    silence_bytes = b"\x00" * (silence_nframes * params.nchannels * params.sampwidth)

    with wave.open(wav_path, "wb") as wf:
        wf.setparams(params._replace(nframes=params.nframes + silence_nframes))
        wf.writeframes(original_frames + silence_bytes)


async def generate_single_reference_clip(
    httpx_client: httpx.AsyncClient,
    character_name: str,
    voice_design_instruction: str,
    semaphore: asyncio.Semaphore,
) -> Dict:
    """
    Generate a single reference clip for a character using the VoiceDesign API.

    Every clip speaks a fixed throwaway sentence — the cloned voice's timbre comes from
    voice_design_instruction, not from the words spoken. The spoken content is capped at
    REF_CLIP_SPEECH_BUDGET_S (held under the MAX_REF_CLIP_DURATION_S ceiling) because longer
    reference clips both garble the Base model's cloned output and bleed more of their trailing
    words into it. A three-tier text ladder (longest first) is tried in order: if a slow-paced
    voice renders a tier over the speech budget, generation falls through to the next shorter
    tier, so the clip always stays under the cap while the character keeps its cloned voice.

    Returns a dict with clip_path and ref_text on success, or None on failure.
    """
    from utils.audio_quality_analysis import validate_wav_audio, wav_duration_seconds

    if len(voice_design_instruction) > MAX_INSTRUCTION_CHARS:
        print(f"  Skipping '{character_name}': voice_design_instruction is "
              f"{len(voice_design_instruction)} chars, over the "
              f"{MAX_INSTRUCTION_CHARS}-char TTS limit. Re-run voice design generation "
              f"(or raise QWEN3_TTS_MAX_INSTRUCTION_CHARS and the server's "
              f"--tts-max-instructions-length together).")
        return None

    safe_name = _slugify_char_name(character_name)
    print(f"  Generating reference clip for '{character_name}' (safe name: '{safe_name}')...")
    clip_filename = f"{safe_name}.wav"
    clip_path = os.path.join(REFERENCE_CLIPS_DIR, clip_filename)

    url = f"{QWEN3_TTS_VOICE_DESIGN_BASE_URL}/audio/speech"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {QWEN3_TTS_VOICE_DESIGN_API_KEY}",
    }

    max_retries = 2
    async with semaphore:
        for ref_text in REFERENCE_CLIP_CANDIDATE_TEXTS:
            payload = {
                "model": QWEN3_TTS_VOICE_DESIGN_MODEL_NAME,
                "input": ref_text,
                "response_format": "wav",
                "instructions": voice_design_instruction,
                "task_type": "VoiceDesign",
                "language": QWEN3_TTS_LANGUAGE,
                "max_new_tokens": QWEN3_TTS_MAX_NEW_TOKENS,
            }
            for attempt in range(max_retries + 1):
                try:
                    resp = await httpx_client.post(url, json=payload, headers=headers)
                    if resp.status_code != 200:
                        raise Exception(f"HTTP {resp.status_code}: {resp.text[:500]}")

                    try:
                        txt = resp.content.decode("utf-8")
                        if txt.startswith('{"error"'):
                            raise Exception(f"API error: {txt[:500]}")
                    except UnicodeDecodeError:
                        pass

                    audio_bytes = bytes(resp.content)

                    # Validate quality before writing — a bad reference clip corrupts
                    # voice cloning for the entire audiobook.
                    is_ok, quality_issues = validate_wav_audio(audio_bytes, ref_text)
                    if not is_ok:
                        print(f"  Quality check failed for '{character_name}' clip: {quality_issues}")
                        raise Exception(f"Reference clip quality check failed: {quality_issues}")

                    # Hard duration cap on the spoken content. A slow-paced voice can stretch
                    # the text past the speech budget; in that case stop retrying this text and
                    # fall through to the shorter backup text rather than write an over-length clip.
                    speech_duration = wav_duration_seconds(audio_bytes)
                    if speech_duration > REF_CLIP_SPEECH_BUDGET_S:
                        print(f"  Clip for '{character_name}' ran {speech_duration:.1f}s "
                              f"(> {REF_CLIP_SPEECH_BUDGET_S:.1f}s budget); "
                              f"retrying with a shorter reference text.")
                        break

                    with open(clip_path, "wb") as f:
                        f.write(audio_bytes)

                    append_silence_to_wav(clip_path, silence_duration_s=REF_CLIP_SILENCE_S)

                    final_duration = speech_duration + REF_CLIP_SILENCE_S
                    print(f"  Generated clip for '{character_name}': {clip_path} ({final_duration:.1f}s)")

                    return {
                        "clip_path": clip_path,
                        "ref_text": ref_text,
                    }

                except Exception as e:
                    if attempt < max_retries:
                        print(f"  Retry {attempt + 1} for '{character_name}': {e}")
                        await asyncio.sleep(1.0 * (attempt + 1))
                    else:
                        traceback.print_exc()
                        print(f"  Failed to generate reference clip for '{character_name}' "
                              f"with this text after {max_retries + 1} attempts: {e}")
                        # Fall through to the shorter candidate text in case it was text-specific.
                        break

    print(f"  Failed to generate a valid reference clip for '{character_name}' "
          f"with all candidate texts.")
    return None


async def generate_reference_clips(
    character_map_path: str = "character_gender_map.json",
    jsonl_path: str = "speaker_attributed_book.jsonl",
):
    """
    Generate reference audio clips for all characters that have voice_design_instruction.
    Narrator is excluded (narrator clips are static).
    
    Yields progress strings for UI updates.
    """
    if not os.path.exists(character_map_path):
        yield f"Error: {character_map_path} not found. Run character identification first."
        return

    full_json = read_json(character_map_path)

    print("full_json", json.dumps(full_json, indent=4), "\n\n")

    print(f"\n{'='*80}")
    print(f"REFERENCE CLIP GENERATION - DEBUG")
    print(f"{'='*80}")
    print(f"  Loaded {character_map_path} - top-level keys: {list(full_json.keys())}")

    # character_gender_map.json has structure: {"legend": {...}, "scores": {char_name: {...}, ...}}
    character_map = full_json.get("scores", full_json)
    print(f"  Characters in scores: {list(character_map.keys())}")

    # Filter to characters with voice_design_instruction, excluding narrator and unknown
    characters_to_process = {}
    skipped_chars = {}
    for name, info in character_map.items():
        if name.lower() in ("narrator", "unknown"):
            skipped_chars[name] = "excluded (narrator/unknown)"
            continue
        if not isinstance(info, dict):
            skipped_chars[name] = f"excluded (not a dict: {type(info).__name__})"
            continue
        instruction = info.get("voice_design_instruction")
        if instruction:
            characters_to_process[name] = info
        else:
            skipped_chars[name] = "no voice_design_instruction"

    print(f"\n  Characters to process ({len(characters_to_process)}):")
    for name, info in characters_to_process.items():
        instruction = info.get("voice_design_instruction", "")
        print(f"    {name}: {instruction[:100]}{'...' if len(instruction) > 100 else ''}")
    if skipped_chars:
        print(f"  Skipped ({len(skipped_chars)}):")
        for name, reason in skipped_chars.items():
            print(f"    {name}: {reason}")
    print()

    if not characters_to_process:
        yield "No characters with voice_design_instruction found. Run voice design generation first."
        return

    os.makedirs(REFERENCE_CLIPS_DIR, exist_ok=True)

    yield f"Generating reference clips for {len(characters_to_process)} characters..."

    # Load existing mapping to support incremental generation
    existing_mapping = {}
    if os.path.exists(REFERENCE_CLIPS_MAPPING):
        try:
            existing_mapping = read_json(REFERENCE_CLIPS_MAPPING)
        except Exception:
            existing_mapping = {}

    # Prepare character data. Every clip speaks the same fixed throwaway text — the voice
    # comes from the per-character instruction, not the words — so no per-character dialogue
    # selection is needed.
    char_requests = []
    for char_name, char_info in characters_to_process.items():
        instruction = char_info["voice_design_instruction"]
        print(f"  Queuing '{char_name}':")
        print(f"    Voice instruction: {instruction[:100]}{'...' if len(instruction) > 100 else ''}")
        char_requests.append({
            "name": char_name,
            "instruction": instruction,
        })

    if not char_requests:
        yield "All reference clips already exist. Nothing to generate."
        write_json_to_file(existing_mapping, REFERENCE_CLIPS_MAPPING)
        return

    mapping = dict(existing_mapping)
    success_count = 0
    fail_count = 0

    semaphore = asyncio.Semaphore(REF_CLIP_CONCURRENCY)

    yield f"Sending {len(char_requests)} requests to VoiceDesign API..."

    async with httpx.AsyncClient(timeout=TTS_TIMEOUT) as httpx_client:
        tasks = []
        task_names = []
        for req in char_requests:
            tasks.append(
                generate_single_reference_clip(
                    httpx_client, req["name"], req["instruction"], semaphore,
                )
            )
            task_names.append(req["name"])

        results = await asyncio.gather(*tasks, return_exceptions=True)

    for char_name, result in zip(task_names, results):
        if isinstance(result, Exception):
            traceback.print_exc()
            print(f"  Exception for '{char_name}': {result}")
            fail_count += 1
        elif result is None:
            fail_count += 1
        else:
            mapping[char_name] = result
            success_count += 1
            yield f"  Generated reference clip for '{char_name}'"

    write_json_to_file(mapping, REFERENCE_CLIPS_MAPPING)

    print(f"\n  Final reference clip mapping ({len(mapping)} entries):")
    for char_name, entry in mapping.items():
        clip_path = entry.get("clip_path", "N/A")
        ref_text = entry.get("ref_text", "")
        exists = os.path.exists(clip_path) if clip_path != "N/A" else False
        size_str = f"{os.path.getsize(clip_path)/1024:.1f} KB" if exists else "MISSING"
        print(f"    {char_name}: {clip_path} ({size_str})")
        print(f"      ref_text: \"{ref_text[:80]}{'...' if len(ref_text) > 80 else ''}\"")
    print()

    yield f"Reference clip generation complete. Success: {success_count}, Failed: {fail_count}. Mapping saved to {REFERENCE_CLIPS_MAPPING}."
