"""
Audiobook Creator - Voice Design Generation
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

import asyncio
import os
import json
import time
import traceback
import hashlib
from typing import List, Dict, Optional, Literal
from pydantic import BaseModel, Field, model_validator
from pydantic_ai import Agent, NativeOutput
from pydantic_ai.providers.openai import OpenAIProvider
from openai import AsyncOpenAI
from utils.file_utils import read_json, read_jsonl, write_json_to_file
from utils.llm_utils import is_schema_reasoning_enabled, build_model_settings, LlamaCppCompatibleChatModel
from utils.prompts import render_voice_design_system, render_voice_design_user
import tiktoken
from dotenv import load_dotenv

load_dotenv()

# Hard ceiling on the voice design instruction length. The Qwen3-TTS VoiceDesign server
# rejects `instructions` longer than this (vLLM-omni default 500; we serve with a raised
# --tts-max-instructions-length via scripts/serve_qwen3_tts.py). This single env var is the
# source of truth shared by the serve script, this prompt + schema guard, and the
# client-side guard in reference_clip_generation.py, so all three stay in agreement.
from utils.llm_settings import MAX_INSTRUCTION_CHARS, VOICE_DESIGN_LLM_MAX_PARALLEL_REQUESTS_BATCH_SIZE

MAX_DIALOGUE_SAMPLES_PER_CHARACTER = 5

_tokenizer = None

def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = tiktoken.get_encoding("cl100k_base")
    return _tokenizer


def count_tokens(text: str) -> int:
    return len(get_tokenizer().encode(text))


_INCLUDE_REASONING_FIELDS = is_schema_reasoning_enabled()

# --- Pydantic schemas for structured output ---

class _VoiceDesignWithReasoning(BaseModel):
    reasoning: str = Field(description="Brief analysis of how the character's personality and traits map to specific voice qualities, and why these choices create a distinct vocal identity")

class SingleVoiceDesignOutput(_VoiceDesignWithReasoning if _INCLUDE_REASONING_FIELDS else BaseModel):
    gender: Literal["male", "female"] = Field(
        description="The character's gender, copied exactly from the input Gender field. This is the single most important voice attribute and must not be changed."
    )
    best_age: int = Field(ge=3, le=90, description="The single most plausible specific age in years. Use exactly the number the input's age description states when it states one; when it is vague, the single most plausible age inside the input's Age category. Elderly characters sit at 80-90.")
    voice_design_instruction: str = Field(
        max_length=MAX_INSTRUCTION_CHARS,
        description="Voice design instruction. MUST begin with 'A male voice' or 'A female voice' matching the gender field, state the character's age directly (e.g. 'around 8 years old'), then combine pitch, pace, emotion, characteristics, and personality. Frame pitch relative to the character's own gender (e.g. 'high for a young boy', 'low for a woman'), never in absolute terms."
    )

    @model_validator(mode="after")
    def _instruction_must_open_with_gender(self):
        expected = f"a {self.gender} voice"
        head = self.voice_design_instruction.lstrip()[: len(expected)].lower()
        if head != expected:
            raise ValueError(
                f"voice_design_instruction must begin with 'A {self.gender} voice' (matching the gender field). "
                f"Got: {self.voice_design_instruction[:50]!r}"
            )
        return self


SYSTEM_PROMPT = render_voice_design_system(MAX_INSTRUCTION_CHARS)

def collect_dialogue_samples_per_character(
    jsonl_data: List[Dict],
    character_names: set,
    max_samples: int = MAX_DIALOGUE_SAMPLES_PER_CHARACTER,
) -> Dict[str, List[str]]:
    """
    Collect representative dialogue lines for each character from the JSONL data.
    Prefers lines of moderate length (10-40 words) for better voice reference quality.
    """
    samples: Dict[str, List[str]] = {name: [] for name in character_names}
    # First pass: collect moderate-length lines
    for entry in jsonl_data:
        speaker = entry.get("speaker", "").strip().lower()
        line = entry.get("line", "").strip()
        if speaker not in character_names or not line:
            continue
        word_count = len(line.split())
        if 10 <= word_count <= 40 and len(samples[speaker]) < max_samples:
            samples[speaker].append(line)

    # Second pass: fill remaining slots with any dialogue
    for entry in jsonl_data:
        speaker = entry.get("speaker", "").strip().lower()
        line = entry.get("line", "").strip()
        if speaker not in character_names or not line:
            continue
        if len(samples[speaker]) < max_samples and line not in samples[speaker]:
            samples[speaker].append(line)

    return samples


def build_character_input_block(
    char_info: Dict,
    dialogue_samples: List[str],
) -> str:
    """Build a formatted text block for a single character to include in the LLM prompt."""
    lines = ["<character>"]
    lines.append(f"  Name: {char_info.get('name', 'unknown')}")
    lines.append(f"  Gender: {char_info.get('gender', 'unknown')}")
    lines.append(f"  Age category: {char_info.get('age', 'adult')}")
    lines.append(f"  Age description: {char_info.get('age_description', 'adult')}")
    lines.append(f"  Description: {char_info.get('description', 'No description')}")
    traits = char_info.get("personality_traits", ["neutral"])
    lines.append(f"  Personality traits: {', '.join(traits)}")
    lines.append(f"  Speaking style: {char_info.get('speaking_style', 'neutral')}")
    if dialogue_samples:
        lines.append("  Sample dialogue:")
        for i, sample in enumerate(dialogue_samples, 1):
            lines.append(f"    {i}. \"{sample}\"")
    else:
        lines.append("  Sample dialogue: (none available)")
    lines.append("</character>")
    return "\n".join(lines)



def _character_map_fingerprint(character_map: Dict[str, Dict], model_name: str) -> str:
    """
    Book-level fingerprint for the voice design stage: sha256 over this stage's
    book-specific inputs (the character data in the map it runs on, plus the model),
    with the stage's own output field (voice_design_instruction) excluded so that
    re-running this stage on the same map does not change the fingerprint. This
    stage never sees the book text, so the map is the strongest stable identifier
    of the book it has (N1: deterministic age draw).
    """
    scores = {
        name: {k: v for k, v in info.items() if k != "voice_design_instruction"}
        for name, info in character_map.items()
    }
    blob = json.dumps({"scores": scores, "model": model_name}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _ensure_gender_lead(instruction: str, model_gender: str, input_gender: str) -> str:
    """
    Guarantee the voice design instruction opens with the correct gender anchor
    ("A male voice" / "A female voice"). The TTS model weighs the lone gender token
    against the mass of acoustic descriptors, so a missing or flipped leading gender
    phrase is a reliable cause of gender-flipped synthesis. The character metadata is
    ground truth, so the anchor is enforced deterministically here as a safety net on
    top of the schema validator.
    """
    truth = (input_gender or "").strip().lower()
    if truth not in ("male", "female"):
        # No known binary gender in the metadata; fall back to what the model emitted.
        truth = (model_gender or "").strip().lower()
    if truth not in ("male", "female"):
        return instruction

    if (model_gender or "").strip().lower() not in ("", truth):
        print(f"  WARNING: model emitted gender '{model_gender}' but character metadata says '{truth}'. "
              f"Trusting metadata and forcing the gender anchor.")

    expected = f"A {truth} voice"
    stripped = instruction.lstrip()
    if stripped[: len(expected)].lower() == expected.lower():
        return stripped  # Already correctly anchored.

    other = "A female voice" if truth == "male" else "A male voice"
    if stripped[: len(other)].lower() == other.lower():
        print(f"  WARNING: instruction opened with '{other}' for a {truth} character; correcting the anchor.")
        return expected + stripped[len(other):]

    print(f"  WARNING: instruction did not open with a gender anchor; prepending '{expected}'. "
          f"Head was: {stripped[:40]!r}")
    return f"{expected}, {stripped}"


def _build_existing_voices_context(
    existing_voices: List[tuple],
) -> str:
    """Build an XML block listing already-generated voice designs for differentiation."""
    if not existing_voices:
        return ""
    lines = [
        "<already_generated_voices>",
        "The following voice designs have already been generated for other characters in this book.",
        "Your new design MUST use different physical vocal properties (Resonance Placement, Breathiness, Vocal Texture) from any same-gender voice below.",
    ]
    for name, gender, instruction in existing_voices:
        lines.append(f'<voice name="{name}" gender="{gender}">{instruction}</voice>')
    lines.append("</already_generated_voices>")
    return "\n".join(lines)


async def generate_voice_design_for_character(
    char_name: str,
    char_info: Dict,
    dialogue_samples: List[str],
    existing_voices: List[tuple],
    async_openai_client: AsyncOpenAI,
    model_name: str,
    book_fingerprint: str = "",
) -> Optional[str]:
    """
    Generate a voice design instruction for a single character using pydantic-ai.
    existing_voices is a list of (name, gender, instruction) tuples for already-designed characters,
    used to ensure vocal differentiation.
    book_fingerprint is retained for call-site compatibility (the A/B harness passes it);
    the age is now the LLM's best_age written into the instruction directly (v6).
    Returns the voice_design_instruction string (gender anchor enforced), or None on failure.
    """
    character_block = build_character_input_block(char_info, dialogue_samples)
    existing_context = _build_existing_voices_context(existing_voices)

    user_prompt = render_voice_design_user(character_block, existing_context)

    print(f"\n  --- Voice Design LLM Call for '{char_name}' ---")
    print(f"  User prompt ({count_tokens(user_prompt)} tokens):")
    print(f"  {user_prompt[:500]}{'...' if len(user_prompt) > 500 else ''}")

    provider = OpenAIProvider(openai_client=async_openai_client)
    model = LlamaCppCompatibleChatModel(model_name, provider=provider)
    agent = Agent(
        model=model,
        output_type=NativeOutput(SingleVoiceDesignOutput),
        retries=3,
        model_settings=build_model_settings("general"),
        system_prompt=SYSTEM_PROMPT,
    )

    result = await agent.run(user_prompt)
    token_usage = result.usage()
    print(f"  Voice Design LLM usage: {token_usage.input_tokens} input, {token_usage.output_tokens} output, {token_usage.total_tokens} total")

    design = result.output
    instruction = _ensure_gender_lead(
        design.voice_design_instruction, design.gender, char_info.get("gender", "")
    )

    print(f"  Design for '{char_name}':")
    if _INCLUDE_REASONING_FIELDS:
        print(f"    Reasoning: {design.reasoning[:120]}{'...' if len(design.reasoning) > 120 else ''}")
    print(f"    Gender: {design.gender}")
    print(f"    Best age: {design.best_age}")
    print(f"    Instruction (resolved): {instruction}")

    return instruction


async def generate_voice_designs(
    async_openai_client: AsyncOpenAI,
    model_name: str,
    character_map_path: str = "character_gender_map.json",
    jsonl_path: str = "speaker_attributed_book.jsonl",
):
    """
    Main entry point: generate voice design instructions for all characters.
    Reads character_gender_map.json and speaker_attributed_book.jsonl,
    generates instructions via LLM, and writes them back to the character map.

    Generation is parallel by gender: each gender's characters form one
    sequential chain (so every call sees the full set of same-gender designs
    generated before it, as the prompt requires) and the chains run
    concurrently, bounded by VOICE_DESIGN_LLM_MAX_PARALLEL_REQUESTS_BATCH_SIZE.

    Yields progress strings for UI updates.
    """
    # Validate inputs exist
    if not os.path.exists(character_map_path):
        yield f"Error: {character_map_path} not found. Run character identification first."
        return
    if not os.path.exists(jsonl_path):
        yield f"Error: {jsonl_path} not found. Run character identification first."
        return

    yield "Loading character data and dialogue samples..."

    full_json = read_json(character_map_path)
    jsonl_data = read_jsonl(jsonl_path)

    print(f"\n{'='*80}")
    print(f"VOICE DESIGN GENERATION - DEBUG")
    print(f"{'='*80}")
    print(f"  Loaded {character_map_path} - top-level keys: {list(full_json.keys())}")
    print(f"  Loaded {jsonl_path} - {len(jsonl_data)} lines")

    # character_gender_map.json has structure: {"legend": {...}, "scores": {char_name: {...}, ...}}
    # The actual character data lives under the "scores" key
    character_map = full_json.get("scores", full_json)
    book_fingerprint = _character_map_fingerprint(character_map, model_name)
    print(f"  Characters in scores: {list(character_map.keys())}")

    # Collect dialogue samples for each non-narrator character
    character_names = {
        name.lower() for name in character_map.keys()
        if name.lower() not in ("narrator", "unknown")
    }
    print(f"  Filtered character names (excluding narrator/unknown): {sorted(character_names)}")

    if not character_names:
        yield "No non-narrator characters found in character map. Nothing to generate."
        return

    dialogue_samples = collect_dialogue_samples_per_character(jsonl_data, character_names)

    yield f"Found {len(character_names)} characters. Collecting dialogue samples..."

    print(f"\n  Character details:")
    for name in sorted(character_names):
        info = character_map.get(name, {})
        sample_count = len(dialogue_samples.get(name, []))
        print(f"    {name}:")
        print(f"      gender={info.get('gender', '?')}, age={info.get('age', '?')}, age_desc={info.get('age_description', '?')}")
        print(f"      traits={info.get('personality_traits', [])}, speaking_style={info.get('speaking_style', '?')}")
        print(f"      description: {info.get('description', 'N/A')[:100]}")
        print(f"      dialogue samples: {sample_count}")
        for i, sample in enumerate(dialogue_samples.get(name, [])[:3]):
            print(f"        [{i+1}] \"{sample[:80]}{'...' if len(sample) > 80 else ''}\"")
    print()

    yield f"Processing {len(character_names)} characters (parallel by gender, " \
          f"max {VOICE_DESIGN_LLM_MAX_PARALLEL_REQUESTS_BATCH_SIZE} concurrent LLM calls)..."

    sorted_names = sorted(character_names)
    total = len(sorted_names)
    all_designs: Dict[str, str] = {}

    # The prompt's differentiation constraint binds only within a gender
    # ("MUST use different physical vocal properties from any existing
    # same-gender voice"), so characters of different genders are independent:
    # each gender forms one sequential chain and the chains run concurrently.
    # A chain must stay sequential so every call sees the full set of
    # same-gender designs generated before it - the same context the old
    # fully-sequential run built (minus cross-gender entries, which the prompt
    # explicitly tells the model to ignore).
    chains: Dict[str, List[str]] = {}
    for name in sorted_names:
        group = (character_map.get(name, {}).get("gender") or "unknown").strip().lower()
        chains.setdefault(group, []).append(name)

    semaphore = asyncio.Semaphore(VOICE_DESIGN_LLM_MAX_PARALLEL_REQUESTS_BATCH_SIZE)
    progress = {"done": 0}
    progress_queue: asyncio.Queue = asyncio.Queue()
    chain_errors: Dict[str, str] = {}

    async def _generate_gender_chain(names: List[str]):
        """Sequential chain for one gender. Yields progress strings; appends
        successful designs to the shared all_designs dict."""
        existing_voices: List[tuple] = []
        for name in names:
            char_info = character_map.get(name, {})
            samples = dialogue_samples.get(name, [])
            char_gender = char_info.get("gender", "unknown")

            progress["done"] += 1
            idx = progress["done"]
            yield f"[{idx}/{total}] Generating voice design for '{name}'..."

            char_start = time.perf_counter()
            try:
                async with semaphore:
                    instruction = await generate_voice_design_for_character(
                        char_name=name,
                        char_info=char_info,
                        dialogue_samples=samples,
                        existing_voices=existing_voices,
                        async_openai_client=async_openai_client,
                        model_name=model_name,
                        book_fingerprint=book_fingerprint,
                    )
                char_elapsed = time.perf_counter() - char_start
                print(f"  ⏱️  Voice design for '{name}' took {char_elapsed:.2f}s")
                if instruction:
                    all_designs[name] = instruction
                    existing_voices.append((name, char_gender, instruction))
                    yield f"[{idx}/{total}] Voice design for '{name}' complete."
                else:
                    yield f"[{idx}/{total}] Warning: no design returned for '{name}'."
            except Exception as e:
                char_elapsed = time.perf_counter() - char_start
                print(f"  ⏱️  Voice design for '{name}' failed after {char_elapsed:.2f}s")
                traceback.print_exc()
                yield f"[{idx}/{total}] Error generating design for '{name}': {str(e)}. Skipping."

    async def _run_chain(gender: str, names: List[str]):
        """Drive one gender chain, forwarding its progress strings to the
        shared queue. The None sentinel is always queued, even if the chain
        crashes, so the outer loop below can never deadlock on it."""
        try:
            async for message in _generate_gender_chain(names):
                await progress_queue.put(message)
        except Exception:
            chain_errors[gender] = traceback.format_exc()
        finally:
            await progress_queue.put(None)

    generation_start = time.perf_counter()
    chain_tasks = [
        asyncio.create_task(_run_chain(gender, names))
        for gender, names in sorted(chains.items())
    ]
    active_chains = len(chain_tasks)
    while active_chains > 0:
        message = await progress_queue.get()
        if message is None:
            active_chains -= 1
        else:
            yield message
    for task in chain_tasks:
        await task
    for gender, tb in chain_errors.items():
        print(f"\n  Voice design chain for gender '{gender}' crashed unexpectedly:")
        print(tb)
        yield f"Chain for gender '{gender}' crashed unexpectedly (see traceback)."

    generation_elapsed = time.perf_counter() - generation_start
    print(f"\n⏱️  Voice design generation took {generation_elapsed:.2f}s ({generation_elapsed/60:.2f} min) for {total} characters "
          f"({generation_elapsed/total:.2f}s avg per character)")

    # Write designs back into the scores section of the full JSON
    updated_count = 0
    for char_name, instruction in all_designs.items():
        if char_name in character_map:
            character_map[char_name]["voice_design_instruction"] = instruction
            updated_count += 1
            print(f"  Set voice design for '{char_name}': {instruction[:80]}...")

    # Persist the full JSON structure (with legend + updated scores)
    full_json["scores"] = character_map
    write_json_to_file(full_json, character_map_path)

    print(f"\n  Final voice design summary:")
    for name in sorted(character_names):
        info = character_map.get(name, {})
        instruction = info.get("voice_design_instruction", "NOT SET")
        status = "OK" if instruction != "NOT SET" else "MISSING"
        print(f"    [{status}] {name}: {instruction[:100]}{'...' if len(instruction) > 100 else ''}")
    print()

    # Report characters that didn't get designs
    missing = character_names - set(all_designs.keys())
    if missing:
        yield f"Warning: {len(missing)} characters did not receive voice designs: {', '.join(sorted(missing))}"

    yield f"Voice design generation complete in {generation_elapsed:.1f}s. Updated {updated_count}/{len(character_names)} characters in {character_map_path}."
