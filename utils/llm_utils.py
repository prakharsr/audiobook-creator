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

import traceback
import json
from dotenv import load_dotenv
import random
import asyncio
from openai import AsyncOpenAI
import httpx
import re
from pydantic_ai.models.openai import OpenAIChatModel
from utils.text_preprocessing import normalize_unicode_for_tts
from utils.llm_settings import (
    TTS_SPEED,
    NO_THINK_MODE,
    HOSTED_PROVIDER,
    LLM_SCHEMA_REASONING_FIELDS,
    LLM_REASONING_EFFORT,
    LLM_TEMPERATURE,
    LLM_TOP_P,
    LLM_TOP_K,
    LLM_MIN_P,
    LLM_REPETITION_PENALTY,
    MAX_RETRIES,
    AUDIO_QUALITY_MAX_RETRIES,
    BASE_DELAY,
    MAX_DELAY,
    TTS_TIMEOUT,
)
# `LLM_TIMEOUT` is read through the module, not imported by name: the character-ID
# run fingerprint hashes this file's `timeout` value, so the request body and the
# hash must resolve the same declaration. An import-time copy here plus another in
# a caller is two values for one knob, and the fingerprint can only ever hash one
# of them - a run could then carry a timeout the map was not fingerprinted against.
from utils import llm_settings

load_dotenv()


class LlamaCppCompatibleChatModel(OpenAIChatModel):
    """Wraps OpenAIChatModel to fix a llama.cpp compatibility issue where tool-call
    ``function.arguments`` is returned as a parsed dict instead of a JSON string.
    pydantic-ai re-validates the raw response via ``ChatCompletion.model_validate``
    which expects ``arguments`` to be a string, so we serialize any dict back to
    a JSON string before handing off to the parent.

    Output mode (reality, re-verified 2026-09-15): all four Agents (character
    extraction, speaker matching, name disambiguation, voice design) run
    pydantic-ai's NativeOutput, whose structured-output requests carry
    ``response_format=json_schema``. That coexists with the thinking phase on this
    self-hosted llama.cpp stack — probe-verified 2026-09-08
    (``scripts/probe_llm_request_features.py`` scenario 4 is the exact stage-2 wire
    body, with scenarios 5/6 covering other thinking levels / OFF). The
    ``_process_response`` dict-to-JSON repair below only fires on tool calls, i.e.
    ToolOutput mode, which no Agent currently uses; it stays as a safety net in case
    a future Agent switches to ToolOutput or a backend change reintroduces dict
    arguments. Re-probe before relying on this after any backend or model change
    (verify-self-hosted-llm-serving-behavior)."""

    def _process_response(self, response):
        if hasattr(response, 'choices') and response.choices:
            for choice in response.choices:
                if choice.message and choice.message.tool_calls:
                    for tc in choice.message.tool_calls:
                        if (
                            hasattr(tc, 'function')
                            and tc.function
                            and isinstance(tc.function.arguments, dict)
                        ):
                            tc.function.arguments = json.dumps(tc.function.arguments)
        return super()._process_response(response)


def clean_thinking_tags(response_text):
    """
    Remove <think> XML tags and their content from LLM responses.
    
    Args:
        response_text (str): The raw response from the LLM
        
    Returns:
        str: The cleaned response with thinking tags removed
    """
    if not response_text:
        return response_text
    
    # Remove <think>...</think> blocks (including multiline)
    cleaned = re.sub(r'<think>.*?</think>', '', response_text, flags=re.DOTALL)
    
    # Remove content before closing </think> tag if opening tag is missing
    cleaned = re.sub(r'^.*?</think>', '', cleaned, flags=re.DOTALL)
    
    # Remove any remaining standalone thinking tags
    cleaned = re.sub(r'</?think>', '', cleaned)
    
    # Clean up extra whitespace and newlines
    cleaned = cleaned.strip()
    
    return cleaned

def _is_no_think_enabled():
    # Both knobs arrive as strings straight from os.environ.get, so the `== True` this line used to
    # carry compared a str to a bool and could only ever be False - the string form is the whole
    # test. The value is matched exactly and lower-case because .env_sample documents exactly those
    # two spellings. Only the resolved answer reaches the character-ID fingerprint, as
    # `enable_thinking` inside `extra_body`: `false` and `True` hash alike, and only a flip across
    # the `true` boundary forces a fresh extraction run (measured 2026-11-28). The knob whose raw
    # string the fingerprint hashes verbatim is `LLM_SCHEMA_REASONING_FIELDS`, not this one.
    return NO_THINK_MODE == "true"

def _is_hosted_provider_enabled():
    # Same exact-lower-case-string convention as _is_no_think_enabled: both knobs arrive as
    # strings straight from os.environ.get, and .env_sample documents exactly those two
    # spellings ("True" with a capital T stays off, same as NO_THINK_MODE). On this route the
    # character-ID fingerprint moves anyway - the hashed build_model_settings payload loses
    # the provider-specific fields - so a hosted run never resumes a local-stack checkpoint.
    return HOSTED_PROVIDER == "true"

def is_schema_reasoning_enabled():
    """Whether to include reasoning/thinking fields in pydantic output schemas.
    Controlled by LLM_SCHEMA_REASONING_FIELDS env var (default false)."""
    return LLM_SCHEMA_REASONING_FIELDS == "true"

def check_if_have_to_include_no_think_token():
    """Deprecated: no-think is now handled exclusively via chat_template_kwargs
    in get_thinking_extra_body(). The /no_think text token was a vLLM-specific
    convention that llama.cpp treats as literal prompt text, so we no longer emit it."""
    return ""

def get_thinking_extra_body(reasoning_effort=None):
    """Returns the extra_body dict that controls thinking + reasoning level on the wire.

    - HOSTED_PROVIDER=true (hosted-API route, no local GPU): sends no provider-specific
      fields at all - an empty dict. This branch wins over NO_THINK_MODE. See the
      HOSTED_PROVIDER comment in utils/llm_settings.py for the measured 400s it avoids.
    - NO_THINK_MODE=true (legacy mode for non-thinking models): sends
      {"chat_template_kwargs": {"enable_thinking": False}} and nothing else.
    - NO_THINK_MODE=false (thinking models, e.g. Qwen3.8 on llama.cpp started
      WITHOUT reasoning baked into the chat template): sends
      chat_template_kwargs {enable_thinking: True, preserve_thinking: True} plus a
      top-level "reasoning_effort" at the resolved level.

    Level resolution (first non-empty wins): explicit call-site argument >
    per-task env override (passed through by the call site) > LLM_REASONING_EFFORT
    global env var (default "xhigh").
    """
    if _is_hosted_provider_enabled():
        return {}
    if _is_no_think_enabled():
        return {"chat_template_kwargs": {"enable_thinking": False}}
    extra_body = {"chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True}}
    level = reasoning_effort or LLM_REASONING_EFFORT
    if level:
        extra_body["reasoning_effort"] = level
    return extra_body

def get_sampling_params(task_type="general"):
    """
    Get sampling parameters based on the nature of the task.

    Values follow the Qwen3.8-27B model card, Thinking Mode set, and are verified on
    the recommended model (Qwen4-35B-A3B): temperature=1.0, top_p=0.95, top_k=20,
    min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0.

    The card defines a single set for thinking mode, so both task types use it.
    `task_type` ("deterministic" for character extraction / speaker matching /
    structured output, "general" for everything else) is kept for call-site
    compatibility and future per-task tuning.

    min_p and repetition_penalty are sent explicitly because the llama.cpp
    server otherwise applies its own defaults (min_p=0.05,
    repetition_penalty=1.1), which would silently deviate from the card.

    No presence/frequency penalty is applied (card value is 0.0, i.e. the server
    default): penalties cause name mutations in structured output by penalising
    common subword tokens the model needs to reproduce faithfully.

    All values can be overridden via env vars: LLM_TEMPERATURE, LLM_TOP_P,
    LLM_TOP_K, LLM_MIN_P, LLM_REPETITION_PENALTY

    Returns:
        Dict with keys: temperature, top_p, top_k, min_p, repetition_penalty
    """
    return {
        "temperature": LLM_TEMPERATURE,
        "top_p": LLM_TOP_P,
        "top_k": LLM_TOP_K,
        "min_p": LLM_MIN_P,
        "repetition_penalty": LLM_REPETITION_PENALTY,
    }

def build_model_settings(task_type="general", reasoning_effort=None):
    """
    Build a model_settings dict ready for pydantic-ai Agent or raw OpenAI calls.
    Merges sampling params with thinking/reasoning extra_body. top_k, min_p and
    repetition_penalty ride in extra_body (pydantic-ai's ModelSettings does not
    expose them as first-class fields). On the hosted route (HOSTED_PROVIDER=true)
    the three are omitted - strict hosted endpoints 400 on them - and only
    temperature/top_p go out.

    Args:
        task_type: "deterministic" or "general"
        reasoning_effort: optional per-call reasoning level (e.g. "low" for the
            stage-2 speaker-matching hot path); falls back to LLM_REASONING_EFFORT

    Returns:
        Dict suitable for pydantic-ai model_settings
    """
    sampling = get_sampling_params(task_type)
    extra_body = get_thinking_extra_body(reasoning_effort) or {}
    if not _is_hosted_provider_enabled():
        # The three llama.cpp sampling fields ride in extra_body; a strict hosted
        # endpoint 400s on them, so the hosted route sends temperature/top_p only.
        extra_body["top_k"] = sampling["top_k"]
        extra_body["min_p"] = sampling["min_p"]
        extra_body["repetition_penalty"] = sampling["repetition_penalty"]

    return {
        "temperature": sampling["temperature"],
        "top_p": sampling["top_p"],
        "timeout": llm_settings.LLM_TIMEOUT,
        "extra_body": extra_body,
    }

async def check_if_llm_is_up(async_openai_client, model_name):
    try:
        response = await async_openai_client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "user", "content": "Hello, this is a health test. Reply with any word if you're working."}
            ],
            timeout=llm_settings.LLM_TIMEOUT,
            extra_body=get_thinking_extra_body()
        )
        
        # Clean the response from thinking tags
        raw_content = response.choices[0].message.content.strip()
        cleaned_content = clean_thinking_tags(raw_content)
        return True, cleaned_content
    except Exception as e:
        traceback.print_exc()
        return False, "Your configured LLM is not working. Please check if the .env file is correctly set up. Error: " + str(e)

async def generate_audio_with_retry(client: AsyncOpenAI, tts_model: str, text_to_speak: str, voice_to_speak_in: str, max_retries=MAX_RETRIES):
    """
    Generate audio with retry mechanism and exponential backoff.
    
    Args:
        client: The AsyncOpenAI client instance
        tts_model: The TTS model to use
        text_to_speak: The text to convert to speech
        voice_to_speak_in: The voice to use for TTS
        max_retries: Maximum number of retry attempts
        
    Returns:
        bytearray: Audio data buffer
        
    Raises:
        Exception: If all retry attempts fail
    """
    last_exception = None
    
    for attempt in range(max_retries + 1):
        try:
            # Create an in-memory buffer for the audio data
            audio_buffer = bytearray()
            
            # Generate audio for the part
            async with client.audio.speech.with_streaming_response.create(
                model=tts_model,
                voice=voice_to_speak_in,
                response_format="wav",
                speed=TTS_SPEED,
                input=text_to_speak,
                timeout=TTS_TIMEOUT
            ) as response:
                async for chunk in response.iter_bytes():
                    audio_buffer.extend(chunk)
            
            # If we reach here, the request was successful
            if attempt > 0:
                print(f"Successfully generated audio after {attempt} retry attempts")
            
            return audio_buffer
            
        except Exception as e:
            traceback.print_exc()
            print(f"Error: {e}")
            last_exception = e
                        
            if attempt < max_retries:
                # Calculate delay with exponential backoff and jitter
                delay = min(BASE_DELAY * (2 ** attempt), MAX_DELAY)
                # Add jitter to prevent thundering herd
                jitter = random.uniform(0, 0.1) * delay
                total_delay = delay + jitter
                
                print(f"Connection error on attempt {attempt + 1}/{max_retries + 1}: {e}")
                print(f"Retrying in {total_delay:.2f} seconds...")
                
                await asyncio.sleep(total_delay)
                continue
            else:
                # Either max retries reached or non-connection error
                print(f"Failed to generate audio after {attempt + 1} attempts: {e}")
                break
    
    # If we reach here, all retry attempts failed
    raise Exception(f"Failed to generate audio after {max_retries + 1} attempts. Last error: {last_exception}")


class _AudioQualityError(Exception):
    """Raised when post-generation audio quality validation fails."""
    pass


def _summarise_issues(issues: dict) -> str:
    """Build a short human-readable summary from validate_wav_audio details."""
    parts = []
    dur = issues.get("duration", {})
    if dur.get("is_duration_outlier"):
        parts.append(
            f"duration outlier ({dur.get('duration_seconds', '?')}s "
            f"for {dur.get('word_count', '?')} words)"
        )
    qual = issues.get("quality", {})
    if isinstance(qual, dict) and qual.get("has_quality_issues"):
        stats = qual.get("stats", {})
        if stats.get("silence_percent", 0) > 75:
            parts.append(f"silence {stats['silence_percent']:.0f}%")
        if stats.get("clipped_percent", 0) > 1:
            parts.append(f"clipping {stats['clipped_percent']:.1f}%")
        if stats.get("rms_energy", 1) < 0.01:
            parts.append("low energy")
        rep = qual.get("repeated_segments", {})
        if rep.get("has_repetition"):
            parts.append(f"{rep.get('count', 0)} repeated segments")
        stretch = qual.get("sustained_stretching", {})
        if stretch.get("has_sustained_stretching"):
            parts.append(f"stretching {stretch.get('max_sustained_duration', 0):.1f}s")
        mono = qual.get("monotonic", {})
        if mono.get("is_monotonic"):
            parts.append(f"monotonic (var={mono.get('pitch_variance', 0)})")
    return "; ".join(parts) if parts else "unknown quality issue"


async def generate_audio_qwen3tts_with_retry(
    httpx_client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    model_name: str,
    text_to_speak: str,
    voice_instructions: str,
    language: str = "English",
    max_new_tokens: int = 4096,
    max_retries: int = MAX_RETRIES,
):
    """
    Generate audio via Qwen3-TTS VoiceDesign vLLM-omni endpoint with retry and exponential backoff.
    Includes post-generation audio quality validation that triggers retries for garbled audio.
    
    Args:
        httpx_client: Shared httpx.AsyncClient instance
        base_url: TTS API base URL (e.g. http://host:8091/v1)
        api_key: API key for the TTS service
        model_name: Full model name (e.g. Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign)
        text_to_speak: Text to convert to speech
        voice_instructions: Natural language voice description for VoiceDesign
        language: Target language for generation
        max_new_tokens: Maximum new tokens for the TTS model
        max_retries: Maximum retry attempts
        
    Returns:
        bytearray: WAV audio data
    """
    from utils.audio_quality_analysis import (
        validate_wav_audio,
        save_failed_audio_debug,
        save_passed_audio_debug,
        qwen3_tts_token_budget,
    )

    effective_max_retries = max(max_retries, AUDIO_QUALITY_MAX_RETRIES)
    last_exception = None
    last_audio_buffer = None
    url = f"{base_url}/audio/speech"

    # Bring source text back in-distribution (NBSP / zero-width / unicode-ellipsis)
    # and bound the per-line token budget so a destabilized line cannot run away
    # to the full max_model_len and spike stage-0 KV / first-chunk latency.
    text_to_speak = normalize_unicode_for_tts(text_to_speak)
    effective_max_new_tokens = qwen3_tts_token_budget(text_to_speak, max_new_tokens)

    payload = {
        "model": model_name,
        "input": text_to_speak,
        "response_format": "wav",
        "instructions": voice_instructions,
        "task_type": "VoiceDesign",
        "language": language,
        "max_new_tokens": effective_max_new_tokens,
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    for attempt in range(effective_max_retries + 1):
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

            audio_buffer = bytearray(resp.content)
            last_audio_buffer = audio_buffer

            is_ok, issues = validate_wav_audio(bytes(audio_buffer), text_to_speak)
            if not is_ok:
                save_failed_audio_debug(bytes(audio_buffer), text_to_speak, issues, attempt=attempt)
                raise _AudioQualityError(
                    f"Audio quality check failed on attempt {attempt + 1}: {_summarise_issues(issues)}"
                )
            else:
                save_passed_audio_debug(bytes(audio_buffer), text_to_speak, issues, attempt=attempt)

            if attempt > 0:
                print(f"Successfully generated audio after {attempt} retry attempts")

            return audio_buffer

        except _AudioQualityError as e:
            print(f"Audio quality issue: {e}")
            last_exception = e

            if attempt < effective_max_retries:
                delay = min(BASE_DELAY * (2 ** attempt), MAX_DELAY)
                jitter = random.uniform(0, 0.1) * delay
                total_delay = delay + jitter

                print(f"Audio quality retry {attempt + 1}/{effective_max_retries + 1}, retrying in {total_delay:.2f}s...")
                await asyncio.sleep(total_delay)
                continue
            else:
                print(
                    f"Quality checks failed after {attempt + 1} attempts, "
                    f"falling back to last generated audio for: '{text_to_speak[:60]}...'"
                )
                return last_audio_buffer

        except Exception as e:
            traceback.print_exc()
            print(f"Error: {e}")
            last_exception = e

            if attempt < effective_max_retries:
                delay = min(BASE_DELAY * (2 ** attempt), MAX_DELAY)
                jitter = random.uniform(0, 0.1) * delay
                total_delay = delay + jitter

                print(f"Connection error on attempt {attempt + 1}/{effective_max_retries + 1}: {e}")
                print(f"Retrying in {total_delay:.2f} seconds...")

                await asyncio.sleep(total_delay)
                continue
            else:
                if last_audio_buffer is not None:
                    print(
                        f"Generation failed after {attempt + 1} attempts, "
                        f"falling back to last generated audio for: '{text_to_speak[:60]}...'"
                    )
                    return last_audio_buffer
                print(f"Failed to generate audio after {attempt + 1} attempts: {e}")
                break

    raise Exception(f"Failed to generate Qwen3-TTS audio after {effective_max_retries + 1} attempts. Last error: {last_exception}")


async def generate_audio_qwen3tts_clone_with_retry(
    httpx_client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    model_name: str,
    text_to_speak: str,
    ref_audio_base64: str,
    ref_text: str,
    language: str = "English",
    max_new_tokens: int = 4096,
    max_retries: int = MAX_RETRIES,
):
    """
    Generate audio via Qwen3-TTS Base model voice cloning endpoint with retry and exponential backoff.
    Uses a reference audio clip to clone the voice for consistent character voices.
    Includes post-generation audio quality validation that triggers retries for garbled audio.
    
    Args:
        httpx_client: Shared httpx.AsyncClient instance
        base_url: Base model API URL (e.g. http://host:8092/v1)
        api_key: API key for the TTS service
        model_name: Full Base model name (e.g. Qwen/Qwen3-TTS-12Hz-1.7B-Base)
        text_to_speak: Text to convert to speech
        ref_audio_base64: Base64 data URL of the reference audio clip
        ref_text: Transcript of the reference audio clip
        language: Target language for generation
        max_new_tokens: Maximum new tokens for the TTS model
        max_retries: Maximum retry attempts
        
    Returns:
        bytearray: WAV audio data
    """
    from utils.audio_quality_analysis import (
        validate_wav_audio,
        save_failed_audio_debug,
        save_passed_audio_debug,
        qwen3_tts_token_budget,
    )

    effective_max_retries = max(max_retries, AUDIO_QUALITY_MAX_RETRIES)
    last_exception = None
    last_audio_buffer = None
    url = f"{base_url}/audio/speech"

    # Bring source text back in-distribution (NBSP / zero-width / unicode-ellipsis)
    # and bound the per-line token budget so a destabilized line cannot run away
    # to the full max_model_len and spike stage-0 KV / first-chunk latency.
    text_to_speak = normalize_unicode_for_tts(text_to_speak)
    effective_max_new_tokens = qwen3_tts_token_budget(text_to_speak, max_new_tokens)

    payload = {
        "model": model_name,
        "input": text_to_speak,
        "response_format": "wav",
        "task_type": "Base",
        "ref_audio": ref_audio_base64,
        "ref_text": ref_text,
        "language": language,
        "max_new_tokens": effective_max_new_tokens,
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    for attempt in range(effective_max_retries + 1):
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

            audio_buffer = bytearray(resp.content)
            last_audio_buffer = audio_buffer

            is_ok, issues = validate_wav_audio(bytes(audio_buffer), text_to_speak)
            if not is_ok:
                save_failed_audio_debug(bytes(audio_buffer), text_to_speak, issues, attempt=attempt)
                raise _AudioQualityError(
                    f"Audio quality check failed on attempt {attempt + 1}: {_summarise_issues(issues)}"
                )
            else:
                save_passed_audio_debug(bytes(audio_buffer), text_to_speak, issues, attempt=attempt)

            if attempt > 0:
                print(f"Successfully generated cloned audio after {attempt} retry attempts")

            return audio_buffer

        except _AudioQualityError as e:
            print(f"Clone audio quality issue: {e}")
            last_exception = e

            if attempt < effective_max_retries:
                delay = min(BASE_DELAY * (2 ** attempt), MAX_DELAY)
                jitter = random.uniform(0, 0.1) * delay
                total_delay = delay + jitter

                print(f"Clone quality retry {attempt + 1}/{effective_max_retries + 1}, retrying in {total_delay:.2f}s...")
                await asyncio.sleep(total_delay)
                continue
            else:
                print(
                    f"Clone quality checks failed after {attempt + 1} attempts, "
                    f"falling back to last generated audio for: '{text_to_speak[:60]}...'"
                )
                return last_audio_buffer

        except Exception as e:
            traceback.print_exc()
            print(f"Error: {e}")
            last_exception = e

            if attempt < effective_max_retries:
                delay = min(BASE_DELAY * (2 ** attempt), MAX_DELAY)
                jitter = random.uniform(0, 0.1) * delay
                total_delay = delay + jitter

                print(f"Clone request error on attempt {attempt + 1}/{effective_max_retries + 1}: {e}")
                print(f"Retrying in {total_delay:.2f} seconds...")

                await asyncio.sleep(total_delay)
                continue
            else:
                if last_audio_buffer is not None:
                    print(
                        f"Clone generation failed after {attempt + 1} attempts, "
                        f"falling back to last generated audio for: '{text_to_speak[:60]}...'"
                    )
                    return last_audio_buffer
                print(f"Failed to generate cloned audio after {attempt + 1} attempts: {e}")
                break

    raise Exception(f"Failed to generate Qwen3-TTS cloned audio after {effective_max_retries + 1} attempts. Last error: {last_exception}")