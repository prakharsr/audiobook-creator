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

import os
import traceback
import httpx
from dotenv import load_dotenv

load_dotenv()

from utils.llm_settings import (
    TTS_MODEL,
    TTS_BASE_URL,
    TTS_API_KEY,
    QWEN3_TTS_MODEL_NAME,
    QWEN3_TTS_CLONE_BASE_URL,
    QWEN3_TTS_CLONE_API_KEY,
    QWEN3_TTS_CLONE_MODEL_NAME,
)


async def check_if_audio_generator_api_is_up(client, httpx_client=None):
    if TTS_MODEL == "qwen3-tts":
        # Check if reference clips exist - if so, check the clone (Base) endpoint
        narrator_voices_dir = os.path.join("static_files", "narrator_voices")
        has_narrator_voices = os.path.isdir(narrator_voices_dir) and any(
            f.lower().endswith(".wav") for f in os.listdir(narrator_voices_dir)
        )
        if os.path.exists("reference_clips/mapping.json") or has_narrator_voices:
            clone_ok, clone_err = await _check_qwen3_tts_clone_api(httpx_client)
            if not clone_ok:
                # Fall back to checking VoiceDesign endpoint if clone endpoint is down
                print(f"Clone endpoint check failed: {clone_err}")
                print("Falling back to VoiceDesign endpoint check...")
                return await _check_qwen3_tts_api(httpx_client)
            return clone_ok, clone_err
        return await _check_qwen3_tts_api(httpx_client)
    
    try:
        voice = None
        if TTS_MODEL == "kokoro":
            voice = "af_heart"
        elif TTS_MODEL == "orpheus":
            voice = "tara"
        # Entering the context is the probe: the SDK makes the request there and raises an
        # APIStatusError for a non-2xx status (measured 2026-11-27 against a local handler
        # returning 500 - it raises InternalServerError), so reaching the return means the
        # endpoint answered. What it does NOT prove is the gap the two Qwen3-TTS branches in this
        # file close: `_check_qwen3_tts_api` and `_check_qwen3_tts_clone_api` each decode the
        # response and reject one whose text starts with the literal `{"error"` - an error JSON
        # served with a success status - while nothing here reads a byte of the response, so a 200
        # carrying no audio still passes this branch. Retiring that difference, or recording why
        # the kokoro / orpheus path need not check, is open work carried in
        # docs/prerelease_productionize_implementation_handoff.md.
        async with client.audio.speech.with_streaming_response.create(
            model=TTS_MODEL,
            voice=voice,
            response_format="wav",
            speed=0.85,
            input="Hello, how are you ?",
            timeout=1800
        ):
            return True, None
    except Exception as e:
        traceback.print_exc()
        return False, f"The {TTS_MODEL.upper()} API is not working. Please check if the .env file is correctly set up and the {TTS_MODEL.upper()} API is up. Error: " + str(e)


async def _check_qwen3_tts_api(httpx_client):
    try:
        url = f"{TTS_BASE_URL}/audio/speech"
        payload = {
            "model": QWEN3_TTS_MODEL_NAME,
            "input": "Hello, this is a health check.",
            "response_format": "wav",
            "instructions": "Female, adult, warm voice.",
            "task_type": "VoiceDesign",
            "language": "English",
            "max_new_tokens": 512,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {TTS_API_KEY}",
        }

        if httpx_client is None:
            async with httpx.AsyncClient(timeout=1800.0) as temp_client:
                resp = await temp_client.post(url, json=payload, headers=headers)
        else:
            resp = await httpx_client.post(url, json=payload, headers=headers)

        if resp.status_code != 200:
            return False, f"Qwen3-TTS API returned HTTP {resp.status_code}: {resp.text[:300]}"

        # Check for JSON error body disguised as 200
        try:
            txt = resp.content.decode("utf-8")
            if txt.startswith('{"error"'):
                return False, f"Qwen3-TTS API error: {txt[:300]}"
        except UnicodeDecodeError:
            pass

        return True, None

    except Exception as e:
        traceback.print_exc()
        return False, "The Qwen3-TTS API is not working. Please check if the .env file is correctly set up and the vLLM-omni server is running. Error: " + str(e)


def _load_narrator_ref_for_health_check():
    """Load a real narrator reference clip + transcript for the clone API health check.
    Scans static_files/narrator_voices/ for the first valid .wav/.txt pair.
    Returns (base64_data_url, ref_text) or (None, None) if unavailable."""
    import base64
    voices_dir = os.path.join("static_files", "narrator_voices")
    if not os.path.isdir(voices_dir):
        return None, None
    try:
        for fname in sorted(os.listdir(voices_dir)):
            if not fname.lower().endswith(".wav"):
                continue
            stem = fname[:-4]
            txt_path = os.path.join(voices_dir, stem + ".txt")
            wav_path = os.path.join(voices_dir, fname)
            if not os.path.isfile(txt_path):
                continue
            with open(txt_path, "r", encoding="utf-8") as f:
                ref_text = f.read().strip()
            if not ref_text:
                continue
            with open(wav_path, "rb") as af:
                audio_bytes = af.read()
            b64 = base64.b64encode(audio_bytes).decode("utf-8")
            return f"data:audio/wav;base64,{b64}", ref_text
    except Exception as e:
        print(f"  Warning: could not load narrator ref for health check: {e}")
    return None, None


async def _check_qwen3_tts_clone_api(httpx_client):
    """Health check for the Qwen3-TTS Base model (voice cloning) endpoint.
    Uses the real narrator reference clip from static_files/ so the server
    receives valid audio (invalid audio fatally crashes vLLM-omni)."""
    try:
        ref_audio_b64, ref_text = _load_narrator_ref_for_health_check()

        if ref_audio_b64 is None:
            # No valid ref clip available -- fall back to /v1/models GET check
            print("  No narrator ref clip found for clone health check, falling back to /v1/models endpoint")
            base = QWEN3_TTS_CLONE_BASE_URL.rstrip("/")
            models_url = f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models"
            headers = {"Authorization": f"Bearer {QWEN3_TTS_CLONE_API_KEY}"}
            if httpx_client is None:
                async with httpx.AsyncClient(timeout=30.0) as temp_client:
                    resp = await temp_client.get(models_url, headers=headers)
            else:
                resp = await httpx_client.get(models_url, headers=headers)
            if resp.status_code < 500:
                return True, None
            return False, f"Qwen3-TTS Clone API returned HTTP {resp.status_code}: {resp.text[:300]}"

        url = f"{QWEN3_TTS_CLONE_BASE_URL}/audio/speech"
        payload = {
            "model": QWEN3_TTS_CLONE_MODEL_NAME,
            "input": "Health check.",
            "response_format": "wav",
            "task_type": "Base",
            "ref_audio": ref_audio_b64,
            "ref_text": ref_text,
            "language": "English",
            "max_new_tokens": 256,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {QWEN3_TTS_CLONE_API_KEY}",
        }

        if httpx_client is None:
            async with httpx.AsyncClient(timeout=300.0) as temp_client:
                resp = await temp_client.post(url, json=payload, headers=headers)
        else:
            resp = await httpx_client.post(url, json=payload, headers=headers)

        if resp.status_code == 200:
            # Detect JSON error body disguised as 200
            try:
                txt = resp.content.decode("utf-8")
                if txt.startswith('{"error"'):
                    return False, f"Qwen3-TTS Clone API error: {txt[:300]}"
            except UnicodeDecodeError:
                pass
            print(f"  Clone API health check OK (generated audio, {len(resp.content)} bytes)")
            return True, None

        if resp.status_code >= 500:
            return False, f"Qwen3-TTS Clone API returned HTTP {resp.status_code}: {resp.text[:300]}"

        return True, None

    except Exception as e:
        traceback.print_exc()
        return False, f"The Qwen3-TTS Clone (Base model) API is not reachable. Please check if the Base model vLLM-omni server is running at {QWEN3_TTS_CLONE_BASE_URL}. Error: " + str(e)