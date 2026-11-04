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

import io
import json
import logging
import math
import os
import re
import wave
from datetime import datetime
from typing import Optional

import numpy as np
from scipy.signal import correlate, spectrogram

logger = logging.getLogger(__name__)

from utils.llm_settings import (
    ENABLE_AUDIO_QUALITY_CHECK,
    AUDIO_QUALITY_MAX_RETRIES,
    ENABLE_AUDIO_QUALITY_DEBUG,
    AUDIO_QUALITY_DEBUG_DIR,
)


# ---------------------------------------------------------------------------
# Word counting
# ---------------------------------------------------------------------------

def normalize_and_count_words(text: str) -> int:
    """Normalize text and count actual words, treating separators as word boundaries."""
    if not text or not text.strip():
        return 0
    normalized = re.sub(r'[-_|/\\]+', ' ', text)
    normalized = re.sub(r'[^\w\s]', ' ', normalized)
    words = [w for w in normalized.split() if w.strip()]
    return len(words)


# ---------------------------------------------------------------------------
# Per-line token budget
# ---------------------------------------------------------------------------

# Codec frame rate of the Qwen3-TTS-12Hz talker: one audio token per frame.
QWEN3_TTS_CODEC_HZ = 12
# Slowest plausible narration, in words/sec -- mirrors is_audio_duration_outlier's
# MIN_WORDS_PER_SECOND. Used to bound runaways, never to truncate real speech.
_TTS_MIN_WORDS_PER_SECOND = 2.0
# Headroom over that slowest-plausible duration. Large on purpose so dramatic
# pauses or slow delivery are never cut off; only true runaways are bounded.
_TTS_BUDGET_HEADROOM = 3.0
# Floor so very short lines still have ample room for natural delivery.
_TTS_MIN_TOKEN_BUDGET = 256


def qwen3_tts_token_budget(text: str, ceiling: int) -> int:
    """Length-aware ``max_new_tokens`` for a single Qwen3-TTS line.

    A short line ("Leto said.") needs only tens of codec tokens, yet the talker
    can run away to the full ``max_model_len`` (4096) on destabilizing input,
    exhausting stage-0 KV and spiking latency. This derives a generous per-line
    budget from the same duration model the quality validator uses (slowest
    plausible speech at :data:`_TTS_MIN_WORDS_PER_SECOND`), then clamps it to
    ``ceiling`` (the configured ``max_new_tokens`` / stage-0 ``max_model_len``).
    The headroom is wide enough that any line the validator would accept is
    never truncated; only genuine runaways are bounded.
    """
    ceiling = int(ceiling)
    words = normalize_and_count_words(text)
    if words <= 0:
        return min(ceiling, _TTS_MIN_TOKEN_BUDGET)
    seconds = words / _TTS_MIN_WORDS_PER_SECOND * _TTS_BUDGET_HEADROOM
    budget = max(_TTS_MIN_TOKEN_BUDGET, math.ceil(seconds * QWEN3_TTS_CODEC_HZ))
    return min(ceiling, budget)


# ---------------------------------------------------------------------------
# Basic statistics
# ---------------------------------------------------------------------------

def compute_basic_stats(audio: np.ndarray) -> dict:
    """Compute silence %, clipping %, RMS energy on a float32 array in [-1, 1]."""
    return {
        "max": float(np.max(audio)),
        "min": float(np.min(audio)),
        "mean": float(np.mean(audio)),
        "rms_energy": float(np.sqrt(np.mean(audio ** 2))),
        "silence_percent": float(np.mean(np.abs(audio) < 0.01)) * 100,
        "clipped_percent": float(np.mean(np.abs(audio) > 0.98)) * 100,
    }


# ---------------------------------------------------------------------------
# Repeated segment detection (cross-correlation)
# ---------------------------------------------------------------------------

def detect_repeated_segments(
    audio: np.ndarray,
    sample_rate: int,
    window_ms: int = 300,
    similarity_threshold: float = 0.85,
    energy_threshold: float = 0.02,
) -> list[tuple[float, float]]:
    """Detect looped audio via normalised cross-correlation of adjacent windows."""
    window_samples = int(sample_rate * window_ms / 1000)
    repeated = []

    for i in range(0, len(audio) - 2 * window_samples, window_samples):
        seg1 = audio[i : i + window_samples]
        seg2 = audio[i + window_samples : i + 2 * window_samples]

        if np.std(seg1) == 0 or np.std(seg2) == 0:
            continue
        rms1 = np.sqrt(np.mean(seg1 ** 2))
        rms2 = np.sqrt(np.mean(seg2 ** 2))
        if rms1 < energy_threshold or rms2 < energy_threshold:
            continue

        seg1_norm = (seg1 - np.mean(seg1)) / np.std(seg1)
        seg2_norm = (seg2 - np.mean(seg2)) / np.std(seg2)

        corr = correlate(seg1_norm, seg2_norm, mode="valid")
        corr /= len(seg1_norm)
        sim = float(np.max(corr))

        if sim > similarity_threshold:
            time_start = i / sample_rate
            time_end = (i + 2 * window_samples) / sample_rate
            repeated.append((round(time_start, 2), round(time_end, 2)))

    return repeated


# ---------------------------------------------------------------------------
# Sustained stretching detection
# ---------------------------------------------------------------------------

def detect_sustained_stretching(
    audio: np.ndarray,
    sample_rate: int,
    min_sustained_duration: float = 1.5,
    energy_threshold: float = 0.02,
    variation_threshold: float = 0.1977,
) -> tuple[bool, dict]:
    """Detect stretched phonemes via sliding RMS with low coefficient of variation."""
    window_size = int(0.05 * sample_rate)
    hop_size = window_size // 2

    rms_values = []
    for i in range(0, len(audio) - window_size, hop_size):
        rms = np.sqrt(np.mean(audio[i : i + window_size] ** 2))
        rms_values.append(rms)
    rms_values = np.array(rms_values)

    if len(rms_values) < 20:
        return False, {"info": "Audio too short for stretching analysis"}

    is_high_energy = rms_values > energy_threshold
    max_sustained_duration = 0.0
    max_sustained_variation = 0.0
    current_stretch: list[float] = []
    current_stretch_start_idx = 0
    sustained_regions: list[dict] = []

    def _check_stretch():
        nonlocal max_sustained_duration, max_sustained_variation
        if len(current_stretch) < 3:
            return
        duration_seconds = (len(current_stretch) * hop_size) / sample_rate
        mean_e = float(np.mean(current_stretch))
        std_e = float(np.std(current_stretch))
        cv = std_e / mean_e if mean_e > 0 else 0
        if duration_seconds > min_sustained_duration and cv < variation_threshold:
            start_time = (current_stretch_start_idx * hop_size) / sample_rate
            end_time = start_time + duration_seconds
            sustained_regions.append({
                "start_time": round(start_time, 2),
                "end_time": round(end_time, 2),
                "duration": round(duration_seconds, 2),
                "cv": round(cv, 3),
                "mean_energy": round(mean_e, 4),
            })
            if duration_seconds > max_sustained_duration:
                max_sustained_duration = duration_seconds
                max_sustained_variation = cv

    for i, high_energy in enumerate(is_high_energy):
        if high_energy:
            if len(current_stretch) == 0:
                current_stretch_start_idx = i
            current_stretch.append(float(rms_values[i]))
        else:
            _check_stretch()
            current_stretch = []

    _check_stretch()

    return len(sustained_regions) > 0, {
        "has_sustained_stretching": len(sustained_regions) > 0,
        "sustained_regions_count": len(sustained_regions),
        "max_sustained_duration": round(max_sustained_duration, 2),
        "max_sustained_variation": round(max_sustained_variation, 3),
        "sustained_regions": sustained_regions,
    }


# ---------------------------------------------------------------------------
# Monotonic pitch detection
# ---------------------------------------------------------------------------

def detect_monotonic_audio(
    audio: np.ndarray,
    sample_rate: int,
    min_pitch_variance: float = 30.0,
) -> tuple[bool, float]:
    """Detect flat/robot-like pitch via spectrogram dominant-frequency variance."""
    try:
        f, _, sxx = spectrogram(audio, sample_rate, nperseg=1024)
        dominant_freq = f[np.argmax(sxx, axis=0)]
        pitch_variance = float(np.var(dominant_freq))
        return pitch_variance < min_pitch_variance, round(pitch_variance, 2)
    except Exception as e:
        logger.warning("Error in monotonic audio detection: %s", e)
        return False, 0.0


# ---------------------------------------------------------------------------
# Duration outlier detection (text-conditioned)
# ---------------------------------------------------------------------------

def _estimate_punctuation_pause(text: str) -> tuple[float, dict]:
    """Estimate extra seconds of natural silence introduced by punctuation.

    TTS models insert audible pauses at commas, periods, ellipses, etc.
    If we don't account for these, texts heavy in punctuation get flagged
    as duration outliers even though the audio is perfectly normal.

    Returns (extra_seconds, breakdown_dict).
    """
    SECONDS_PER_ELLIPSIS = 0.7
    SECONDS_PER_PERIOD = 0.5
    SECONDS_PER_COMMA = 0.3
    SECONDS_PER_DASH = 0.2
    SECONDS_PER_COLON_SEMI = 0.3

    ellipsis_count = text.count("...") + text.count("\u2026")
    cleaned = text.replace("...", "").replace("\u2026", "")

    period_count = max(0, cleaned.count(".") - 1)
    exclam_count = max(0, cleaned.count("!") - 1)
    question_count = max(0, cleaned.count("?") - 1)
    sentence_end_count = period_count + exclam_count + question_count

    comma_count = cleaned.count(",")

    dash_count = cleaned.count("\u2014") + cleaned.count("\u2013")
    dash_count += len(re.findall(r'(?<!\w)--(?!\w)', cleaned))

    colon_semi_count = cleaned.count(":") + cleaned.count(";")

    extra = (
        ellipsis_count * SECONDS_PER_ELLIPSIS
        + sentence_end_count * SECONDS_PER_PERIOD
        + comma_count * SECONDS_PER_COMMA
        + dash_count * SECONDS_PER_DASH
        + colon_semi_count * SECONDS_PER_COLON_SEMI
    )

    breakdown = {
        "ellipsis": ellipsis_count,
        "sentence_ends": sentence_end_count,
        "commas": comma_count,
        "dashes": dash_count,
        "colons_semicolons": colon_semi_count,
        "total_extra_seconds": round(extra, 2),
    }
    return extra, breakdown


def is_audio_duration_outlier(text: str, duration_seconds: float) -> tuple[bool, dict]:
    """
    Check if audio duration is unreasonable for the given text length.
    Multi-tier detection adapted from Orpheus-TTS-FastAPI, with added
    punctuation-pause allowance to prevent false positives on texts
    that contain commas, periods, ellipses, etc.
    """
    word_count = normalize_and_count_words(text)
    if word_count == 0:
        return False, {"word_count": 0, "skipped": True}

    punctuation_extra, punct_breakdown = _estimate_punctuation_pause(text)

    MIN_WORDS_PER_SECOND = 2.0
    MAX_WORDS_PER_SECOND = 4.5
    EXPECTED_WORDS_PER_SECOND = 3.0

    min_expected_duration = word_count / MAX_WORDS_PER_SECOND
    max_expected_duration = word_count / MIN_WORDS_PER_SECOND
    max_expected_duration_absolute = max_expected_duration
    expected_duration = word_count / EXPECTED_WORDS_PER_SECOND

    max_expected_duration_relative: float | None = None

    if word_count <= 20:
        max_expected_duration_final = max_expected_duration_absolute
        detection_method = "absolute"
    elif word_count <= 60:
        max_deviation = 35
        max_expected_duration_relative = expected_duration * (1 + max_deviation / 100)
        max_expected_duration_final = min(max_expected_duration_absolute, max_expected_duration_relative)
        detection_method = "absolute" if max_expected_duration_absolute < max_expected_duration_relative else "relative"
    elif word_count <= 100:
        max_deviation = 22
        max_expected_duration_relative = expected_duration * (1 + max_deviation / 100)
        max_expected_duration_final = min(max_expected_duration_absolute, max_expected_duration_relative)
        detection_method = "absolute" if max_expected_duration_absolute < max_expected_duration_relative else "relative"
    else:
        max_deviation = 17
        max_expected_duration_relative = expected_duration * (1 + max_deviation / 100)
        max_expected_duration_final = min(max_expected_duration_absolute, max_expected_duration_relative)
        detection_method = "absolute" if max_expected_duration_absolute < max_expected_duration_relative else "relative"

    if word_count <= 20:
        grace = 1.5
    elif word_count <= 100:
        grace = 2.5
    else:
        grace = 0.0

    adjusted_threshold = (max_expected_duration_final + punctuation_extra + grace) * 1.15
    is_outlier = duration_seconds > adjusted_threshold

    words_per_second = word_count / duration_seconds if duration_seconds > 0 else 0
    deviation_from_expected = (
        ((duration_seconds - expected_duration) / expected_duration * 100) if expected_duration > 0 else 0
    )

    metrics = {
        "word_count": word_count,
        "duration_seconds": round(duration_seconds, 2),
        "words_per_second": round(words_per_second, 2),
        "min_expected_duration": round(min_expected_duration, 2),
        "max_expected_duration": round(adjusted_threshold, 2),
        "expected_duration_baseline": round(expected_duration, 2),
        "detection_method": detection_method,
        "grace_buffer_seconds": grace,
        "punctuation_extra_seconds": round(punctuation_extra, 2),
        "punctuation_breakdown": punct_breakdown,
        "is_duration_outlier": is_outlier,
        "deviation_from_expected_percent": round(deviation_from_expected, 2),
    }

    if is_outlier:
        punct_note = f", +{punctuation_extra:.1f}s punct" if punctuation_extra > 0 else ""
        logger.warning(
            "Audio duration outlier (%s): %.2fs for %d words "
            "(expected ~%.2fs, max %.2fs%s, actual %.2f wps)",
            detection_method, duration_seconds, word_count,
            expected_duration, adjusted_threshold, punct_note, words_per_second,
        )

    return is_outlier, metrics


# ---------------------------------------------------------------------------
# Combined quality analysis on raw PCM
# ---------------------------------------------------------------------------

def analyze_audio_quality(
    audio_array: np.ndarray,
    sample_rate: int = 24000,
) -> tuple[bool, dict]:
    """
    Run all PCM-level quality checks.
    Expects a float32 array normalised to [-1, 1].
    """
    if len(audio_array) == 0:
        return True, {"error": "Empty audio"}

    metrics: dict = {}
    has_issues = False

    # Basic stats
    stats = compute_basic_stats(audio_array)
    metrics["stats"] = stats

    if stats["silence_percent"] > 75.0:
        has_issues = True
        logger.warning("Excessive silence: %.1f%%", stats["silence_percent"])

    if stats["clipped_percent"] > 1.0:
        has_issues = True
        logger.warning("Audio clipping: %.1f%%", stats["clipped_percent"])

    if stats["rms_energy"] < 0.01:
        has_issues = True
        logger.warning("Very low audio energy: %.4f", stats["rms_energy"])

    # Repeated segments
    repeated_segments = detect_repeated_segments(audio_array, sample_rate)
    has_repetition = len(repeated_segments) >= 2
    metrics["repeated_segments"] = {
        "segments": repeated_segments,
        "count": len(repeated_segments),
        "has_repetition": has_repetition,
    }
    if has_repetition:
        has_issues = True
        logger.warning("Repeated audio segments: %d regions", len(repeated_segments))

    # Sustained stretching
    has_stretching, stretch_metrics = detect_sustained_stretching(audio_array, sample_rate)
    metrics["sustained_stretching"] = stretch_metrics
    if has_stretching:
        has_issues = True
        logger.warning("Sustained stretching: %.2fs", stretch_metrics["max_sustained_duration"])

    # Monotonic pitch
    is_monotonic, pitch_variance = detect_monotonic_audio(audio_array, sample_rate)
    metrics["monotonic"] = {"is_monotonic": is_monotonic, "pitch_variance": pitch_variance}
    if is_monotonic:
        has_issues = True
        logger.warning("Monotonic audio (pitch variance: %.1f)", pitch_variance)

    metrics["has_quality_issues"] = has_issues
    metrics["duration_seconds"] = len(audio_array) / sample_rate
    return has_issues, metrics


# ---------------------------------------------------------------------------
# WAV bytes helpers
# ---------------------------------------------------------------------------

def _pcm_and_sr_from_wav_bytes(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Extract float32 PCM array and sample rate from WAV file bytes."""
    buf = io.BytesIO(wav_bytes)
    with wave.open(buf, "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sample_width == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    if n_channels > 1:
        pcm = pcm.reshape(-1, n_channels).mean(axis=1)

    return pcm, sr


def wav_duration_seconds(wav_bytes: bytes) -> float:
    """Return the duration in seconds of WAV file bytes (header-only read)."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        framerate = wf.getframerate()
        if framerate <= 0:
            return 0.0
        return wf.getnframes() / float(framerate)


# ---------------------------------------------------------------------------
# Top-level validation entry point
# ---------------------------------------------------------------------------

def validate_wav_audio(
    wav_bytes: bytes,
    text: str,
    skip_short_text_words: int = 3,
) -> tuple[bool, dict]:
    """
    Validate WAV audio bytes against quality checks and duration expectations.

    Args:
        wav_bytes: Complete WAV file bytes (with header).
        text: The original text that was synthesised.
        skip_short_text_words: Skip quality checks for texts with this many
            words or fewer (short utterances naturally have high silence ratios).

    Returns:
        (is_ok, details) where is_ok is True when audio passes all checks.
    """
    if not ENABLE_AUDIO_QUALITY_CHECK:
        return True, {"skipped": "ENABLE_AUDIO_QUALITY_CHECK is false"}

    if not wav_bytes or len(wav_bytes) < 44:
        return False, {"error": "Empty or invalid WAV data"}

    try:
        pcm, sr = _pcm_and_sr_from_wav_bytes(wav_bytes)
    except Exception as e:
        return False, {"error": f"Failed to parse WAV: {e}"}

    if len(pcm) == 0:
        return False, {"error": "WAV contains no audio samples"}

    details: dict = {}
    is_ok = True

    # Duration outlier check (always runs)
    duration_seconds = len(pcm) / sr
    is_outlier, duration_metrics = is_audio_duration_outlier(text, duration_seconds)
    details["duration"] = duration_metrics
    if is_outlier:
        is_ok = False

    # PCM quality checks (skip for very short texts)
    word_count = normalize_and_count_words(text)
    if word_count <= skip_short_text_words:
        details["quality"] = {"skipped": f"text too short ({word_count} words)"}
    else:
        has_issues, quality_metrics = analyze_audio_quality(pcm, sr)
        details["quality"] = quality_metrics
        if has_issues:
            is_ok = False

    return is_ok, details


# ---------------------------------------------------------------------------
# Debug: save failed audio with metadata
# ---------------------------------------------------------------------------

def save_failed_audio_debug(
    wav_bytes: bytes,
    text: str,
    issues: dict,
    part_index: int | None = None,
    attempt: int = 0,
    extra_meta: dict | None = None,
) -> str:
    """Save problematic audio + metadata JSON for later threshold tuning.
    Returns the directory path, or empty string if debug is disabled."""
    if not ENABLE_AUDIO_QUALITY_DEBUG:
        return ""

    try:
        os.makedirs(AUDIO_QUALITY_DEBUG_DIR, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        part_tag = f"_part{part_index}" if part_index is not None else ""
        dir_name = f"quality_fail{part_tag}_attempt{attempt}_{timestamp}"
        debug_dir = os.path.join(AUDIO_QUALITY_DEBUG_DIR, dir_name)
        os.makedirs(debug_dir, exist_ok=True)

        audio_path = os.path.join(debug_dir, "audio.wav")
        with open(audio_path, "wb") as f:
            f.write(wav_bytes)

        meta = {
            "timestamp": timestamp,
            "text": text,
            "word_count": normalize_and_count_words(text),
            "attempt": attempt,
            "part_index": part_index,
            "issues": _make_json_safe(issues),
        }
        if extra_meta:
            meta["extra"] = _make_json_safe(extra_meta)

        meta_path = os.path.join(debug_dir, "metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        logger.info("Saved debug audio to %s", debug_dir)
        return debug_dir
    except Exception as e:
        logger.error("Failed to save debug audio: %s", e)
        return ""
    
def save_passed_audio_debug(
    wav_bytes: bytes,
    text: str,
    issues: dict,
    part_index: int | None = None,
    attempt: int = 0,
    extra_meta: dict | None = None,
) -> str:
    """Save passed audio + metadata JSON for later threshold tuning.
    Returns the directory path, or empty string if debug is disabled."""
    if not ENABLE_AUDIO_QUALITY_DEBUG:
        return ""

    try:
        os.makedirs(AUDIO_QUALITY_DEBUG_DIR, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        part_tag = f"_part{part_index}" if part_index is not None else ""
        dir_name = f"quality_pass{part_tag}_attempt{attempt}_{timestamp}"
        debug_dir = os.path.join(AUDIO_QUALITY_DEBUG_DIR, dir_name)
        os.makedirs(debug_dir, exist_ok=True)

        audio_path = os.path.join(debug_dir, "audio.wav")
        with open(audio_path, "wb") as f:
            f.write(wav_bytes)

        meta = {
            "timestamp": timestamp,
            "text": text,
            "word_count": normalize_and_count_words(text),
            "attempt": attempt,
            "part_index": part_index,
            "issues": _make_json_safe(issues),
        }
        if extra_meta:
            meta["extra"] = _make_json_safe(extra_meta)

        meta_path = os.path.join(debug_dir, "metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        logger.info("Saved debug audio to %s", debug_dir)
        return debug_dir
    except Exception as e:
        logger.error("Failed to save debug audio: %s", e)
        return ""


def _make_json_safe(obj):
    """Convert numpy types and other non-serialisable objects for JSON."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_json_safe(i) for i in obj]
    return obj
