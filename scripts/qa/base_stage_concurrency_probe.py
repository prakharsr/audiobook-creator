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

---

Base-stage (voice-clone) concurrency A/B probe.

Renders a fixed 8-line / 8-character set from the CURRENT reference clips, at a
caller-specified client-side concurrency, and writes one wav per line plus a manifest
with F0 medians. The eight lines are held verbatim in PROBE_LINES: each entry is a real
book line, copied out of speaker_attributed_book.jsonl at the first short occurrence of
its speaker when the probe was written. The script reads no jsonl of its own - the only
book-stage file it opens is reference_clips/mapping.json - so the lines do not move when
the attribution stage is re-run.

The call path mirrors the production audiobook multi-voice branch
exactly (generate_audiobook.py -> generate_audio_qwen3tts_clone_with_retry
with the same settings, same mapping.json ref-clip loading, same
quality-gate retries). The ONLY thing varied is the asyncio.Semaphore
width - production takes it from TTS_MAX_PARALLEL_REQUESTS_BATCH_SIZE.

The probe was written because the Base stage had never been concurrency-tested:
the clip-stage A/B (2026-10-04) showed c=23 flips goyle (top-of-band male) and
fat lady (low female), and the book would run at 23. IT HAS SINCE RUN, on the
same date and with this harness: 8 book lines x 1 draw, clean at c=1 and clean at
c=23 on a server at the full 23.23x KV floor, same F0 ranges, no errors, and the
maintainer's by-ear judgement was "sounds same as above" — which is why the
render's concurrency was not reduced. Its own limit, stated here so a green run
is not over-read: 8 lines is a small sample, and a small clean sample cannot
exclude a per-line flip rate low enough to miss 8 lines. No rate or line count
is quoted here for that limit: the clip stage's flip count and this book's
line count are dated readings held only in the untracked TTS stack handoff —
the clip-stage count is characters flipped out of the set it ran, not a rate
per speaker, and the line count moves whenever the attribution is re-run —
so arguing the limit with those figures would make this file's claim depend
on a record that ages. The backstop is the whole-book listen, aimed at the band
edges — the top-of-band boys and the low females — and a flipped line is
identifiable and re-renderable on its own.

Usage (Base server must be up: ./scripts/serve_qwen3_tts.sh base):
  .venv/bin/python scripts/qa/base_stage_concurrency_probe.py --concurrency 1
  .venv/bin/python scripts/qa/base_stage_concurrency_probe.py --concurrency 23

Judgement is by-ear (ground truth; the boy/girl bands overlap); the F0
medians in the manifest are advisory only.
"""

import argparse
import asyncio
import base64
import hashlib
import json
import os
import time
import wave
import io

import httpx
import sys

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "qa"))

from dotenv import load_dotenv

load_dotenv(os.path.join(REPO_ROOT, ".env"))

from utils.llm_settings import (
    QWEN3_TTS_CLONE_BASE_URL,
    QWEN3_TTS_CLONE_API_KEY,
    QWEN3_TTS_CLONE_MODEL_NAME,
    QWEN3_TTS_LANGUAGE,
    QWEN3_TTS_MAX_NEW_TOKENS,
    TTS_TIMEOUT,
)
from utils.llm_utils import generate_audio_qwen3tts_clone_with_retry
from voice_design_ab_test import f0_median_hz

REF_MAPPING_PATH = "reference_clips/mapping.json"
OUT_ROOT = "base_stage_probe"

# Fixed probe case set (test data, not production logic): the two
# clip-stage flip cases that have book lines (fat lady) plus
# top-of-band boys (dudley, george, ronald), two girls (hermione,
# ginny), and two low-pitch controls (dumbledore, mcgonagall).
# goyle is intentionally absent: he has ZERO lines in the book
# (51/63 speakers are present), so the Base stage never renders him.
PROBE_LINES = {
    "dudley dursley": "So I'll have thirty . . . thirty . . .",
    "george weasley": "Hang on, I think I remember him saying something about it,",
    "ronald weasley": "Oh-well, I thought it might be one of Fred and George's jokes,",
    "hermione granger": "Has anyone seen a toad? Neville's lost one,",
    "ginny weasley": "There he is, Mom, there he is, look!",
    "fat lady": "Where on earth have you all been?",
    "albus dumbledore": "My dear Professor, I've never seen a cat sit so stiffly.",
    "minerva mcgonagall": "As I say, even if You-Know-Who has gone-",
}


def load_ref_clips() -> dict:
    """Same loading as generate_audiobook.load_reference_clips for character clips."""
    with open(REF_MAPPING_PATH, encoding="utf-8") as f:
        mapping = json.load(f)
    clips = {}
    for name, meta in mapping.items():
        path = meta["clip_path"]
        with open(path, "rb") as f:
            clips[name] = {
                "base64": f"data:audio/wav;base64,{base64.b64encode(f.read()).decode()}",
                "ref_text": meta["ref_text"],
                "clip_path": path,
            }
    return clips


def wav_duration_s(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        return wf.getnframes() / wf.getframerate()


async def render_line(httpx_client, semaphore, char, text, ref_clip, out_dir):
    async with semaphore:
        t0 = time.time()
        record = {
            "character": char,
            "text": text,
            "ref_clip": ref_clip["clip_path"],
            "file": None,
            "sha256": None,
            "duration_s": None,
            "f0_median_hz": None,
            "wall_s": None,
            "error": None,
        }
        try:
            audio = await generate_audio_qwen3tts_clone_with_retry(
                httpx_client,
                QWEN3_TTS_CLONE_BASE_URL,
                QWEN3_TTS_CLONE_API_KEY,
                QWEN3_TTS_CLONE_MODEL_NAME,
                text,
                ref_clip["base64"],
                ref_clip["ref_text"],
                language=QWEN3_TTS_LANGUAGE,
                max_new_tokens=QWEN3_TTS_MAX_NEW_TOKENS,
            )
            fname = f"{char.replace(' ', '_')}.wav"
            fpath = os.path.join(out_dir, fname)
            with open(fpath, "wb") as f:
                f.write(audio)
            record.update(
                file=fpath,
                sha256=hashlib.sha256(audio).hexdigest(),
                duration_s=round(wav_duration_s(audio), 2),
                f0_median_hz=f0_median_hz(audio),
            )
            print(
                f"  done {char:22s} f0={record['f0_median_hz']} Hz  "
                f"wall={time.time() - t0:.1f}s"
            )
        except Exception as e:
            record["error"] = str(e)
            print(f"  FAIL {char:22s} {e}")
        record["wall_s"] = round(time.time() - t0, 2)
        return record


async def run(concurrency: int) -> None:
    run_id = time.strftime("%Y%m%d-%H%M%SZ", time.gmtime())
    out_dir = os.path.join(OUT_ROOT, f"{run_id}_c{concurrency}")
    os.makedirs(out_dir, exist_ok=True)

    clips = load_ref_clips()
    missing = [c for c in PROBE_LINES if c not in clips]
    if missing:
        raise SystemExit(f"missing reference clips for: {missing}")

    started = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
    print(
        f"Base-stage concurrency probe: {len(PROBE_LINES)} lines, "
        f"concurrency={concurrency}, endpoint={QWEN3_TTS_CLONE_BASE_URL}, "
        f"model={QWEN3_TTS_CLONE_MODEL_NAME}"
    )
    print(f"Out dir: {out_dir}\n")

    semaphore = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=TTS_TIMEOUT) as client:
        records = await asyncio.gather(
            *(
                render_line(client, semaphore, char, text, clips[char], out_dir)
                for char, text in PROBE_LINES.items()
            )
        )

    ended = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
    manifest = {
        "run_id": run_id,
        "started": started,
        "ended": ended,
        "concurrency": concurrency,
        "endpoint": QWEN3_TTS_CLONE_BASE_URL,
        "model": QWEN3_TTS_CLONE_MODEL_NAME,
        "language": QWEN3_TTS_LANGUAGE,
        "max_new_tokens": QWEN3_TTS_MAX_NEW_TOKENS,
        "ref_mapping": REF_MAPPING_PATH,
        "note": "call path mirrors generate_audiobook.py multi-voice branch; "
        "only the semaphore width varies. F0 advisory; by-ear is ground truth.",
        "lines": list(records),
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    fails = [r for r in records if r["error"]]
    print(f"\n{len(records) - len(fails)}/{len(records)} lines rendered -> {out_dir}")
    if fails:
        print(f"FAILURES: {[(r['character'], r['error'][:120]) for r in fails]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--concurrency", type=int, required=True,
                        help="client-side semaphore width (production: TTS_MAX_PARALLEL_REQUESTS_BATCH_SIZE)")
    args = parser.parse_args()
    asyncio.run(run(args.concurrency))
