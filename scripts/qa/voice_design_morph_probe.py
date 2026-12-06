"""
Audiobook Creator - Voice Design batch-morph probe (dev tool, not part of the
production pipeline)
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
Follow-up to voice_design_ab_test.py, which showed that STRICTLY SEQUENTIAL
renders of Dean Thomas (male, child) stay in the male band on the new stack
while the production 400 Hz female render happened in the concurrency-3
ref-clip run. This probe tests the batched-decode path directly:

  - SOLO:  the subject character is rendered alone, N times (server idle, one
    request in flight at a time).
  - BATCH: the same subject is co-scheduled with K distinct other voices in
    one concurrent group (concurrency = 1 + K), N times.
  - POST-SOLO (opt-in, --post-solo N): N more solo renders of the subject
    AFTER the batch rounds. A flip here means the contamination persists into
    sequential requests after a batch (server-state contamination, not just
    within-batch misalignment).

Judgement is BY-EAR first: the batch renders of the subject must sound like
the solo renders (same boy). A gender/timbre drift is a morph. F0 median is
an advisory signal only (the dedalus diggle false positive: F0 flags alone are
not evidence). Byte hashes across phases are NOT a valid comparator: the
per-request seed is not honoured on the batched stage-0 path, so every render is
an independent draw even at an identical seed. That was measured 2026-09-22 on the
then-installed 0.32.0-era pair (upstream TODO #4923); at the pairing recorded in
SERVING_STACK_PINS (scripts/serve_qwen3_tts.py) it has to be re-measured rather
than assumed, because 0.34.0 removed Model Runner V1, draws the per-row uniforms
outside the graph, and force-dispatches the batched MTP step in FULL cudagraphs -
neither the old file:line nor the old "a PIECEWISE profile restores it" reading
transfers to it.

Interpretation (re-read 2026-11-27):
  - subject morphs in the batch -> a NEW leak path. The codes.ref cross-request
    leak (#4373) is in the pinned pairing's source, and the 2026-09/10
    investigation cleared the batch path at c=3 and c=20 under that date's prompt,
    so a morph here is not the finding that investigation closed. The one suspect
    this probe was built to isolate has already been tested and rejected: with
    code_predictor_prefix_graphs off (the nogpg profile, stage 0 still PIECEWISE,
    c=3, 6 rounds + 3 post-solo, run 20260922-105728Z) the morphs persisted
    partially, so prefix graphs are not the sole cause. The model that replaced it,
    the maintainer's own (2026-09-27), is that the voice-design instruction sets the
    DISTANCE FROM THE BOY/GIRL BAND BOUNDARY while concurrency WIDENS THE DRAWS — a
    flip is the two multiplied, not a switch: the same borderline instruction that
    cleared 10 solo draws can flip at a high concurrency, and c=20 under the v7
    template gave zero flips where c=23 flipped both ways. Read a flip here as
    "this instruction sits near a boundary", and check the instruction before
    blaming the server.
  - no morph -> matches the 2026-10-03 and 2026-10-04 readings. It does not clear
    the render: the clip stage ships at c=1 by code lock, while the per-line
    render still runs at the app's batch concurrency, and that exposure is closed
    by the whole-book listen, not by this probe.
Also check the partners' F0 in the manifest: a partner drifting toward the
subject's voice is the same leak in the other direction.

Confound control (one-llm-process-at-a-time): nothing else may hit the TTS
server while this runs. Co-schedule diagnostics are printed per batch round —
if a round is NOT co-scheduled (requests serialized), that round's evidence is
invalid; check server load and re-run.

Usage (repo root, two terminals)
--------------------------------
  ./scripts/serve_qwen3_tts.sh voicedesign
  # P3 (c=3): subject + 2 partners (female child + male adult around the
  # male-child subject — widest timbre spread available in the map)
  .venv/bin/python scripts/qa/voice_design_morph_probe.py
  # P4 (c=6): subject + 5 partners
  .venv/bin/python scripts/qa/voice_design_morph_probe.py \
    --partners "ginny weasley,albus dumbledore,hermione granger,ronald weasley,draco malfoy"

Seed layout (distinct from voice_design_ab_test.py's 101/201 ranges):
  solo subject:   300 + 10*round      batch subject:  310 + 10*round
  batch partner i: 400 + 10*i + round

Output: reference_clips/morph_probe_<char>/<run-UTC>/*.wav + manifest.json —
one subdirectory per run, so probe runs never overwrite each other's wavs or
manifests (per-clip provenance: phase, round, partner set, seed, sha256, F0,
wall time; per-round co-schedule diagnostics; stack versions + effective
deploy config).
"""

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import random
import sys
import time
from datetime import datetime, timezone

import httpx

REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "qa"))

from dotenv import load_dotenv

load_dotenv(os.path.join(REPO_ROOT, ".env"))

from utils.llm_settings import (
    QWEN3_TTS_VOICE_DESIGN_BASE_URL,
    QWEN3_TTS_VOICE_DESIGN_API_KEY,
    QWEN3_TTS_VOICE_DESIGN_MODEL_NAME,
    QWEN3_TTS_LANGUAGE,
    REFERENCE_CLIP_TEXT,
    TTS_TIMEOUT,
)
from utils.audio_quality_analysis import validate_wav_audio, wav_duration_seconds
from voice_design_ab_test import _slug, f0_median_hz, load_control_instruction, render_once

EFFECTIVE_CONFIG_PATH = os.path.join(REPO_ROOT, "tts_configs", ".generated", "voicedesign.yaml")

# c=3 default partners: female child + male adult bracketing the male-child
# subject, so a codes.ref-style leak has distinct timbres to bleed from.
DEFAULT_PARTNERS = "ginny weasley,albus dumbledore"
MAX_ATTEMPTS = 3


def _stack_versions() -> dict:
    """Best-effort stack provenance for the manifest (runs in the user's venv)."""
    out = {}
    for dist in ("vllm", "vllm-omni", "torch"):
        try:
            out[dist] = importlib.metadata.version(dist)
        except Exception:
            out[dist] = None
    return out


def _effective_config() -> dict | None:
    """Embed the effective deploy config the serve wrapper last wrote, so the
    manifest records the actual stage-0 cudagraph/eager posture of the server
    under test (the .generated file is rewritten on every server start)."""
    try:
        with open(EFFECTIVE_CONFIG_PATH, encoding="utf-8") as f:
            return {
                "path": EFFECTIVE_CONFIG_PATH,
                "mtime": datetime.fromtimestamp(os.path.getmtime(EFFECTIVE_CONFIG_PATH),
                                                timezone.utc).isoformat(timespec="seconds"),
                "yaml": f.read(),
            }
    except OSError:
        return None


async def render_slot(client, url, headers, role: str, char_key: str, instruction: str,
                      seed: int, out_dir: str, phase: str, rnd: int) -> dict:
    """One probe render with quality-gated retry (seed re-roll).

    Returns a record dict; _t0/_t1 hold monotonic wall-clock bounds used for
    the per-round co-schedule diagnostic (not persisted).
    """
    record = {
        "role": role,
        "character": char_key,
        "phase": phase,
        "round": rnd,
        "instruction": instruction,
        "seed": seed,
        "attempts": 0,
        "started": None,
        "ended": None,
        "wall_s": None,
        "file": None,
        "sha256": None,
        "duration_s": None,
        "f0_median_hz": None,
        "quality_ok": None,
        "error": None,
    }
    s = seed
    for attempt in range(MAX_ATTEMPTS):
        record["attempts"] = attempt + 1
        record["seed"] = s
        t0 = time.monotonic()
        record["started"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        audio, err = await render_once(client, url, headers, instruction, s)
        t1 = time.monotonic()
        record["ended"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        record["wall_s"] = round(t1 - t0, 2)
        record["_t0"], record["_t1"] = t0, t1
        if audio is None:
            record["error"] = err
            print(f"  [{role} r{rnd} s{s}] attempt {attempt + 1} failed: {err[:160]}")
            # Exponential backoff with jitter before re-rolling the seed.
            await asyncio.sleep(min(8.0, (2.0 ** attempt) * random.uniform(0.5, 1.0)))
            s += 1000
            continue
        ok, details = validate_wav_audio(audio, REFERENCE_CLIP_TEXT)
        if not ok:
            record["error"] = f"quality check failed: {json.dumps(details, default=str)[:300]}"
            print(f"  [{role} r{rnd} s{s}] attempt {attempt + 1} quality-failed: {record['error'][:160]}")
            await asyncio.sleep(min(8.0, (2.0 ** attempt) * random.uniform(0.5, 1.0)))
            s += 1000
            continue
        fname = f"{phase}_r{rnd:02d}_{_slug(char_key)}_s{s}.wav"
        path = os.path.join(out_dir, fname)
        with open(path, "wb") as f:
            f.write(audio)
        record.update({
            "file": path,
            "sha256": hashlib.sha256(audio).hexdigest(),
            "duration_s": round(wav_duration_seconds(audio), 2),
            "f0_median_hz": round(f0_median_hz(audio), 1) if f0_median_hz(audio) else None,
            "quality_ok": True,
            "error": None,
        })
        print(f"  [{role} r{rnd} s{s}] OK  {record['duration_s']}s  F0~{record['f0_median_hz']} Hz  -> {fname}")
        return record
    return record


def batch_round_stats(recs: list[dict]) -> dict:
    """Prove the batch round actually co-scheduled (probe validity gate)."""
    t0 = min(r["_t0"] for r in recs)
    latest_start = max(r["_t0"] for r in recs)
    earliest_end = min(r["_t1"] for r in recs)
    wall = max(r["_t1"] for r in recs) - t0
    return {
        "requests": len(recs),
        "wall_s": round(wall, 2),
        "sum_request_walls_s": round(sum(r["_t1"] - r["_t0"] for r in recs), 2),
        "latest_start_offset_s": round(latest_start - t0, 2),
        "common_overlap_s": round(max(0.0, earliest_end - latest_start), 2),
        "co_scheduled": earliest_end > latest_start,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--char", default="dean thomas",
                        help="subject character in character_gender_map.json (default: dean thomas)")
    parser.add_argument("--partners", default=DEFAULT_PARTNERS,
                        help=f"comma-separated co-scheduled characters (default: {DEFAULT_PARTNERS}; concurrency = 1 + count)")
    parser.add_argument("--rounds", type=int, default=3,
                        help="solo renders AND batch rounds (default 3)")
    parser.add_argument("--post-solo", type=int, default=0,
                        help="extra subject solo renders AFTER the batch rounds — post-batch contamination persistence check (default 0)")
    args = parser.parse_args()

    partners = [p.strip() for p in args.partners.split(",") if p.strip()]
    if args.char.lower() in [p.lower() for p in partners]:
        sys.exit("Error: subject must not also be a partner")
    instructions = {args.char: load_control_instruction(args.char)}
    for p in partners:
        instructions[p] = load_control_instruction(p)
    concurrency = 1 + len(partners)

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
        print(f"Subject: {args.char}   Partners: {partners}   Concurrency: {concurrency}   Rounds: {args.rounds}")
        print(f"Ref text: \"{REFERENCE_CLIP_TEXT}\"")
        print(f"Subject instruction ({len(instructions[args.char])} chars):\n  {instructions[args.char]}\n")
        print("NOTE: nothing else may be hitting this server while the probe runs "
              "(one LLM-driving process at a time).\n")

        # One subdirectory per run — probe artifacts must never be overwritten
        # (the P3/P4 runs of 2026-09-22 were lost because this used a fixed dir).
        run_tag = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
        out_dir = os.path.join(REPO_ROOT, "reference_clips", f"morph_probe_{_slug(args.char)}", run_tag)
        os.makedirs(out_dir, exist_ok=True)
        started = datetime.now(timezone.utc)
        clips: list[dict] = []
        round_stats: list[dict] = []

        # Phase A: SOLO — server idle, strictly one request at a time.
        print(f"PHASE A: SOLO x{args.rounds}")
        for rnd in range(1, args.rounds + 1):
            seed = 300 + 10 * (rnd - 1)
            print(f"[solo {rnd}/{args.rounds}] {args.char} (seed {seed})")
            clips.append(await render_slot(client, url, headers, "subject", args.char,
                                           instructions[args.char], seed, out_dir, "solo", rnd))

        # Phase B: BATCH — subject co-scheduled with all partners, one group per
        # round. Concurrency = len(tasks) by construction (the experiment itself).
        print(f"\nPHASE B: BATCH x{args.rounds} (c={concurrency} per round)")
        for rnd in range(1, args.rounds + 1):
            print(f"[batch {rnd}/{args.rounds}] firing {concurrency} concurrent requests "
                  f"({args.char} + {', '.join(partners)})")
            tasks = [render_slot(client, url, headers, "subject", args.char,
                                 instructions[args.char], 310 + 10 * (rnd - 1), out_dir, "batch", rnd)]
            for i, p in enumerate(partners):
                tasks.append(render_slot(client, url, headers, f"partner:{p}", p,
                                         instructions[p], 400 + 10 * i + (rnd - 1), out_dir, "batch", rnd))
            recs = await asyncio.gather(*tasks)
            stats = batch_round_stats(recs)
            stats.update({"phase": "batch", "round": rnd})
            round_stats.append(stats)
            clips.extend(recs)
            verdict = "CO-SCHEDULED" if stats["co_scheduled"] else "NOT co-scheduled (serialized) - round evidence INVALID"
            print(f"  round {rnd}: wall {stats['wall_s']}s, sum-of-walls {stats['sum_request_walls_s']}s, "
                  f"common overlap {stats['common_overlap_s']}s -> {verdict}")

        # Phase C (opt-in): solo renders AFTER the batches — if they flip, the
        # contaminated state persists in the server into sequential requests.
        if args.post_solo > 0:
            print(f"\nPHASE C: POST-BATCH SOLO x{args.post_solo} (persistence check)")
            for rnd in range(1, args.post_solo + 1):
                seed = 500 + 10 * (rnd - 1)
                print(f"[post-solo {rnd}/{args.post_solo}] {args.char} (seed {seed})")
                clips.append(await render_slot(client, url, headers, "subject", args.char,
                                               instructions[args.char], seed, out_dir, "post_solo", rnd))

    # Strip monotonic internals before persisting.
    for c in clips:
        c.pop("_t0", None)
        c.pop("_t1", None)

    manifest = {
        "run": {
            "started": started.isoformat(timespec="seconds"),
            "ended": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "endpoint": base_url,
            "model": QWEN3_TTS_VOICE_DESIGN_MODEL_NAME,
            "language": QWEN3_TTS_LANGUAGE,
            "ref_text": REFERENCE_CLIP_TEXT,
            "character": args.char,
            "partners": partners,
            "concurrency": concurrency,
            "rounds": args.rounds,
            "stack_versions": _stack_versions(),
            "effective_config": _effective_config(),
            "judgement": ("by-ear is ground truth (batch subject must sound like solo subject); "
                          "F0 median advisory only; cross-phase byte hashes invalid — the seed is "
                          "not honored on the batched stage-0 path, so identical seeds are still "
                          "independent draws (measured 2026-09-22 on the 0.32.0-era pair; "
                          "re-measure at the stack_versions recorded above)"),
        },
        "round_stats": round_stats,
        "clips": clips,
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # Listening guide — subject clips first (the decision), partners as leak-in-reverse check.
    print(f"\n{'=' * 72}\nLISTENING GUIDE  ({out_dir}/)\n{'=' * 72}")
    print("Decision: does every BATCH subject clip sound like the SOLO subject clips\n"
          "(same boy)? Any drift toward a girl's voice / different timbre = morph.\n"
          "If post-solo clips exist: they must sound like the subject too — a flip\n"
          "there = contamination persisted into sequential requests after a batch.\n")
    for c in clips:
        if c["role"] != "subject" or not c["file"]:
            continue
        f0 = f"F0~{c['f0_median_hz']}Hz" if c["f0_median_hz"] else "F0 n/a"
        print(f"  {c['file']}   [{c['phase']} r{c['round']} seed={c['seed']} {f0}]")
    print("\nPartners (check for the reverse-direction leak in the manifest):")
    for c in clips:
        if c["role"].startswith("partner:") and c["file"]:
            f0 = f"F0~{c['f0_median_hz']}Hz" if c["f0_median_hz"] else "F0 n/a"
            print(f"  {c['file']}   [{c['phase']} r{c['round']} seed={c['seed']} {f0}]")
    failed = [c for c in clips if not c["file"]]
    if failed:
        print(f"\n  FAILED ({len(failed)}): " + ", ".join(f"{c['role']} r{c['round']}({(c['error'] or '')[:80]})" for c in failed))
    if any(not rs["co_scheduled"] for rs in round_stats):
        print("\nWARNING: at least one batch round was not co-scheduled — its clips must be\n"
              "excluded from the morph verdict (see round_stats in the manifest).")
    print(f"\nManifest: {manifest_path}")


if __name__ == "__main__":
    asyncio.run(main())
