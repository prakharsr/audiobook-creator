"""
Offline guard for the six Qwen3-TTS deploy profiles and the default they resolve to.

No GPU and no LLM call: this parses tts_configs/*.yaml, scripts/serve_qwen3_tts.py
and .env_sample and asserts the four facts the post-bump work depends on. It exists
because WP-F-after (plan: docs/prerelease-productionize-plan.md, "Post-bump scrub")
edits the comment blocks inside those same six files, and nothing else in the repo
would notice a load-bearing line going with them.

Run from the repo root:  .venv/bin/python tests/test_deploy_profile_defaults.py

Cases:
  1. Runner pin survives   - every profile parses and still pins model_runner: v2,
                              which is the line that keeps an upstream default flip
                              from silently moving us to some other runner. The pin
                              guards a decision, not an upstream impossibility: at the
                              0.32.0 pair installed here the loader takes v1 or v2 and
                              defaults to v1, and it is only the 0.34.0 pair that plan
                              6.10 chose to ship which plan 2g records as removing V1.
                              Before 2026-11-24 this guard pinned v1 (plan 6.6).
  2. Documented default is  - the default profile .env_sample advertises equals the
     the effective default   DEFAULT_PROFILE scripts/serve_qwen3_tts.py actually uses.
  3. no-stream profile is   - qwen3_tts_dual_gpu_nostream.yaml differs from
     still a real variant     qwen3_tts_dual_gpu.yaml ONLY by codec_streaming. Under
                              both the 0.32.0 and the 0.34 stack nothing reads that key
                              from deploy config, so deleting it leaves two byte-
                              equivalent profiles and the nostream variant retires.
  4. The pin cannot be      - the guard reads the effective runner, not only the
     diluted                  document-level line. The deploy loader takes the
                              document value as the default and lets any stage block
                              override it, so a file can keep a document-level v2 while
                              one stage quietly runs the other runner. An absent,
                              foreign or stage-diverging pin is a problem.

Case 3 is a deliberate tripwire, not a preference: if it starts failing because
codec_streaming was deleted, decide on purpose whether to retire the nostream
profile or to move the no-stream switch to a lever that is actually read - the
emit-side full_utterance_decode (carried in additional information, no declared
API field) or async_chunk: false on both stages; both are read at 0.32.0. The
per-request non_streaming_mode field is NOT that lever: the package's own
stage-input processor comments that it is Qwen3-TTS prompt-construction mode
only - a source comment, nothing warns at boot. Do not just widen the assertion.

Case 4 tests the pin rule on synthetic documents, so the rule is covered even
where the shipped files cannot show it. It does not look at platform-level
model_runner overrides, whose section key is spelled by the running platform's
device name rather than by a literal we can read out of the profiles.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
TTS_CONFIGS = REPO_ROOT / "tts_configs"
SERVE_WRAPPER = REPO_ROOT / "scripts" / "serve_qwen3_tts.py"
ENV_SAMPLE = REPO_ROOT / ".env_sample"

DUAL_GPU = TTS_CONFIGS / "qwen3_tts_dual_gpu.yaml"
DUAL_GPU_NOSTREAM = TTS_CONFIGS / "qwen3_tts_dual_gpu_nostream.yaml"

EXPECTED_PIN = "v2"


def _leaf_paths(node, prefix=""):
    """Flatten a parsed YAML document to {dotted.path: scalar} so two files can be
    compared without tripping over dict ordering or nesting depth."""
    if isinstance(node, dict):
        out = {}
        for key, value in node.items():
            out.update(_leaf_paths(value, f"{prefix}.{key}" if prefix else str(key)))
        return out
    if isinstance(node, list):
        out = {}
        for index, value in enumerate(node):
            out.update(_leaf_paths(value, f"{prefix}[{index}]"))
        return out
    return {prefix: node}


def _pin_problems(doc) -> list[str]:
    """Return every way this parsed profile fails to pin the runner to EXPECTED_PIN.

    The loader reads the document-level key as the deploy default and accepts a
    per-stage override, so a stage block can select a different runner for that
    stage while the document line stays as written.
    """
    problems = []
    if doc.get("model_runner") != EXPECTED_PIN:
        problems.append(
            f"document-level model_runner is {doc.get('model_runner')!r}, not "
            f"{EXPECTED_PIN!r}: the document value is the deploy default, so an absent or "
            f"foreign value lets a stage or the loader pick a runner nobody chose"
        )
    for index, stage in enumerate(doc.get("stages") or []):
        stage_runner = stage.get("model_runner") if isinstance(stage, dict) else None
        if isinstance(stage, dict) and "model_runner" in stage and stage_runner != EXPECTED_PIN:
            problems.append(
                f"stages[{index}].model_runner is {stage_runner!r}, not {EXPECTED_PIN!r}: "
                f"that stage boots the other runner while the document line still reads "
                f"{EXPECTED_PIN!r}"
            )
    return problems


def case_runner_pin_survives() -> None:
    profiles = sorted(TTS_CONFIGS.glob("*.yaml"))
    if not profiles:
        raise AssertionError(f"no deploy profiles found in {TTS_CONFIGS}")
    for path in profiles:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise AssertionError(f"{path.name}: top-level YAML is not a mapping")
        for problem in _pin_problems(doc):
            raise AssertionError(f"{path.name}: {problem} (plan 6.6 as pinned, plan 6.10 as decided)")


def case_pin_cannot_be_diluted() -> None:
    """Case 1 reads the shipped files; this reads synthetic documents so the rule
    itself is tested and not just the current state of the six profiles."""
    accepted = {
        "document-level pin, stages silent": (
            {"model_runner": "v2", "stages": [{}, {}]},
            [],
        ),
    }
    rejected = {
        "foreign document value, stage pins v2": (
            {"model_runner": "v3", "stages": [{"model_runner": "v2"}]},
            True,
        ),
        "no document pin, one stage pins v2": (
            {"stages": [{"model_runner": "v2"}, {}]},
            True,
        ),
        "document pins v2, one stage pins v1": (
            {"model_runner": "v2", "stages": [{"model_runner": "v1"}, {}]},
            True,
        ),
    }
    for label, (doc, want_problems) in accepted.items():
        problems = _pin_problems(doc)
        if problems:
            raise AssertionError(f"{label}: valid profile reported as bad: {problems}")
    for label, (doc, _) in rejected.items():
        problems = _pin_problems(doc)
        if not problems:
            raise AssertionError(
                f"{label}: the guard accepted {doc} without a complaint, so the runner "
                f"this deploy actually boots could move while case 1 still passes"
            )


def case_documented_default_matches_effective() -> None:
    wrapper = SERVE_WRAPPER.read_text(encoding="utf-8")
    match = re.search(r'^DEFAULT_PROFILE\s*=\s*["\']([^"\']+)["\']', wrapper, re.M)
    if match is None:
        raise AssertionError(
            f"{SERVE_WRAPPER.relative_to(REPO_ROOT)}: no DEFAULT_PROFILE assignment to read"
        )
    effective = match.group(1)

    sample = ENV_SAMPLE.read_text(encoding="utf-8")
    documented_match = re.search(
        r"^QWEN3_TTS_DEPLOY_PROFILE=.*Default:\s*([^\s(]+)", sample, re.M
    )
    if documented_match is None:
        raise AssertionError(
            f"{ENV_SAMPLE.name}: QWEN3_TTS_DEPLOY_PROFILE does not document a default, "
            f"so a reader cannot tell which profile the app uses"
        )
    documented = documented_match.group(1).rstrip(".")
    if documented != effective:
        raise AssertionError(
            f"{ENV_SAMPLE.name} advertises the default profile as {documented!r} but "
            f"{SERVE_WRAPPER.relative_to(REPO_ROOT)} DEFAULT_PROFILE is {effective!r}: a "
            f"reader who trusts the sample and has one GPU gets {effective!r}, which is "
            f"tuned for two, unless they set QWEN3_TTS_DEPLOY_PROFILE explicitly"
        )


def case_nostream_profile_still_isolates_something() -> None:
    if not (DUAL_GPU_NOSTREAM.exists() and DUAL_GPU.exists()):
        raise AssertionError("dual_gpu and/or dual_gpu_nostream profile is missing")
    base = _leaf_paths(yaml.safe_load(DUAL_GPU.read_text(encoding="utf-8")))
    nostream = _leaf_paths(yaml.safe_load(DUAL_GPU_NOSTREAM.read_text(encoding="utf-8")))

    differing = sorted(
        path
        for path in set(base) | set(nostream)
        if base.get(path, "<missing>") != nostream.get(path, "<missing>")
    )
    if not all(path.rpartition(".")[2] == "codec_streaming" for path in differing):
        raise AssertionError(
            f"{DUAL_GPU_NOSTREAM.name} was meant to isolate codec_streaming alone, but it "
            f"now also differs from {DUAL_GPU.name} at: "
            f"{[p for p in differing if p.rpartition('.')[2] != 'codec_streaming']}"
        )
    if not differing:
        raise AssertionError(
            f"{DUAL_GPU_NOSTREAM.name} is now identical to {DUAL_GPU.name}: the "
            f"codec_streaming deploy key is gone, and neither the 0.32.0 pair installed "
            f"here nor 0.34.0 reads it from deploy config. Decide on purpose whether to "
            f"retire this profile or to drive no-stream from a lever that is read - "
            f"full_utterance_decode on the emit side, or async_chunk: false on both stages. "
            f"Do not reach for non_streaming_mode: it is prompt-construction mode only."
        )


CASES = [
    ("all six profiles still pin model_runner: v2", case_runner_pin_survives),
    (".env_sample default == wrapper DEFAULT_PROFILE", case_documented_default_matches_effective),
    ("dual_gpu_nostream isolates codec_streaming only", case_nostream_profile_still_isolates_something),
    ("the runner pin cannot be diluted by a stage or a foreign value", case_pin_cannot_be_diluted),
]


def main() -> None:
    results = []
    for label, fn in CASES:
        try:
            fn()
            results.append((label, True, ""))
            print(f"  ok    {label}")
        except Exception as exc:  # noqa: BLE001 - report every failure, don't mask it
            results.append((label, False, str(exc)))
            print(f"  FAIL  {label}: {exc}")

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\n{passed}/{len(results)} cases passed")
    if passed != len(results):
        sys.exit(1)
    print("All deploy profile default cases passed.")


if __name__ == "__main__":
    main()
