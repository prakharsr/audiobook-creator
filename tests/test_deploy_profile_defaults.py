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

Offline guard for the six Qwen3-TTS deploy profiles and the default they resolve to.

No GPU and no LLM call: this parses tts_configs/*.yaml, scripts/serve_qwen3_tts.py
and .env_sample and asserts the four facts the post-bump work depends on. It exists
because the post-bump scrub — the retired pre-release plan's WP-F-after work package —
edited the comment blocks inside those same six files, and nothing else in the repo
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
  5. Each probe profile     - qwen3_tts_dual_gpu_piecewise.yaml differs from
     isolates one           qwen3_tts_dual_gpu.yaml ONLY by stage 0's cudagraph_mode,
     variable               and qwen3_tts_dual_gpu_piecewise_nogpg.yaml differs from
                              qwen3_tts_dual_gpu_piecewise.yaml ONLY by
                              code_predictor_prefix_graphs. Everything else each probe
                              inherits is part of what makes its readout mean one thing:
                              the base profiles' codec_streaming, for instance, is
                              inherited unchanged, and deleting that inherited line
                              changes nothing at run time (no pairing this repo records
                              reads the key out of deploy config) while turning the probe
                              into a two-variable comparison and erasing the shape the
                              2026-09-22 runs were recorded with. A second difference, or
                              a probe that no longer differs in its own variable at all,
                              is a problem.

Case 3 is a deliberate tripwire, not a preference: if it starts failing because
codec_streaming was deleted, decide on purpose whether to retire the nostream
profile or to move the no-stream switch to a lever that is actually read - the
emit-side full_utterance_decode (carried in additional information, no declared
API field) or async_chunk: false on both stages; both are read at 0.32.0. The
per-request non_streaming_mode field is NOT that lever: the package's own
stage-input processor comments that it is Qwen3-TTS prompt-construction mode
only - a source comment, nothing warns at boot. Do not just widen the assertion.

Cases 4 and 5 also test their rules on synthetic documents, so the rules are
covered even where the shipped files cannot show them. Case 4 does not look at platform-level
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
DUAL_GPU_PIECEWISE = TTS_CONFIGS / "qwen3_tts_dual_gpu_piecewise.yaml"
DUAL_GPU_PIECEWISE_NOGPG = TTS_CONFIGS / "qwen3_tts_dual_gpu_piecewise_nogpg.yaml"
# The one leaf the piecewise probe exists to move. Everything else it inherits from the profile it
# was forked from, including `codec_streaming`, is part of what makes its readout mean one thing.
PIECEWISE_VARIABLE = "stages[0].compilation_config.cudagraph_mode"
CODEC_STREAMING = "connectors.connector_of_shared_memory.extra.codec_streaming"
PREFIX_GRAPHS_VARIABLE = (
    "connectors.connector_of_shared_memory.extra.code_predictor_prefix_graphs")
# (probe profile, the profile it was forked from, the one leaf the probe moves, and the value the
# probe was built to put there). Every inherited leaf is part of the comparison, which is why a
# silent deletion of one of them is a finding: nothing at run time changes when a key no pairing
# reads goes missing, and the probe quietly stops measuring one thing.
#
# The value is carried here and asserted, not left to the difference check: `dual_gpu` states no
# `cudagraph_mode` at all and runs the O2 default, so a probe that wrote `FULL_AND_PIECEWISE` into
# that key would differ from its base, pass a difference-only check, and be the base profile under a
# probe's name - the readout the probe exists to avoid (measured 2026-11-27 on a doctored copy).
PROBE_PROFILES = (
    (DUAL_GPU_PIECEWISE, DUAL_GPU, PIECEWISE_VARIABLE, "PIECEWISE"),
    (DUAL_GPU_PIECEWISE_NOGPG, DUAL_GPU_PIECEWISE, PREFIX_GRAPHS_VARIABLE, False),
)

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


def _differing_leaves(a: dict, b: dict) -> list[str]:
    """Leaf paths where two flattened profiles disagree, counting a key present on one side only."""
    return sorted(
        path for path in set(a) | set(b) if a.get(path, "<missing>") != b.get(path, "<missing>")
    )


def _undeclared_differences(base: dict, variant: dict, declared: set[str]) -> list[str]:
    """Every way a probe profile has moved away from the profile it was forked from, except the
    variable or variables it was built to change."""
    return [path for path in _differing_leaves(base, variant) if path not in declared]


def _probe_value_problem(variant: dict, variable: str, expected) -> str | None:
    """Why moving the declared leaf is not enough: a probe is its value, not its difference.

    A probe whose base profile states the leaf nowhere runs the server's default there, so writing
    that default into the probe registers as a difference from the base while leaving the launched
    engine configured exactly as the base would configure it - the probe answers a different
    question than the one its name records. The type test is part of it: YAML `0` compares equal to
    Python `False`, and a probe whose boolean leaf became a number is not measuring the boolean."""
    if variable not in variant:
        return f"{variable} is absent from the probe"
    seen = variant[variable]
    if seen != expected or type(seen) is not type(expected):
        return f"holds {seen!r}, not {expected!r}"
    return None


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
            f"reader who trusts the sample starts {documented!r} while the wrapper "
            f"actually launches {effective!r}, unless they set QWEN3_TTS_DEPLOY_PROFILE "
            f"explicitly"
        )


def case_nostream_profile_still_isolates_something() -> None:
    if not (DUAL_GPU_NOSTREAM.exists() and DUAL_GPU.exists()):
        raise AssertionError("dual_gpu and/or dual_gpu_nostream profile is missing")
    base = _leaf_paths(yaml.safe_load(DUAL_GPU.read_text(encoding="utf-8")))
    nostream = _leaf_paths(yaml.safe_load(DUAL_GPU_NOSTREAM.read_text(encoding="utf-8")))

    differing = _differing_leaves(base, nostream)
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


def case_piecewise_profile_isolates_one_variable() -> None:
    for probe, base_path, variable, expected in PROBE_PROFILES:
        if not (probe.exists() and base_path.exists()):
            raise AssertionError(f"{probe.name} and/or {base_path.name} profile is missing")
        base = _leaf_paths(yaml.safe_load(base_path.read_text(encoding="utf-8")))
        variant = _leaf_paths(yaml.safe_load(probe.read_text(encoding="utf-8")))

        undeclared = _undeclared_differences(base, variant, {variable})
        if undeclared:
            raise AssertionError(
                f"{probe.name} is a single-variable probe - it should move {variable} and inherit "
                f"everything else from {base_path.name} - but it also differs at: {undeclared}. If "
                f"one of those is {CODEC_STREAMING}: nothing at 0.29, at 0.32.0 or at 0.34.0 reads "
                f"that key out of deploy config - a three-version reading dated 2026-11-27 in the "
                f"'What is left' list of docs/prerelease_productionize_implementation_handoff.md, "
                f"which holds the greps it came from - so no run changes when the "
                f"line goes, but the profile stops being a one-variable comparison and the shape "
                f"the 2026-09-22 probes were recorded with disappears. Either restore the line or "
                f"rewrite the profile's header to say what it now isolates.")
        if variable not in _differing_leaves(base, variant):
            raise AssertionError(
                f"{probe.name} no longer differs from {base_path.name} at {variable}, so launching "
                f"it measures the profile it was forked from under a probe's name - decide on "
                f"purpose whether to retire it with the question it was built for.")
        problem = _probe_value_problem(variant, variable, expected)
        if problem:
            raise AssertionError(
                f"{probe.name} moves {variable} away from {base_path.name}, but {problem} - the "
                f"value is what the probe was built to ask about, so launching it answers a "
                f"different question than the one its name records (the base profile states no "
                f"{variable.split('.')[-1]} at all and runs the server's default, so writing that "
                "default into the probe looks like a difference and measures nothing).")

    # The rule on documents the six shipped files cannot show: the probe moves the leaf to the
    # value it was built for, holds its base's effective setting instead, or loses the leaf.
    # Each control names its own variable and tested value, because the rule is type-sensitive and
    # only a boolean can show it. The shipped files hold real booleans wherever a probe needs one, so
    # `_probe_value_problem`'s type test - YAML reads `0` and `false` as equal, and a probe whose
    # boolean leaf became the number `0` would launch an engine configured by a number rather than by
    # the boolean its own name records - fires on none of them, and a control is the only place it can
    # be seen biting.
    value_controls = {
        "moves the leaf to the tested value": (
            PIECEWISE_VARIABLE, "PIECEWISE", {PIECEWISE_VARIABLE: "PIECEWISE"}, None),
        "differs from the base but holds the base's default": (
            PIECEWISE_VARIABLE, "PIECEWISE", {PIECEWISE_VARIABLE: "FULL_AND_PIECEWISE"},
            "holds 'FULL_AND_PIECEWISE', not 'PIECEWISE'"),
        "leaf deleted": (
            PIECEWISE_VARIABLE, "PIECEWISE", {}, f"{PIECEWISE_VARIABLE} is absent from the probe"),
        "boolean leaf written as the number 0": (
            PREFIX_GRAPHS_VARIABLE, False, {PREFIX_GRAPHS_VARIABLE: 0}, "holds 0, not False"),
    }
    for label, (variable, expected, variant, expected_problem) in value_controls.items():
        found = _probe_value_problem(variant, variable, expected)
        if found != expected_problem:
            raise AssertionError(
                f"synthetic control {label!r}: expected {expected_problem!r}, got {found!r}. A rule "
                "that never fires on a doctored document is a rule that will not fire on a real "
                "profile either.")

    # The rule on documents the six shipped files cannot show: one inherited key deleted, one
    # inherited key moved, and the clean single-variable shape that must stay clean.
    base_leaves = {CODEC_STREAMING: True, "stages[0].max_num_seqs": 64}
    controls = {
        "declared variable added, everything else inherited": (
            {**base_leaves, PIECEWISE_VARIABLE: "PIECEWISE"}, []),
        "inherited codec_streaming line deleted": (
            {k: v for k, v in base_leaves.items() if k != CODEC_STREAMING}
            | {PIECEWISE_VARIABLE: "PIECEWISE"}, [CODEC_STREAMING]),
        "inherited value moved as well": (
            {**base_leaves, PIECEWISE_VARIABLE: "PIECEWISE", "stages[0].max_num_seqs": 32},
            ["stages[0].max_num_seqs"]),
    }
    for label, (variant, expected) in controls.items():
        found = _undeclared_differences(base_leaves, variant, {PIECEWISE_VARIABLE})
        if found != expected:
            raise AssertionError(
                f"synthetic control {label!r}: expected undeclared differences {expected}, got "
                f"{found}. A rule that never fires on a doctored document is a rule that will not "
                f"fire on a real profile either.")


CASES = [
    ("all six profiles still pin model_runner: v2", case_runner_pin_survives),
    (".env_sample default == wrapper DEFAULT_PROFILE", case_documented_default_matches_effective),
    ("dual_gpu_nostream isolates codec_streaming only", case_nostream_profile_still_isolates_something),
    ("the runner pin cannot be diluted by a stage or a foreign value", case_pin_cannot_be_diluted),
    ("each probe profile differs from its base by one variable only and holds the tested value",
     case_piecewise_profile_isolates_one_variable),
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
