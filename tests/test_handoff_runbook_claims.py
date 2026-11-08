"""
Offline guard for the two claims in the WP-B runbook that the GPU run consumes verbatim.

No GPU and no LLM call: this reads docs/prerelease_productionize_implementation_handoff.md
and runs the shell filter its step 0 records, so a future edit to that block cannot quietly
break what the run depends on. It exists because the runbook is executed by hand on the
maintainer's box and read back by agent sessions that cannot open .env at all (the sandbox
denies **/.env), so step 0's snapshot is the only .env evidence any later session gets.

Run from the repo root:  .venv/bin/python tests/test_handoff_runbook_claims.py

Cases:
  1. Step 0's redaction keeps the knobs   - the credential filter must withhold names that
     the render's provenance needs          ARE credentials and must not withhold names that
                                           merely contain a credential word: the provenance
                                           bundle the baseline render has to record (plan 6.7)
                                           includes QWEN3_TTS_MAX_NEW_TOKENS, which is a count.
  2. Step 0's grep selects every knob the  - the engine choice (TTS_MODEL), the deploy profile,
     runbook reads off the snapshot          the memory fractions and both concurrency caps are
                                           decided only by this file, so a prefix list that
                                           stops matching one of them leaves the run blind.
  3. The boot steps say the venv must be    - scripts/serve_qwen3_tts.py ends in os.execvp("vllm",
     on PATH                                ...), so .venv/bin/python boots only if .venv/bin is on
                                           PATH; the block runs on the maintainer's box by hand and
                                           the wrapper's own error message blames the install.
  4. Each cycle record's reviewed range    - a record's range is the next cycle's only map of what is
     resolves and equals git                already reviewed; a named range that denotes a different
                                           commit set sends the next cycle to re-review or to skip.

The filter is taken from the document, not restated here: a guard that carried its own copy
would keep passing after the runbook's own line changed.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HANDOFF = REPO_ROOT / "docs" / "prerelease_productionize_implementation_handoff.md"
SERVE_WRAPPER = REPO_ROOT / "scripts" / "serve_qwen3_tts.py"

# Names whose last component is a credential: the value must never reach the log dir.
CREDENTIAL_NAMES = ["LLM_API_KEY", "QWEN3_TTS_BEARER_TOKEN", "SOME_SECRET", "MY_PASSWORD"]

# Names the run or its provenance needs in clear: each one ends in a unit or an object, not
# in the credential word, so sharing a substring with one (TOKENS, KEYS) must not redact it.
PLAIN_NAMES = [
    ("QWEN3_TTS_MAX_NEW_TOKENS", "4096"),
    ("TTS_MODEL", "qwen3-tts"),
    ("QWEN3_TTS_MAX_NUM_SEQS_STAGE0", "64"),
    ("QWEN3_TTS_GPU_MEMORY_UTIL_STAGE0", "0.92"),
    ("TTS_MAX_PARALLEL_REQUESTS_BATCH_SIZE", "23"),
]

# Every knob the runbook says it reads out of env_snapshot.txt (item 16's engine choice, the
# profile, the two memory fractions, the two concurrency caps and both server URLs).
KNOBS_THE_RUN_READS = [
    "TTS_MODEL",
    "QWEN3_TTS_DEPLOY_PROFILE",
    "QWEN3_TTS_MAX_NUM_SEQS_STAGE0",
    "QWEN3_TTS_MAX_NUM_SEQS_STAGE1",
    "QWEN3_TTS_GPU_MEMORY_UTIL_STAGE0",
    "QWEN3_TTS_GPU_MEMORY_UTIL_STAGE1",
    "QWEN3_TTS_VOICE_DESIGN_BASE_URL",
    "QWEN3_TTS_CLONE_BASE_URL",
    "QWEN3_TTS_REF_CLIP_CONCURRENCY",
    "TTS_MAX_PARALLEL_REQUESTS_BATCH_SIZE",
    "QWEN3_TTS_INFERENCE_MODE",
]


def _shortstat(shortstat: str, kind: str) -> int:
    """Pull one number out of `git diff --shortstat`'s single line (absent means zero)."""
    match = re.search(rf"(\d+) {kind}", shortstat)
    return int(match.group(1)) if match else 0


def _step0_pipeline() -> str:
    """The grep|sed|tee pipeline the runbook's step 0 tells the user to run."""
    if not HANDOFF.exists():
        raise AssertionError(f"{HANDOFF.relative_to(REPO_ROOT)} is missing")
    text = HANDOFF.read_text(encoding="utf-8")
    marker = "capture the live .env"
    if marker not in text:
        raise AssertionError(
            f"{HANDOFF.relative_to(REPO_ROOT)}: no step-0 'capture the live .env' block, so the "
            "runbook no longer records how the live knobs reach a session that cannot read .env"
        )
    match = re.search(r"grep -E '.*?env_snapshot\.txt", text[text.index(marker):], re.S)
    if match is None:
        raise AssertionError(
            "the step-0 block no longer contains a grep|sed|tee pipeline into env_snapshot.txt"
        )
    return match.group(0)


def _pipeline_parts() -> tuple[str, str]:
    pipeline = _step0_pipeline()
    grep_match = re.search(r"grep -E '([^']+)'", pipeline)
    sed_match = re.search(r"sed -E '([^']+)'", pipeline)
    if grep_match is None or sed_match is None:
        raise AssertionError(
            "could not read both the grep -E pattern and the sed -E program out of step 0"
        )
    return grep_match.group(1), sed_match.group(1)


def case_redaction_keeps_count_knobs() -> None:
    _, sed_program = _pipeline_parts()
    stdin = "".join(
        [f"{name}=sk-not-for-the-log-dir\n" for name in CREDENTIAL_NAMES]
        + [f"{name}={value}\n" for name, value in PLAIN_NAMES]
    )
    proc = subprocess.run(
        ["sed", "-E", sed_program],
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"step 0's sed -E program does not run: {proc.stderr.strip()}")
    out = dict(
        line.split("=", 1) for line in proc.stdout.splitlines() if "=" in line
    )

    leaked = [name for name in CREDENTIAL_NAMES if "<value withheld>" not in out.get(name, "")]
    if leaked:
        raise AssertionError(
            f"step 0 would copy these credential values into ~/tts_bump_logs/: {leaked} - that "
            "snapshot is read back by agent sessions and lives beside the repo's log dir"
        )

    redacted = [name for name, value in PLAIN_NAMES if out.get(name) != value]
    if redacted:
        raise AssertionError(
            f"step 0 withholds non-credential knobs it must keep: {redacted}. Each is a number "
            "or an engine name the render needs, and the baseline's provenance bundle (plan 6.7) "
            "cannot be reconstructed afterwards because no session can open .env."
        )


def case_grep_selects_every_knob_the_run_reads() -> None:
    grep_pattern, _ = _pipeline_parts()
    try:
        compiled = re.compile(grep_pattern)
    except re.error as exc:
        raise AssertionError(f"step 0's grep -E pattern does not compile: {exc}")
    missed = [name for name in KNOBS_THE_RUN_READS if not compiled.match(f"{name}=x")]
    if missed:
        raise AssertionError(
            f"step 0's grep prefix list does not capture {missed}, and the runbook reads those "
            "values off env_snapshot.txt (the engine path, the profile, the KV/memory knobs and "
            "the render's concurrency): a run would report them as absent from .env."
        )


def case_boot_steps_state_the_path_requirement() -> None:
    """The serve wrapper replaces itself with a PATH lookup for `vllm`, so the block's
    .venv/bin/python form only boots if .venv/bin is already on PATH. If the wrapper ever
    execs an absolute path instead, the runbook's note about it is stale and must go."""
    wrapper = SERVE_WRAPPER.read_text(encoding="utf-8")
    if 'os.execvp("vllm"' not in wrapper and "os.execvp('vllm'" not in wrapper:
        return  # wrapper no longer needs a PATH-resolved vllm: the note below is what is stale
    text = HANDOFF.read_text(encoding="utf-8")
    marker = "# 2. boot the VoiceDesign role"
    if marker not in text:
        raise AssertionError("the runbook no longer has the step-2 boot block this guards")
    step2 = text[text.index(marker): text.index(marker) + 1200]
    if not re.search(r"\bPATH\b|activate", step2):
        raise AssertionError(
            "the runbook's step 2 boots with .venv/bin/python but does not say that "
            f"{SERVE_WRAPPER.relative_to(REPO_ROOT)} ends in os.execvp(\"vllm\", ...): without the "
            "venv on PATH the first GPU step dies on 'vllm executable not found on PATH', whose "
            "message points at reinstalling, not at activating"
        )


def case_reviewed_range_claims_resolve_in_git() -> None:
    """A record section that says what it reviewed is the next cycle's only map of what is
    already reviewed, so its range must resolve and its counts must equal git."""
    text = HANDOFF.read_text(encoding="utf-8")
    claims = []
    for line in text.splitlines():
        if line.startswith("**What was reviewed:**"):
            claims.append(("a cycle record's scope claim", line))
        elif re.search(r"`[0-9a-f]{7,40}\.[.][0-9a-f]{7,40}` \(\d+ added / \d+ removed", line):
            claims.append(("an inline range-and-counts claim", line))
    for kind, line in claims:
        counts = re.search(r"\((\d+) added / (\d+) removed", line)
        if counts is None:
            continue  # a scope line that quotes no counts has nothing to check against git
        stated_added, stated_removed = (int(n) for n in counts.groups())
        range_match = re.search(r"`([0-9a-f]{7,40})[.][.]([0-9a-f]{7,40})`", line)
        if range_match is None:
            raise AssertionError(
                f"{kind} quotes counts ({stated_added} added / {stated_removed} removed) with no "
                f"range whose endpoints are both commit shas, so nothing can re-check it: {line[:120]!r}"
            )
        rev_range = f"{range_match.group(1)}..{range_match.group(2)}"
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "diff", "--shortstat", rev_range],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(f"{kind} names {rev_range}, which git cannot resolve: {proc.stderr.strip()}")
        added = _shortstat(proc.stdout, "insertion")
        removed = _shortstat(proc.stdout, "deletion")
        if (added, removed) != (stated_added, stated_removed):
            commit_count = subprocess.run(
                ["git", "-C", str(REPO_ROOT), "rev-list", "--count", rev_range],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
            raise AssertionError(
                f"{kind} says {rev_range} is {stated_added} added / {stated_removed} removed, but "
                f"git measures {added} added / {removed} removed over {commit_count} commits - that "
                "range denotes a different set of commits than the counts were taken from"
            )


CASES = [
    ("step 0 redaction keeps count knobs, withholds credentials", case_redaction_keeps_count_knobs),
    ("step 0 grep captures every knob the runbook reads from it", case_grep_selects_every_knob_the_run_reads),
    ("step 2/5 boot lines state the PATH the wrapper's execvp needs", case_boot_steps_state_the_path_requirement),
    ("every cycle record's reviewed range resolves and matches git", case_reviewed_range_claims_resolve_in_git),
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
    print("All handoff runbook claim cases passed.")


if __name__ == "__main__":
    main()
