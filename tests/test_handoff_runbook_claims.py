"""
Offline guard for the nine claims in the WP-B runbook that the GPU run consumes verbatim.

No GPU and no LLM call: this reads docs/prerelease_productionize_implementation_handoff.md,
EXECUTES the two shell filters its step 0 records with the same binaries the block runs on the
box (real `grep -E` and real `sed -E`, not Python's regex engine), checks that BOTH boot steps
say the venv must be on PATH, and re-measures the document's range-and-counts claims against
git. It exists because the runbook is executed by hand on the maintainer's box and read back by
agent sessions that cannot open .env at all (the sandbox denies **/.env), so step 0's snapshot is
the only .env evidence any later session gets.

Run from the repo root:  .venv/bin/python tests/test_handoff_runbook_claims.py

The nine claims (CONTROLS below re-check each guard against a synthetic document that MUST fail
it, so a guard that has lost its bite cannot report ok; where a refusal can itself fire on a legal
document, the control for it hands the guard that document too and requires it to pass, so over-firing
is measured as well as under-firing):
  1. Step 0's redaction keeps the knobs   - the credential filter must withhold names that
     the render's provenance needs          ARE credentials and must not withhold names that
                                           merely contain a credential word: the provenance
                                           bundle the baseline render has to record (plan 6.7)
                                           includes QWEN3_TTS_MAX_NEW_TOKENS, which is a count.
  2. Step 0's grep selects every knob the  - the engine choice (TTS_MODEL), the deploy profile,
     runbook reads off the snapshot          the memory fractions and both concurrency caps are
                                           decided only by this file, so a prefix list that
                                           stops matching one of them leaves the run blind.
  3. Both boot steps say the venv must be  - scripts/serve_qwen3_tts.py ends in os.execvp("vllm",
     on PATH                                ...), so .venv/bin/python boots only if .venv/bin is on
                                           PATH; the wrapper's own error message blames the install,
                                           and that costs a GPU boot either way it goes wrong.
  4. Every sha and range the runbook quotes - a record's range is the next cycle's only map of what is
     has to name a real git object, and the   already reviewed; a range that denotes a different commit
     counts beside it match git. A quoted   set sends the next cycle to re-review or to skip, and a
     prefix or pair is read as a pointer      pointer git cannot resolve cannot be re-measured, so the
                                             next cycle cannot even reach it to correct it.
  5. The redaction fixture is `.env_sample`'s - a hand-written list passed green while inventing
     own names, has teeth, and keeps what      two names this repo never defined and leaving out a
     step 0's comment promises survive         real one, so the filter was tested against names it
                                              never meets and a whole prefix went untested. The
                                              names are now derived, so the identity half is true
                                              by construction: what gives the case bite is the
                                              teeth conditions and the cross-check against the
                                              knobs step 0's own comment promises stay readable.
  6. A commit count quoted at a range with no  - a `..HEAD` range denotes no fixed commit set: cycle
     fixed endpoint must name the sha it was    9 wrote "eleven commits" for a span that was nine at
     measured at. Scope, stated so the next     that record's own endpoint and thirteen two commits
     cycle does not over-trust a green run: a   later. Only a record's own header paragraph is read.
     digit count of any size up to four digits, A control pins the branch boundary inside the count
     or a spelled count up to fifteen, within   pattern - the spelled list stops at fifteen, the digit
     120 chars of a backticked `sha..HEAD`;     branch does not - so a `..HEAD` count above fifteen is
     a bare backticked sha within 200 chars     visible when written in digits and invisible when
     is the anchor; only a record's header      spelled, and the prose is not the only record of that.
     paragraph is read
  7. The runbook states the tally line this    - since the skip sentinel landed the runner prints a
     file really prints, the skip clause        "(N skipped)" clause and still exits 0, while the
     included, and says a skip is not a        runbook quoted only the two-part line: the next cycle
     failure                                    would read a correct skip as a failed run.
  8. The handover section's printed block      - the next session decides from that sentence whether
     counts and fence-line ranges match a       the commands it is about to type are the ones cycle 9
     re-measurement of the document, each       handed over, and two cycles mis-read each other by
     under the rule named beside them           one line per block: a count whose rule is not named
                                                beside it is not a measurement, so the case re-counts
                                                the fences rather than trusting either cycle.
  9. The seed probe's cited range covers  - the newest record's handover paragraph is the text a
     the probe the script runs                  later cycle copies when it re-hands the block over,
                                                and it is also the paragraph that explains why
                                                `--multi default` re-tests nothing about the seed.
                                                Cycle 32 printed three windows for the one probe in
                                                one section (587-609 where it hands the runbook
                                                forward, 603-621 where it corrects itself, 603-622 in
                                                the block it hands over), so the case takes the
                                                extent from the script's probe block, not from any
                                                cycle's memory of it.

The filter is taken from the document, not restated here: a guard that carried its own copy
would keep passing after the runbook's own line changed. So are the two fixture sets (claims 1
and 5): they are built from `.env_sample` - tracked and readable, unlike `.env` - through the
document's own grep, so a knob or credential the repo adds is covered the moment it lands.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HANDOFF = REPO_ROOT / "docs" / "prerelease_productionize_implementation_handoff.md"
SERVE_WRAPPER = REPO_ROOT / "scripts" / "serve_qwen3_tts.py"

ENV_SAMPLE = REPO_ROOT / ".env_sample"

# Step 0's rule: a value is withheld only when the name's last component is a credential word.
CREDENTIAL_NAME_RE = re.compile(r"(?:\A|[A-Z0-9_]+_)(?:KEY|TOKEN|SECRET|PASSWORD)\Z")
# The substring a count knob can share with a credential (MAX_NEW_TOKENS) without being one.
CREDENTIAL_SUBSTRING_RE = re.compile(r"KEY|TOKEN|SECRET|PASSWORD")


def env_sample_definitions() -> dict[str, str]:
    """Every NAME=value that `.env_sample` defines. `.env` is read-denied in this sandbox; the
    sample is tracked, so it is the list of names the block can actually meet."""
    if not ENV_SAMPLE.exists():
        raise AssertionError(
            f"{ENV_SAMPLE.relative_to(REPO_ROOT)} is missing, so no fixture can say what `.env` holds"
        )
    return dict(re.findall(r"(?m)^([A-Z0-9_]+)=(.*)$", ENV_SAMPLE.read_text(encoding="utf-8")))


def fixture_from_env_sample(grep_pattern: str) -> tuple[list[str], list[str]]:
    """(credentials, plain knobs) as step 0's own filter sees them: real grep decides which names
    the snapshot can contain at all, the file's rule decides which of those need withholding."""
    defs = env_sample_definitions()
    kept = {
        line.split("=", 1)[0]
        for line in _run_step0_pipeline(
            grep_pattern, "s/$//", "".join(f"{n}=x\n" for n in defs)
        ).splitlines()
    }
    selected = [n for n in defs if n in kept]
    credentials = [n for n in selected if CREDENTIAL_NAME_RE.match(n)]
    plain = [n for n in selected if n not in credentials]
    return credentials, plain


# The fixture as it was hand-written before 2026-11-09. It passed while naming LLM_API_KEY and
# QWEN3_TTS_BEARER_TOKEN, neither of which `.env_sample` has ever defined, and it omitted
# VOICE_DESIGN_LLM_API_KEY, which `.env_sample` does define and step 0's grep does select. Kept so
# the control below can show that the derived fixture is what makes claim 5 bite.
PREVIOUS_CREDENTIAL_NAMES = [
    "CHARACTER_IDENTIFICATION_LLM_API_KEY",
    "LLM_API_KEY",
    "TTS_API_KEY",
    "QWEN3_TTS_VOICE_DESIGN_API_KEY",
    "QWEN3_TTS_CLONE_API_KEY",
    "QWEN3_TTS_BEARER_TOKEN",
]
PREVIOUS_PLAIN_NAMES = [
    "QWEN3_TTS_MAX_NEW_TOKENS",
    "TTS_MODEL",
    "QWEN3_TTS_MAX_NUM_SEQS_STAGE0",
    "QWEN3_TTS_GPU_MEMORY_UTIL_STAGE0",
    "TTS_MAX_PARALLEL_REQUESTS_BATCH_SIZE",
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

# The filter as step 0 carried it before the 2026-11-09 fix: a credential word ANYWHERE in the
# name withheld the value, which silently swallowed QWEN3_TTS_MAX_NEW_TOKENS. Kept here so the
# guard can show that case 1 actually bites, after the fact and in this file.
PREVIOUS_SED_PROGRAM = (
    r"s/^([A-Za-z0-9_]*(KEY|TOKEN|SECRET|PASSWORD)[A-Za-z0-9_]*)=.*/\1=<value withheld>/"
)

# A prefix list that dropped TTS_ and LLM_ - what case 2 must catch.
NARROWER_GREP_PATTERN = "^(QWEN3_TTS|VOICE_DESIGN_)"

# A runbook in which only step 2 states the PATH requirement: exactly the shape that shipped
# until 2026-11-09, when the step-5 boot inherited it from a sentence inside step 2's comment.
BOOT_FIXTURE_STEP5_UNSTATED = '''
# 2. boot the VoiceDesign role - the venv must be on PATH: the wrapper ends in os.execvp("vllm", ...)
```
.venv/bin/python scripts/serve_qwen3_tts.py voicedesign
```
# 5. stop the VoiceDesign server, boot the base role
```
.venv/bin/python scripts/serve_qwen3_tts.py base
```
'''

# A wrapper that execs an absolute path: then the PATH notes are the stale thing, and the boot case
# has stopped measuring the runbook. The control below insists the runner is told so.
WRAPPER_WITHOUT_EXECVP = 'def serve(argv):\n    os.execv("/opt/vllm/bin/vllm", argv)\n'

BOOT_FIXTURE_BOTH_STATED = '''
# 2. boot the VoiceDesign role - the venv must be on PATH: the wrapper ends in os.execvp("vllm", ...)
```
.venv/bin/python scripts/serve_qwen3_tts.py voicedesign
```
# 5. stop the VoiceDesign server, boot the base role - same venv-on-PATH requirement
```
.venv/bin/python scripts/serve_qwen3_tts.py base
```
'''

# Range and counts split by a line wrap: the document wraps near 100 columns, so a claim must be
# found across the break, not only when both halves happen to land on one line.
RECORD_FIXTURE_WRAPPED = (
    "**What was reviewed:** the handoff commits of `ab1a0be..2df8083`\n"
    " (271 added / 42 removed, one file, no code line)\n"
)

# A record that carries its counts in prose, with no range adjacent to them: nothing here can be
# re-measured, so case 4 has to say so rather than report ok over an empty list.
RECORD_FIXTURE_NO_CHECKABLE_CLAIM = (
    "**What was reviewed:** the handoff commits ab1a0be..2df8083, 271 added and 42 removed\n"
)

RECORD_FIXTURE_WRONG_COUNTS = (
    "**What was reviewed:** the handoff commits of `ab1a0be..2df8083` "
    "(999999 added / 999999 removed, one file)\n"
)

# A count quoted against an endpoint that moves: HEAD is exactly what rotted in cycles 6 and 7.
RECORD_FIXTURE_MOVING_ENDPOINT = (
    "**What was reviewed:** the handoff commits of `ab1a0be..HEAD` "
    "(271 added / 42 removed, one file)\n"
)

# The same rot in the other shape - a commit count instead of an added/removed pair, which case 4's
# "(N added / M removed)" pattern cannot see. This is cycle 9's record verbatim in spirit.
RECORD_FIXTURE_MOVING_COMMIT_COUNT = (
    "**What was reviewed:** the handoff commits of `ab1a0be..HEAD`. The kickoff called that span two\n"
    " commits; it is **eleven** commits, and the range the review step named is the one reviewed.\n"
)

# A moving endpoint with the count still re-measurable, because the sentence names the sha it was
# measured at. Cycle 6's record writes this shape, and the guard must not force it to be rewritten.
RECORD_FIXTURE_MOVING_COUNT_ANCHORED = (
    "**What was reviewed:** the handoff commits of `8d48325..HEAD` - everything landed since cycle 5 cut\n"
    " off at `8d48325`. It was **ten commits** when this sentence was written (at `0118350`).\n"
)

# The same unanchored count either side of the count pattern's branch boundary: `_COUNT_WORD` is
# "\d{1,4}|one|...|fifteen", so the spelled list stops at fifteen and the digit branch does not. The
# docstring used to describe the cap as binding both, which made a record's choice of spelling look
# like a coverage question when it is not: a record writing "16 commits" is policed.
RECORD_FIXTURE_DIGIT_COUNT_ABOVE_FIFTEEN = (
    "**What was reviewed:** the handoff commits of `ab1a0be..HEAD`. That span measures 16 commits\n"
    " at the time of writing, and the range the review step named is the one reviewed.\n"
)
RECORD_FIXTURE_SPELLED_COUNT_ABOVE_FIFTEEN = (
    "**What was reviewed:** the handoff commits of `ab1a0be..HEAD`. That span measures sixteen\n"
    " commits at the time of writing, and the range the review step named is the one reviewed.\n"
)


def _handoff_text() -> str:
    if not HANDOFF.exists():
        raise AssertionError(f"{HANDOFF.relative_to(REPO_ROOT)} is missing")
    return HANDOFF.read_text(encoding="utf-8")


def _shortstat(shortstat: str, kind: str) -> int:
    """Pull one number out of `git diff --shortstat`'s single line (absent means zero)."""
    match = re.search(rf"(\d+) {kind}", shortstat)
    return int(match.group(1)) if match else 0


def step0_filters(text: str) -> tuple[str, str]:
    """The grep -E pattern and the sed -E program step 0 tells the user to run, read out of the doc."""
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
    pipeline = match.group(0)
    grep_match = re.search(r"grep -E '([^']+)'", pipeline)
    sed_match = re.search(r"sed -E '([^']+)'", pipeline)
    if grep_match is None or sed_match is None:
        raise AssertionError(
            "could not read both the grep -E pattern and the sed -E program out of step 0"
        )
    return grep_match.group(1), sed_match.group(1)


def _run_step0_pipeline(grep_pattern: str, sed_program: str, stdin: str) -> str:
    """Run step 0's filter the way the block runs it: grep -E piped into sed -E, in a shell.
    Quoted with shell single quotes, not Python repr: repr escapes the backslash in the sed
    backreference and the substitution then writes a literal \\1 instead of the name."""
    for label, value in (("grep pattern", grep_pattern), ("sed program", sed_program)):
        if "'" in value:
            raise AssertionError(
                f"step 0's {label} contains a single quote, so this guard can no longer place it "
                "in the shell pipeline the block runs: " + repr(value)
            )
    proc = subprocess.run(
        ["bash", "-c", f"grep -E '{grep_pattern}' | sed -E '{sed_program}'"],
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode not in (0, 1):  # grep exits 1 when it matches nothing: a real outcome, not a crash
        raise AssertionError(
            f"step 0's filter did not run (grep pattern {grep_pattern!r}, sed program "
            f"{sed_program!r}): {proc.stderr.strip()}"
        )
    return proc.stdout


def check_step0_redaction(grep_pattern, sed_program, credential_names, plain_names) -> None:
    defs = env_sample_definitions()
    stdin = "".join(
        [f"{name}=sk-not-for-the-log-dir\n" for name in credential_names]
        + [f"{name}={defs[name]}\n" for name in plain_names]
    )
    out = dict(
        line.split("=", 1)
        for line in _run_step0_pipeline(grep_pattern, sed_program, stdin).splitlines()
        if "=" in line
    )

    leaked = [name for name in credential_names if "<value withheld>" not in out.get(name, "")]
    if leaked:
        raise AssertionError(
            f"step 0 would copy these credential values into ~/tts_bump_logs/: {leaked} - that "
            "snapshot is read back by agent sessions and lives beside the repo's log dir"
        )

    redacted = [name for name in plain_names if out.get(name) != defs[name]]
    if redacted:
        raise AssertionError(
            f"step 0 withholds non-credential knobs it must keep: {redacted}. Each is a number "
            "or an engine name the render needs, and the baseline's provenance bundle (plan 6.7) "
            "cannot be reconstructed afterwards because no session can open .env."
        )


# How far the promise sentence may run on either side of the phrase that states it: long enough for the
# runbook's wrapped comment, short enough that a knob named in the NEXT sentence - which promises nothing -
# cannot be swept into the cross-check.
PROMISE_SENTENCE_WINDOW = 600


def _step0_promised_survivors(text: str) -> list[str]:
    """The knobs step 0's own comment promises stay readable, read out of that sentence.

    The name set this case works over is *derived* from `.env_sample` through the block's own grep,
    so comparing the derived fixture against a freshly derived expectation is an identity and can
    never fail. This promise is different: it is hand-written prose in the runbook, and it is the
    only place the runbook says which knobs the snapshot must keep in the clear. Cross-checking it
    against what the filter really keeps is what gives the case content."""
    # Scoped to the step-0 block: the same phrase appears in the cycle records, and a guard that
    # read those would cross-check prose about the promise rather than the promise itself.
    start = text.find("capture the live .env")
    if start == -1:
        raise AssertionError(
            "the runbook no longer carries the step-0 block, so there is no comment whose promise "
            "this case can cross-check against the filter"
        )
    marker = "survive readable"
    idx = text.find(marker, start)
    if idx == -1:
        raise AssertionError(
            "step 0's comment no longer names the knobs it promises survive readable, so nothing "
            "cross-checks that promise against what the block's filter actually keeps"
        )
    # The whole promise sentence, on both sides of the phrase. A knob named after "survive readable" is
    # as much a promise as one named before it; reading only up to the phrase let a rewording drop a knob
    # out of the cross-check silently, and the case went on reporting ok over half its subject.
    back = text[max(0, idx - PROMISE_SENTENCE_WINDOW) : idx]
    cut = max(back.rfind(". "), back.rfind(".\n"))
    begin = (
        max(0, idx - PROMISE_SENTENCE_WINDOW) + cut + 2
        if cut != -1
        else max(0, idx - PROMISE_SENTENCE_WINDOW)
    )
    ahead = text[idx + len(marker) : idx + len(marker) + PROMISE_SENTENCE_WINDOW]
    stops = [p for p in (ahead.find(". "), ahead.find(".\n")) if p != -1]
    sentence = text[begin : idx + len(marker) + (min(stops) if stops else len(ahead))]
    # The sentence names the knobs bare, and it also spells the credential words (KEY / TOKEN / ...)
    # in capitals, so the filter for "a knob the block can meet" is membership in `.env_sample`:
    # that is exactly the set the snapshot can contain, and the credential words are not in it.
    defined = env_sample_definitions()
    names = [n for n in re.findall(r"\b([A-Z][A-Z0-9_]{2,})\b", sentence) if n in defined]
    if not names:
        raise AssertionError(
            f"the sentence in step 0 that carries {marker!r} names no knob `.env_sample` defines, so "
            "the promise it makes cannot be checked against the filter at all"
        )
    return names


def check_fixture_is_the_repos_own(credential_names, plain_names, text: str | None = None) -> None:
    """The redaction case only earns trust over names the block can actually meet, and it only has
    teeth if both kinds are present: a credential to withhold, and a plain name that shares a
    credential substring (the MAX_NEW_TOKENS class) so a rule keyed on a substring cannot pass.
    The last check is the one with independent content: the knobs step 0's comment promises stay
    readable must really be in the keep-list, because that promise is prose and the keep-list is
    what the block's own filter produces."""
    text = _handoff_text() if text is None else text
    defined = env_sample_definitions()
    expected_credentials, expected_plain = fixture_from_env_sample(step0_filters(text)[0])

    invented = [n for n in [*credential_names, *plain_names] if n not in defined]
    missing_credentials = [n for n in expected_credentials if n not in credential_names]
    missing_knobs = [n for n in expected_plain if n not in plain_names]
    misclassified = [n for n in credential_names if not CREDENTIAL_NAME_RE.match(n)]
    if invented or missing_credentials or missing_knobs or misclassified:
        raise AssertionError(
            f"the redaction fixture is no longer the name set `.env_sample` defines through step 0's "
            f"grep: invented={invented}, missing credentials={missing_credentials}, missing "
            f"knobs={missing_knobs}, not credential-shaped={misclassified}. A hand-written list drifts "
            "from the file it claims to test, which is how two invented names hid a real credential "
            "(VOICE_DESIGN_LLM_API_KEY) that the prefix list does capture."
        )
    if not credential_names or not plain_names:
        raise AssertionError(
            "the redaction fixture has no credentials or no knobs to compare, so the case would "
            "report ok having withheld and kept nothing"
        )
    if not any(CREDENTIAL_SUBSTRING_RE.search(n) for n in plain_names):
        raise AssertionError(
            "no plain name in the fixture shares a credential word, so a filter that withholds on a "
            "substring instead of the name's last component would pass this case unnoticed"
        )
    promised = _step0_promised_survivors(text)
    not_kept = [n for n in promised if n not in plain_names]
    if not_kept:
        raise AssertionError(
            f"step 0's comment promises {not_kept} survive readable into env_snapshot.txt, but the "
            "filter the block actually runs does not keep them in the clear. The runbook's promise "
            "and the runbook's filter disagree: a later session will look in the snapshot for a "
            "knob that is either absent or printed withheld, and it cannot open .env to tell which."
        )


def check_step0_grep_selects_knobs(grep_pattern: str) -> None:
    """Real grep decides, because real grep is what the block runs: Python's re would accept and
    match some ERE differently ([[:upper:]] is a character class there and a POSIX one here)."""
    stdin = "".join(f"{name}=x\n" for name in KNOBS_THE_RUN_READS)
    kept = {
        line.split("=", 1)[0]
        for line in _run_step0_pipeline(grep_pattern, "s/$//", stdin).splitlines()
        if "=" in line
    }
    missed = [name for name in KNOBS_THE_RUN_READS if name not in kept]
    if missed:
        raise AssertionError(
            f"step 0's grep prefix list does not capture {missed}, and the runbook reads those "
            "values off env_snapshot.txt (the engine path, the profile, the KV/memory knobs and "
            "the render's concurrency): a run would report them as absent from .env."
        )


def _boot_region(text: str, marker_pattern: str) -> str:
    """One boot step's own text: its comment block and the command that follows, up to the fence."""
    match = re.search(marker_pattern, text)
    if match is None:
        raise AssertionError(
            f"the runbook no longer contains a boot step matching {marker_pattern!r}, so the PATH "
            "requirement the serve wrapper's os.execvp needs is no longer where this guard looks"
        )
    fence = text.find("```", match.start())
    return text[match.start() : fence if fence != -1 else match.start() + 1200]


SKIPPED = "not applicable"


def check_boot_steps_state_the_path(text: str, wrapper: str | None = None) -> str | None:
    """The serve wrapper replaces itself with a PATH lookup for `vllm`, so the block's
    .venv/bin/python form only boots if .venv/bin is already on PATH. Each boot step has to say
    so in its own comment: a reader at the box is on that step, not on the one before it. If the
    wrapper ever execs an absolute path instead, the note is stale and must go - and the case
    returns SKIPPED rather than ok, because then it measured nothing about the runbook."""
    wrapper = SERVE_WRAPPER.read_text(encoding="utf-8") if wrapper is None else wrapper
    if 'os.execvp("vllm"' not in wrapper and "os.execvp('vllm'" not in wrapper:
        return SKIPPED  # the wrapper no longer needs a PATH-resolved vllm: the notes are what is stale
    for label, marker in (
        ("step 2 (VoiceDesign boot)", r"# 2\..*boot the VoiceDesign role"),
        ("step 5 (base-role boot)", r"# 5\..*base role"),
    ):
        region = _boot_region(text, marker)
        if not re.search(r"\bPATH\b|activate|venv/bin on", region):
            raise AssertionError(
                f"the runbook's {label} boots with .venv/bin/python without saying in its own "
                f"comment that {SERVE_WRAPPER.relative_to(REPO_ROOT)} ends in "
                'os.execvp("vllm", ...): without the venv on PATH that step dies on '
                "'vllm executable not found on PATH', whose message points at reinstalling, not "
                "at activating - and the reader is standing at this step, not the one before it"
            )
    return None


CLAIM_RE = re.compile(
    r"`([0-9a-f]{7,40})[.][.]([0-9a-f]{7,40})`"
    # The counts may sit on the next wrapped line; the gap is bounded so a range cannot pair with
    # a counts claim several sentences away.
    r"[\s\S]{0,40}?\((\d+) added / (\d+) removed"
)
MOVING_ENDPOINT_RE = re.compile(
    r"`([0-9a-f]{7,40})[.][.](HEAD|main)`[\s\S]{0,40}?\((\d+) added / (\d+) removed"
)
RECORD_HEADER = "**What was reviewed:**"
# A commit count next to a range whose endpoint moves. Case 4 above only sees counts written as
# "(N added / M removed)" against a fixed pair of shas, so "…`X..HEAD` is **eleven** commits…" slipped
# past it and rotted within one cycle: that span measures nine commits at the record's own endpoint and
# thirteen by the time the record had two commits behind it.
_COUNT_WORD = r"\d{1,4}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen"
MOVING_COMMIT_COUNT_RE = re.compile(
    rf"`([0-9a-f]{{7,40}})[.][.](HEAD|main)`[\s\S]{{0,120}}?\b(?:{_COUNT_WORD})\b[\s\S]{{0,12}}?\bcommits?\b"
)
BACKTICK_TOKEN_RE = re.compile(r"`([^`]*)`")
HEX_RUN_RE = re.compile(r"[0-9a-f]{7,40}")
MOVING_ENDPOINT_RE_IN_TOKEN = re.compile(r"[.][.](HEAD|main)\b")
# How far past the count a "measured at this sha" anchor may sit and still count as pinning it: long
# enough for the document's wrapped sentences, short enough that a sha from an unrelated sentence two
# paragraphs on cannot excuse the count.
ANCHOR_WINDOW = 200
# The same counts beside ONE commit named by sha, which is the shape a record pins its own work with.
# CLAIM_RE pairs a range forward to its counts, so `This cycle's own work is `bfa9395…` (2 added /
# 2 removed, 1 commit, 1 file)` went unmeasured while the sentence next to it claimed the figures were
# "the ones claim 4 re-measures" - cycle 25 shipped exactly that, and no scanner read the pair.
COUNTS_PAREN_RE = re.compile(r"\((\d+) added / (\d+) removed")
# A commit pointer, matched as a SELF-DELIMITING token - an opening backtick, hex, an optional range
# separator or truncation ellipsis, a closing backtick - and classified below. Matching it by pattern
# rather than by pairing backticks is the whole point: this document is NOT backtick-balanced (each
# fenced block contributes three, and prose carries strays), so a scan that pairs backticks
# mis-tokenises every code span downstream of an imbalance and silently loses the owner. Measured
# 2026-11-10: 4,355 backticks - an odd count - sit between the section's last fence and the
# "(106 added / 34 removed)" claim at document line 2173, and the paired scan cannot see that claim's
# owning range at all. The pattern stays anchored on a backtick immediately followed by hex, so prose
# that merely starts near a sha cannot become an owner.
OWNER_TOKEN_RE = re.compile(r"`([0-9a-f][0-9a-f.…]*)`")
OWNER_RANGE_RE = re.compile(r"[0-9a-f]{7,40}(?:\.\.|…)[0-9a-f]{7,40}")
# A trailing ellipsis is how this document shortens a pointer it has already written in full
# (`95348d9…`): decoration on the commit, not part of it, and a scanner that refuses to read through
# it leaves the counts beside it unmeasured.
OWNER_TRUNCATION_RE = re.compile(r"(?:…|[.][.][.])$")
# How far back of the parenthesis an owning token may sit and still own it: long enough for the
# document's wrapped sentences, short enough that a sha from the previous sentence cannot be blamed.
OWNER_WINDOW = 60


def _anchor_after(text: str, start: int) -> str | None:
    """A backticked sha within ANCHOR_WINDOW of `start` that denotes a fixed commit - the shape that
    makes a moving-endpoint count re-measurable (cycle 6's record writes exactly this: "…ten commits /
    428 added when this sentence was written (at `0118350`)")."""
    for token in BACKTICK_TOKEN_RE.finditer(text, start, start + ANCHOR_WINDOW):
        body = token.group(1)
        if HEX_RUN_RE.search(body) and not MOVING_ENDPOINT_RE_IN_TOKEN.search(body):
            return body
    return None


def _counts_owner(text: str, paren_at: int) -> str | None:
    """The sha or range that the counts parenthesis at `paren_at` belongs to: the last commit pointer
    ENDING within OWNER_WINDOW of it. Read from the counts backwards rather than from the sha forwards
    because the document already holds the adjacency that would fool a forward scan - one older record
    writes a bare sha, then a range, then that range's counts, and a forward pairing hands those counts
    to the bare sha (measured 2026-11-10 at document line 2542).

    A pointer naming a range is returned as written, so the caller leaves its counts to the range half.
    A pointer written with a trailing ellipsis (`95348d9…`) is returned without the ellipsis, so the
    figures a record prints beside it reach `git show --shortstat` like any other.

    Pointers are enumerated over the WHOLE document and filtered on where they END, never searched
    inside the window: a full `sha..sha` owner is 84 characters wide (measured 2026-11-10 at document
    line 2173), wider than OWNER_WINDOW, so a window-sliced scan starts inside it, never finds its
    opening backtick, and hands a range's counts to the single-sha half."""
    found = _counts_owner_span(text, paren_at)
    return found[0] if found else None


def _counts_owner_span(text: str, paren_at: int) -> tuple[str, int, int] | None:
    """`_counts_owner` with the offsets of the backticked pointer it settled on, so a control can mutate
    the pointer as printed instead of searching for it by hand."""
    owner: str | None = None
    owner_end = -1
    owner_span = (0, 0)
    for token in OWNER_TOKEN_RE.finditer(text):
        if token.start() > paren_at:
            break
        if not (paren_at - OWNER_WINDOW <= token.end() <= paren_at):
            continue
        body = token.group(1)
        if not OWNER_RANGE_RE.fullmatch(body):
            bare = OWNER_TRUNCATION_RE.sub("", body)
            if not HEX_RUN_RE.fullmatch(bare):
                continue
            body = bare
        if token.end() > owner_end:
            owner, owner_end, owner_span = body, token.end(), (token.start(), token.end())
    return None if owner is None else (owner, owner_span[0], owner_span[1])


def _owner_is_range(owner: str) -> bool:
    """True when an owner names a span of commits, whose counts the range half has already measured."""
    return bool(OWNER_RANGE_RE.fullmatch(owner))


def _first_bare_owned_counts_paren(text: str) -> tuple[int, str, int, int] | None:
    """The first "(N added / M removed" parenthesis in `text` that belongs to ONE commit named by sha -
    the own-work shape, found where the document actually prints it rather than in a fixture. Returns
    the parenthesis offset, the owning sha, and the span of the backticked pointer that owns it."""
    for hit in COUNTS_PAREN_RE.finditer(text):
        found = _counts_owner_span(text, hit.start())
        if found and not _owner_is_range(found[0]):
            return hit.start(), found[0], found[1], found[2]
    return None


def _commit_own_counts(sha: str) -> tuple[str, tuple[int, int] | None]:
    """What git says one commit changed, as ("counts", (added, removed)), or ("merge", None) when the
    commit has more than one parent - git reports a merge's own diff as empty or combined depending on
    how it was made, so counts beside a merge sha always mean the range, which the range half measures
    - or ("dead", None) when the sha names no object this repository holds."""
    parents = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-list", "--parents", "-n", "1", sha],
        capture_output=True, text=True, check=False,
    )
    if parents.returncode != 0:
        return "dead", None
    if len(parents.stdout.split()) > 2:
        return "merge", None
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show", "--shortstat", "--format=", "-1", sha],
        capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        return "dead", None
    return "counts", (_shortstat(proc.stdout, "insertion"), _shortstat(proc.stdout, "deletion"))


def check_record_counts_name_their_endpoint(text: str) -> None:
    """A record is the next cycle's map of what is already reviewed, so a count quoted in it has to be
    re-measurable: either the range is pinned to a sha, or the sentence names the sha it was measured at."""
    unanchored = []
    for start, end in _record_paragraphs(text):
        for hit in MOVING_COMMIT_COUNT_RE.finditer(text, start, end):
            if _anchor_after(text, hit.start()) is None:
                unanchored.append(f"{hit.group(1)}..{hit.group(2)}: {hit.group(0)[:90]!r}")
    if unanchored:
        raise AssertionError(
            f"{len(unanchored)} cycle record(s) quote a commit count against a range that has no fixed "
            f"endpoint, so the next cycle cannot tell what is already reviewed: {unanchored}. Pin the "
            "range to a sha (`ab1a0be..9865b2b`, nine commits at this record's endpoint), or name the "
            "sha the count was measured at inside the same sentence."
        )


# Each cycle record sits under its own numbered `## Cycle N (...)` heading. The heading is structure
# rather than prose, so it is the only thing that tells "this document has no records" apart from
# "the newest cycle headed its record with a label the key cannot find" - the partial case, which is
# how a record actually goes missing, since the older records keep matching and the scans go on
# holding spans.
CYCLE_SECTION_RE = re.compile(r"(?m)^## Cycle (\d+) ")
# Where a cycle section stops: the next line that opens a heading of the same level or higher. A
# heading of a deeper level (### and below) sits INSIDE the section - that is what markdown means,
# and it is what the record-scoped scans assume, because they find a labelled paragraph wherever it
# lies and measure it, subheading or not. Ending the section at a heading of ANY level instead cut
# the section off above such a paragraph and refused a document whose newest record was present,
# labelled, and about to be read by claims 4 and 6.
# Matched one line at a time, and only outside a fenced block, because a fence is content rather
# than structure: this document's fenced runbook blocks hold 66 lines that open with "# " (counted
# on 2026-11-10), the shell-comment spelling of a level-1 heading, so a record that quotes one of
# those blocks above its own label would be refused as holding no record at all.
SECTION_END_RE = re.compile(r"#{1,2} ")
FENCE_LINE_RE = re.compile(r"^[ \t]*`{3,}")


def _refuse_if_a_fence_never_closes(text: str) -> None:
    """The walk below decides what is content and what is structure by toggling on fence lines, so it
    depends on every opener having a closer - and that dependency is silent in both directions. An
    opener with no closer flips the walk's idea of "inside a fence" for every line beneath it, so a
    real `## ` heading is read as fenced text, the newest cycle section's end - the bound the
    newest-record refusal compares spans to - becomes the end of the document, and because this file
    files the older records BELOW the newest, one of their labelled paragraphs satisfies the refusal
    while the tally still prints every claim checked. So the check runs over the whole document
    rather than over the span up to the end the walk found: a stray fence that a later fence line
    toggles back over would leave the found end wrong and the walk's own final state clean."""
    opened: int | None = None
    for match in re.finditer(r"[^\n]*\n?", text):
        if not FENCE_LINE_RE.match(match.group(0)):
            continue
        opened = None if opened is not None else match.start()
    if opened is None:
        return
    line_number = text.count("\n", 0, opened) + 1
    raise AssertionError(
        f"a ``` fence opens at document line {line_number} and never closes, so the walk cannot tell "
        "a heading from fenced content below it: the newest cycle section's end becomes the end of "
        "the document, and since the older cycle records are filed below the newest, the "
        "newest-record refusal is satisfied by one of theirs and prints ok over a record that was "
        "never located. Close the fence - the block reaches the box as written here, and an unclosed "
        "one turns every line beneath it into a code block."
    )


def _cycle_section_end(text: str, start: int) -> int:
    """Where the cycle section opening at `start` ends: the first line after it that opens a heading
    of that section's level or higher, with everything inside a ``` fence skipped. A fence toggles on
    any line beginning with three or more backticks (the document holds no ~~~ fences, read on
    2026-11-10), and the parity that toggling assumes is checked before the walk runs, not after.
    The walk splits on newline alone rather than with str.splitlines, which also breaks on \\x0b,
    \\x0c and U+2028 - that would drift these offsets away from the ones every other scan in this
    file reports, and the offsets are what the newest-record refusal compares spans to."""
    _refuse_if_a_fence_never_closes(text)
    fenced = False
    for match in re.finditer(r"[^\n]*\n?", text):
        offset, line = match.start(), match.group(0)
        if offset > start and not fenced and SECTION_END_RE.match(line):
            return offset
        if FENCE_LINE_RE.match(line):
            fenced = not fenced
    return len(text)


def _newest_cycle_section(text: str) -> tuple[int, int, int] | None:
    """(number, start, end) for the highest-numbered `## Cycle N` section, or None when the document
    holds no such spine - the shape of the synthetic fixtures, and the shape a wholesale rename of
    the spine leaves behind. The number, not the position, decides which section is newest: the
    records are filed out of numeric order (cycle 21 sits above cycle 16), so position would name the
    wrong one."""
    sections = [(int(m.group(1)), m.start()) for m in CYCLE_SECTION_RE.finditer(text)]
    if not sections:
        return None
    number, start = max(sections, key=lambda section: section[0])
    return number, start, _cycle_section_end(text, start)


def _refuse_if_the_newest_record_is_invisible(text: str, spans: list[tuple[int, int]]) -> None:
    """The newest numbered cycle section has to hold one of the spans, because that section is the
    record the next cycle reads first and the range-and-counts map it decides from. The empty-list
    refusal catches a label that stopped matching everywhere; a cycle writing a heading of its own
    leaves the older records matching, so the newest record is not refused but simply absent from
    every record-scoped scan - claim 6 entirely, and claim 4's moving-endpoint and unbacked-record
    halves - while the tally line still reads all claims checked. Text with no numbered section at
    all has no newest record to locate, so it is left alone here (the synthetic fixtures are that
    text); the control on this case holds the live document to having the spine, which is where
    losing it would go unnoticed."""
    section = _newest_cycle_section(text)
    if section is None:
        return
    number, start, end = section
    if not any(start <= span_start < end for span_start, _ in spans):
        raise AssertionError(
            f"the newest numbered section, `## Cycle {number}`, holds no {RECORD_HEADER!r} paragraph, "
            f"so the range and counts of the one record the next cycle reads first went unchecked "
            "while the tally printed ok: the record key matches the older records, which is why the "
            "empty-document refusal above cannot catch a single renamed record header"
        )


def _record_paragraphs(text: str) -> list[tuple[int, int]]:
    """Spans (start, end) of each cycle record's scope paragraph, header line included. Refuses to
    hand back an empty list: every caller iterates these spans, so "no spans" is never "this runbook
    has no records" - it is "the header key stopped matching", and each caller would then print ok
    having read a single paragraph. That is the vacuity this file refuses out loud in claims 4 and 8,
    and it is invisible from the tally line. A non-empty list is refused below too, for the case the
    empty list cannot express: the key still matching the older records while the newest one went
    unfindable."""
    spans = []
    for match in re.finditer(re.escape(RECORD_HEADER), text):
        end = re.search(r"\n\s*\n|(?=\n#{1,6} )", text[match.start():])
        spans.append((match.start(), match.start() + (end.start() if end else len(text))))
    if not spans:
        raise AssertionError(
            f"the document holds no {RECORD_HEADER!r} header, so every scan scoped to a cycle record "
            "would have iterated zero paragraphs and reported ok: a record headed some other way is "
            "invisible to this file, and the ranges and counts it pins go unchecked, not absent"
        )
    _refuse_if_the_newest_record_is_invisible(text, spans)
    return spans


QUOTED_RANGE_RE = re.compile(r"`([0-9a-f]{7,40})(?:\.\.|…)([0-9a-f]{7,40})…?`")
# A backticked hex run that ends in an ellipsis with nothing after it: a truncated sha quoted on its
# own, with no partner to form a range. The runbook writes truncated shas this way whenever it cites
# one end of a range only, so this is the other half of "a quoted sha has to name a real object".
QUOTED_SHA_ELLIPSIS_RE = re.compile(r"`([0-9a-f]{7,40})…`")


def check_reviewed_range_claims(text: str) -> None:
    """A record section that says what it reviewed is the next cycle's only map of what is
    already reviewed, so its range must resolve and its counts must equal git. Scope, stated so
    the next cycle does not over-trust it: counts in prose ("seven commits / 361 added") stay
    outside this case, and re-measuring assumes the named commits stay reachable. Two range shapes
    are read. The `sha..sha` form beside its counts is re-measured against `git diff --shortstat`.
    Counts beside ONE backticked sha are the same claim in the other shape - that is how a record
    pins its own work - and they are re-measured against `git show --shortstat` for that commit, with
    merges skipped for the reason stated on `_commit_own_counts` and a sha that names no object
    refused rather than skipped, because a ledger whose own pointer is dead cannot be re-opened.
    Every `sha..sha` or `sha…sha` range quoted in backticks also has to name objects git can
    resolve, counts beside it or not: a truncated endpoint one character out still reads like a
    commit to the eye, and the object database is the only thing that says the pointer is dead."""
    claims = list(CLAIM_RE.finditer(text))
    if not claims:
        raise AssertionError(
            "no range-and-counts claim of the form `sha..sha` (N added / M removed) was found in "
            f"{HANDOFF.relative_to(REPO_ROOT)}: this case would have reported ok having compared "
            "nothing, which is how cycles 6 and 7 each quoted counts against the wrong range"
        )
    # Only inside a record's own scope paragraph: the contradictions table deliberately quotes the
    # wrong `X..HEAD` claims it is recording the death of, and those quotes must stay writable.
    for start, end in _record_paragraphs(text):
        moving = MOVING_ENDPOINT_RE.search(text, start, end)
        if moving:
            raise AssertionError(
                f"{moving.group(1)}..{moving.group(2)} is quoted with counts "
                f"({moving.group(3)} added / {moving.group(4)} removed) in a cycle record: a HEAD "
                "or main endpoint moves under the sentence, which is exactly how cycles 6 and 7 "
                "each ended up quoting counts against the wrong range. Pin the endpoint to a sha."
            )

    checked = 0
    for claim in claims:
        stated = (int(claim.group(3)), int(claim.group(4)))
        rev_range = f"{claim.group(1)}..{claim.group(2)}"
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "diff", "--shortstat", rev_range],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"the runbook names {rev_range}, which git cannot resolve: {proc.stderr.strip()}"
            )
        measured = (_shortstat(proc.stdout, "insertion"), _shortstat(proc.stdout, "deletion"))
        if measured != stated:
            commit_count = subprocess.run(
                ["git", "-C", str(REPO_ROOT), "rev-list", "--count", rev_range],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
            raise AssertionError(
                f"the runbook says {rev_range} is {stated[0]} added / {stated[1]} removed, but git "
                f"measures {measured[0]} added / {measured[1]} removed over {commit_count} commits - "
                "that range denotes a different set of commits than the counts were taken from"
            )
        checked += 1

    # Counts beside one commit, in the shape a record pins its own work with. Cycle 25 wrote "This
    # cycle's own work is `bfa9395…` (2 added / 2 removed, 1 commit, 1 file) and this record … adds
    # one paragraph": the figures beside the sha were true, and the sentence about the rest of the
    # cycle was not - two commits landed after that record, neither of them a paragraph. Nothing read
    # those figures at all, so the next cycle inherited a ledger of three commits for a cycle of four.
    dead_owned: list[str] = []
    for hit in COUNTS_PAREN_RE.finditer(text):
        owner = _counts_owner(text, hit.start())
        if owner is None or _owner_is_range(owner):
            continue  # a range owns these counts, and the loop above has already measured it
        stated = (int(hit.group(1)), int(hit.group(2)))
        kind, measured = _commit_own_counts(owner)
        if kind == "merge":
            continue
        if kind == "dead":
            dead_owned.append(f"`{owner}` ({stated[0]} added / {stated[1]} removed)")
            continue
        if measured != stated:
            raise AssertionError(
                f"the runbook says {owner} is {stated[0]} added / {stated[1]} removed, but "
                f"`git show --shortstat {owner}` measures {measured[0]} added / {measured[1]} removed "
                "for that one commit. A record's own-work figures are the next cycle's ledger of what "
                "is already reviewed, and beside a single sha this is the only thing that re-measures "
                "them - a range half cannot see past the one sha in backticks."
            )
    if dead_owned:
        raise AssertionError(
            f"{len(dead_owned)} count claim(s) sit beside a sha git cannot resolve: {dead_owned}. The "
            "next cycle can neither re-measure them nor reach the commit they describe, which is the "
            "shape a hand-written sha rots into - one transposed character still reads like a pointer."
        )

    unbacked = [
        text[start : start + 80].replace("\n", " ")
        for start, end in _record_paragraphs(text)
        if not any(start <= claim.start() < end for claim in claims)
    ]
    if unbacked:
        raise AssertionError(
            f"{len(unbacked)} cycle record(s) state what they reviewed without a range and counts "
            f"git can re-measure, so the next cycle cannot tell what is already reviewed: {unbacked}"
        )
    if checked < len(claims):
        raise AssertionError(f"compared {checked} of {len(claims)} claims - the count loop broke")

    # Endpoint existence, for every quoted range and every quoted truncated sha, counted or not.
    # Cycle 18 wrote a reviewBase prefix one character out (`1f662962…` for `1f62962b…`) into a
    # paragraph whose whole claim was that it had re-measured that range against git, and the
    # counts-based scan above never saw it: that form carries no counts and an ellipsis, not two
    # dots. A dead endpoint is not a stale number that a later run can correct - the next agent
    # cannot reach the range at all. The dangling form is read here too, because that is exactly how
    # the runbook quoted the dead pointer: 336ca64 closed the paired shape and left the paired-less
    # one, which is the one that shipped the defect, reporting ok.
    quoted = list(QUOTED_RANGE_RE.finditer(text)) + list(QUOTED_SHA_ELLIPSIS_RE.finditer(text))
    if not quoted:
        raise AssertionError(
            f"no backticked `sha..sha` or `sha…sha` range and no backticked `sha…` prefix was found "
            f"in {HANDOFF.relative_to(REPO_ROOT)}: this endpoint check would have reported ok having "
            "resolved nothing, which is how a guard goes vacuous without noticing"
        )
    dead = []
    for hit in quoted:
        for sha in hit.groups():
            proc = subprocess.run(
                ["git", "-C", str(REPO_ROOT), "cat-file", "-t", sha],
                capture_output=True, text=True, check=False,
            )
            if proc.returncode != 0:
                dead.append(f"{hit.group(0)} -> {sha}: {proc.stderr.strip()}")
    if dead:
        raise AssertionError(
            f"{len(dead)} quoted sha(s) name an object git cannot resolve, so the next cycle "
            f"cannot re-measure what the record says it measured: {'; '.join(dead)}. A sha is "
            "written by hand here, and one transposed character still reads like a commit. When a "
            "record quotes a dead value in order to record the mistake, write it bare - `1f662962`, "
            "with no ellipsis and no second endpoint - because this case reads a quoted prefix or "
            "pair as a live pointer, which is what a pointer the next cycle must follow is."
        )


def check_docstring_matches_the_live_cases() -> None:
    """The header says how many claims this guard checks; it has to agree with the code, or the
    next agent adds a case that exists or skips one that does not."""
    docstring = __doc__ or ""
    stated = re.findall(
        r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b(?=\s+(?:claims|cases))",
        docstring,
    )
    digits = re.findall(r"(\d+)\s+(?:claims|cases)", docstring)
    if not stated and not digits:
        raise AssertionError(
            "this file's docstring no longer states how many claims it guards, so nothing keeps "
            "that number in step with LIVE_CASES"
        )
    words = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
        "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    }
    numbers = [words[w] for w in stated] + [int(d) for d in digits]
    if any(n != len(LIVE_CASES) for n in numbers):
        raise AssertionError(
            f"this file's docstring says {sorted(set(numbers))} claims guarded, LIVE_CASES has "
            f"{len(LIVE_CASES)} - the prose and the code disagree about what runs"
        )
    # The stated total is only half of it: on 2026-11-09 the header said "six claims" while the
    # enumerated list carried seven entries with two of them numbered 6, and the check above stayed
    # green because it only ever reads the number in the prose.
    items = [int(n) for n in re.findall(r"(?m)^  (\d+)\. ", docstring)]
    if items != list(range(1, len(LIVE_CASES) + 1)):
        raise AssertionError(
            f"this file's docstring enumerates the claims as {items}, but LIVE_CASES runs "
            f"{len(LIVE_CASES)}: the list has to hold exactly one entry per live case, numbered "
            f"1-{len(LIVE_CASES)} with no repeats, because it is how the next agent maps a claim "
            "number to the case that guards it"
        )


def check_runbook_states_the_tally_the_runner_prints(text: str) -> None:
    """The runbook tells the next session which tally line to expect from this file, so the two have
    to agree in both directions. Since the skip sentinel landed the runner prints an optional
    "(N skipped)" clause and still exits 0, while the runbook quoted only the two-part line: a
    session reading a legitimate skip against that sentence calls a passing run a failure."""
    src = Path(__file__).resolve().read_text(encoding="utf-8")
    tally_print = re.search(r'print\(\s*f"\\n\{live_passed\}.*?controls passed"\s*\)', src, re.S)
    if tally_print is None:
        raise AssertionError(
            "this file's tally print no longer has the shape this case reads, so the runbook's "
            "stated line and the runner's real line can no longer be compared"
        )
    if "{skip_note}" not in tally_print.group(0):
        raise AssertionError(
            "the runner no longer emits a skip clause, so the runbook's stated tally now "
            "overstates what a run prints - correct the runbook, do not skip this case"
        )

    # Scoped to the runbook's own status section, which is where the sentence telling the next
    # session what to expect lives (and the only place a status line may live). The cycle records
    # below it quote earlier tally shapes as history, and those quotes are not this case's subject.
    head = text.find("## Next piece of work")
    if head == -1:
        raise AssertionError(
            "the runbook no longer has a 'Next piece of work' section, so there is no single place "
            "where it states the tally the next session should expect"
        )
    section_end = text.find("\n## ", head + 5)
    section = text[head : section_end if section_end != -1 else len(text)]
    # Whitespace-flexible: the document wraps near 100 columns, so the quoted line breaks mid-phrase.
    quote = re.search(r'"([^"]*claims\s+checked\s+against\s+the\s+runbook[^"]*)"', section)
    if quote is None:
        raise AssertionError(
            f"{HANDOFF.relative_to(REPO_ROOT)}'s status section no longer quotes the tally line the "
            "next session should expect, so there is nothing to compare with what the runner prints"
        )
    at = quote.start()
    shape = " ".join(quote.group(1).split())
    if re.match(
        r"^N/\d+ claims checked against the runbook \(\w+ skipped\), M/\d+ controls passed", shape
    ) is None:
        raise AssertionError(
            f'the runbook states the tally as "{shape}", but the runner prints "N/<claims> claims '
            'checked against the runbook (N skipped), M/<controls> controls passed" once a case\'s '
            "subject is gone. The stated line has to carry the skip clause where the runner puts "
            "it, or the next cycle reads a correct skip as a failed run."
        )
    denoms = [int(d) for d in re.findall(r"[NM]/(\d+)", shape)]
    if denoms != [len(LIVE_CASES), len(CONTROLS)]:
        raise AssertionError(
            f"the runbook states the tally denominators as {denoms}, but this file runs "
            f"{len(LIVE_CASES)} claims and {len(CONTROLS)} controls - the runbook and the guard "
            "disagree about what a green run consists of, so the next cycle cannot tell a complete "
            "run from a partial one"
        )
    window = section[at : at + 400]
    if "exits 0" not in window and "does not fail" not in window:
        raise AssertionError(
            "the runbook states the tally shape but not that a skipped case still passes the run - "
            "that half is what decides whether the next cycle treats it as a failure"
        )


# --- Claim 8: the handover section's printed per-block line counts --------------------------

# The two ways the block counts have actually been taken. "Between each fence pair" is the pencil
# count; "the empty element before the closing fence" is what a capture-group extraction adds, which
# is how cycles 12 and 13 came to one line per block more than anyone re-measuring by hand.
PLAIN_COUNT_RULE_RE = re.compile(r"between (?:each|the|all)\s+fenc", re.I)
CAPTURE_COUNT_RULE_RE = re.compile(r"before the closing fence", re.I)
PRINTED_COUNT_LIST_RE = re.compile(r"\d{1,3}(?:,\s*\d{1,3}){2,}(?:\s+and\s+\d{1,3})?")
PRINTED_TOTAL_RE = re.compile(r"\b(\d{2,4})\b\s*(?:\*\*)?\s*(?:content\s+lines|in all)", re.I)
# The rule has to sit in the clause next to the numbers, not merely somewhere in the section: a rule
# one sentence away is how cycle 13's note read as covering one block while the counts covered six.
RULE_PROXIMITY = 200
# The same paragraph points at the fences by document line ("lines 77-80, 369-425, … and 534-540"), and
# cycle 14's two edits each left those numbers expiring the moment they landed. A run of at least three
# "N-M" ranges is what that pointer looks like; a lone date ("2026-11-09") is one range, not a run.
PRINTED_FENCE_PAIRS_RE = re.compile(
    r"\b\d{1,4}-\d{1,4}(?:\s*,\s*\d{1,4}-\d{1,4})+\s+and\s+\d{1,4}-\d{1,4}\b"
)
PAIR_RE = re.compile(r"\d{1,4}-\d{1,4}")
# Line numbers without a date read as invariants, which is the failure plan-doc-lifecycle exists for.
ISO_DATE_RE = re.compile(r"\b20\d\d-\d\d-\d\d\b")


def _handover_section(text: str) -> str:
    """The handover section, fence-aware: the runbook's step comments start with '# ' and sit INSIDE
    its blocks, so a naive heading scan ends the section at step 0."""
    head = text.find("## Next piece of work")
    if head == -1:
        raise AssertionError(
            "the runbook no longer has a 'Next piece of work' section, so the handover block whose "
            "line counts this claim pins has nowhere to state them"
        )
    kept: list[str] = []
    in_fence = False
    for line in text[head:].split("\n")[1:]:
        if line.startswith("```"):
            in_fence = not in_fence
        elif not in_fence and re.match(r"^#{1,2} ", line):
            break
        kept.append(line)
    return "\n".join(kept)


def _block_line_counts(section: str) -> list[int]:
    counts: list[int] = []
    open_at: int | None = None
    for idx, line in enumerate(section.split("\n")):
        if line.startswith("```"):
            if open_at is None:
                open_at = idx
            else:
                counts.append(idx - open_at - 1)
                open_at = None
    if open_at is not None:
        raise AssertionError(
            "the handover section has a fence that never closes, so its blocks cannot be counted "
            "and its printed counts cannot be re-measured"
        )
    if not counts:
        raise AssertionError(
            "the handover section has no fenced blocks, so it carries no command block for this "
            "claim to re-measure"
        )
    return counts


def _fence_line_pairs(text: str) -> list[tuple[int, int]]:
    """(open, close) as 1-based DOCUMENT line numbers, for the runbook's own "the fences sit at
    document lines …" pointer. Same fence-aware, level-aware walk as _handover_section: the runbook's
    step comments start at column 0 inside the blocks, and the section runs to the next real heading."""
    lines = text.split("\n")
    head = next((i for i, ln in enumerate(lines) if ln.startswith("## Next piece of work")), None)
    if head is None:
        raise AssertionError(
            "the runbook no longer has a 'Next piece of work' section, so the fence pointer this "
            "claim re-measures has no section to point into"
        )
    pairs: list[tuple[int, int]] = []
    open_at: int | None = None
    in_fence = False
    for idx in range(head + 1, len(lines)):
        line = lines[idx]
        if line.startswith("```"):
            if open_at is None:
                open_at = idx
            else:
                pairs.append((open_at + 1, idx + 1))
                open_at = None
            in_fence = not in_fence
        elif not in_fence and re.match(r"^#{1,2} ", line):
            break
    if open_at is not None:
        raise AssertionError(
            "the handover section has a fence that never closes, so its document line numbers "
            "cannot be re-measured"
        )
    return pairs


def _sentences(section: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for match in re.finditer(r"(?<=[.!?])\s+", section):
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(section)))
    return spans


def check_handover_block_counts_name_their_rule(text: str) -> None:
    """The section that hands the command block to the box prints one line count per fenced block,
    and the next session re-measures them before it trusts that the commands are still the ones
    cycle 9 handed over. Two cycles of that sentence disagreed by one line per block - the capture-
    group extraction counts the empty element before each closing fence, the pencil count does not -
    so the numbers only mean something with the rule that produced them printed beside them. The same
    sentence also points at the fences by document line, and cycle 14's pointers were a line short for
    five of the six the moment its own correction commit landed, so those ranges are re-measured
    against the live document as well, and their sentence has to carry the date they were taken."""
    section = _handover_section(text)
    plain = _block_line_counts(section)
    capture = [c + 1 for c in plain]
    readings = [
        (plain, PLAIN_COUNT_RULE_RE, "counting the lines strictly between each fence pair"),
        (capture, CAPTURE_COUNT_RULE_RE, "counting the empty element before each closing fence"),
    ]

    printed = []
    for match in PRINTED_COUNT_LIST_RE.finditer(section):
        numbers = [int(n) for n in re.findall(r"\d{1,3}", match.group(0))]
        if len(numbers) == len(plain):
            printed.append((match.start(), match.end(), numbers))
    if not printed:
        raise AssertionError(
            f"the handover section no longer prints a list of {len(plain)} per-block line counts, "
            f"though its {len(plain)} fenced blocks measure {plain} between the fences - the "
            "sentence this claim pins has been reworded away, so a later edit to any block would go "
            "unnoticed by the session reading it"
        )

    for start, end, numbers in printed:
        for expected, rule_re, rule_name in readings:
            if numbers == expected:
                break
        else:
            raise AssertionError(
                f"the handover section prints the block counts {numbers}, but a live count of its "
                f"{len(plain)} fenced blocks gives {plain} between the fences, or {capture} when the "
                "element before each closing fence is counted too - the printed numbers no longer "
                "describe the document a session would run"
            )
        window = section[max(0, start - RULE_PROXIMITY) : end + RULE_PROXIMITY]
        if rule_re.search(window) is None:
            raise AssertionError(
                f"the handover section prints {numbers}, which matches {rule_name}, but names no "
                f"such rule within {RULE_PROXIMITY} characters of the numbers. The next session "
                "counts the other way, gets a different figure, and re-opens a measurement that was "
                "already made - which is the false contradiction cycles 12 and 13 each spent a pass "
                "on."
            )
        span = next((s for s in _sentences(section) if s[0] <= start < s[1]), (start, end))
        for stated in (int(t) for t in PRINTED_TOTAL_RE.findall(section[span[0] : span[1]])):
            if stated != sum(expected):
                raise AssertionError(
                    f"the handover section states a total of {stated} beside the counts {numbers}, "
                    f"but those counts sum to {sum(expected)} under the rule named beside them"
                )

    # The pointer half: the section tells the next session which document lines the fences sit on, and
    # an edit anywhere above them moves them. Cycle 14 published them one line short for five of the
    # six, then its own one-line correction shifted them once more as it landed, so the ranges are
    # re-measured against the live document instead of being trusted.
    live_pairs = _fence_line_pairs(text)
    printed_pointers = []
    for match in PRINTED_FENCE_PAIRS_RE.finditer(section):
        pairs = [tuple(int(n) for n in p.split("-")) for p in PAIR_RE.findall(match.group(0))]
        if len(pairs) == len(live_pairs):
            printed_pointers.append((match.start(), match.end(), pairs))
    if not printed_pointers:
        raise AssertionError(
            f"the handover section no longer prints {len(live_pairs)} fence-line ranges, though its "
            f"blocks sit at {live_pairs} in the document - the pointer telling the next session where "
            "to re-measure has been reworded away, so it has to hunt for the blocks by heading"
        )
    for start, end, pairs in printed_pointers:
        wrong = [i for i, (p, l) in enumerate(zip(pairs, live_pairs), 1) if p != l]
        if wrong:
            raise AssertionError(
                f"the handover section points at fences {pairs}, but a live scan of the document puts "
                f"its {len(live_pairs)} blocks at {live_pairs} - {len(wrong)} of {len(live_pairs)} "
                f"ranges (blocks {wrong}) name prose where the next session expects a fence, which is "
                "the stale pointer cycle 14 shipped and then re-shipped with its own correction"
            )
        span = next((s for s in _sentences(section) if s[0] <= start < s[1]), (start, end))
        if ISO_DATE_RE.search(section[span[0] : span[1]]) is None:
            raise AssertionError(
                f"the handover section prints the fence ranges {pairs} with no date in their sentence "
                "- line numbers move with every edit above them, so an undated pointer reads to the "
                "next session as an invariant rather than a reading"
            )


# --- Claim 9: the seed-probe cite the handover paragraph prints -----------------------------

# The handed-over block pins the sha256 seed-honour probe at a line range (step 4a, "it executes at
# :603-622"), and the newest record's handover paragraph repeats that cite when it explains why
# `--multi default` re-tests nothing about the seed. Cycle 32 printed three different windows for the
# one probe in one section: 587-609 in the paragraph that hands the runbook forward, 603-621 in the
# paragraph that says 587-609 was copied from a delegated pass, and neither matches the block the
# code actually runs. This case reads the extent off the script, so neither prose version wins.
PROBE_SCRIPT = REPO_ROOT / "scripts" / "qa" / "voice_design_ab_test.py"
SEED_PROBE_MARKER_RE = re.compile(r"^\s*#\s*Seed-honour probe")
HANDOVER_PARAGRAPH_LABEL = "**State of the GPU half as handed over:**"
# A backticked code-line range, with or without the file it belongs to: `:587-609` and
# `scripts/qa/voice_design_ab_test.py:563-564` are one shape to this scan. Anchored on the opening
# backtick so a bare date ("2026-11-10") cannot be read as a line range.
DOC_CODE_RANGE_RE = re.compile(r"`([\w./-]*\.py)?:?(\d{1,4})-(\d{1,4})`")
PY_FILE_TOKEN_RE = re.compile(r"[\w./-]+\.py")


def _seed_probe_extent() -> tuple[int, int] | None:
    """The seed-honour probe's (first, last) live line, or None when the probe is gone from the
    script. The block opens at its marker comment and runs to the last line still indented under
    that comment, so the extent follows the code rather than any cycle's memory of it - which is how
    621 came to be printed as the end when the block's last line is 622."""
    if not PROBE_SCRIPT.exists():
        return None
    lines = PROBE_SCRIPT.read_text(encoding="utf-8").split("\n")
    for i, line in enumerate(lines):
        if SEED_PROBE_MARKER_RE.match(line):
            indent = len(line) - len(line.lstrip())
            last = i
            for j in range(i + 1, len(lines)):
                if not lines[j].strip():
                    continue
                if (len(lines[j]) - len(lines[j].lstrip())) < indent:
                    break
                last = j
            return i + 1, last + 1
    return None


def _handover_paragraph(text: str) -> tuple[int, int] | None:
    """Span of the newest numbered record's handover paragraph - the paragraph a later cycle copies
    when it re-hands the block over. The newest section is found by its number, not its position,
    because the records are filed out of numeric order (cycle 16 sits below cycle 32)."""
    section = _newest_cycle_section(text)
    if section is None:
        return None
    _, start, end = section
    at = text.find(HANDOVER_PARAGRAPH_LABEL, start, end)
    if at == -1:
        return None
    stop = re.search(r"\n\s*\n|(?=\n#{1,6} )", text[at:end])
    return at, at + (stop.start() if stop else end - at)


def _ranges_attributed_to(paragraph: str, script: str) -> list[tuple[int, int, int, int]]:
    """(start, end, span_start, span_end) for every backticked line range in the paragraph whose file
    is `script`: either the range names the file, or the nearest preceding file token in the same
    paragraph does, which is how the runbook writes a second cite to one file ("... at
    `scripts/qa/voice_design_ab_test.py:563-564`, upstream of the probe at `:587-609`"). Attribution is
    what keeps a cite into another file (`generate_audiobook.py:424`, `:751`) from being judged against
    this script's probe."""
    out = []
    for match in DOC_CODE_RANGE_RE.finditer(paragraph):
        named = match.group(1)
        if named is None:
            prior = PY_FILE_TOKEN_RE.findall(paragraph[: match.start()])
            if not prior or not prior[-1].endswith(script):
                continue
        elif not named.endswith(script):
            continue
        out.append((int(match.group(2)), int(match.group(3)), match.start(), match.end()))
    return out


def check_handover_seed_probe_cite(text: str) -> str | None:
    """A cite that reaches into the seed probe has to reach all of it. The paragraph's whole argument
    for holding `--multi default` is that the multi branch returns upstream of the probe, so a range
    printed as the probe's location is the next session's only evidence of where the probe is: cut
    short, it points at the run directory and the sequential render loop and reads as though the
    probe were not there at all."""
    extent = _seed_probe_extent()
    if extent is None:
        return SKIPPED  # the probe left the script: the cite is stale, this case measured nothing
    span = _handover_paragraph(text)
    if span is None:
        return SKIPPED  # no handover paragraph in the newest record, so nothing cites the probe here
    first, last = extent
    straddling = [
        (a, b)
        for a, b, _, _ in _ranges_attributed_to(text[span[0] : span[1]], "voice_design_ab_test.py")
        if not (b < first or a > last) and not (a <= first and b >= last)
    ]
    if straddling:
        printed = ", ".join(f":{a}-{b}" for a, b in straddling)
        raise AssertionError(
            f"the newest record's handover paragraph cites the seed probe at {printed}, but the probe "
            f"runs {first}-{last} in {PROBE_SCRIPT.relative_to(REPO_ROOT)} - the cite stops inside the "
            "probe it points at. That paragraph is the one a later cycle copies when it re-hands the "
            "block over, so a range short of the block sends the next session to the run directory and "
            "the render loop and tells it the seed probe is missing."
        )
    return None


# The claims the GPU run consumes.
def live_step0_redaction() -> None:
    grep_pattern, sed_program = step0_filters(_handoff_text())
    credentials, plain = fixture_from_env_sample(grep_pattern)
    check_step0_redaction(grep_pattern, sed_program, credentials, plain)


def live_step0_grep_selection() -> None:
    check_step0_grep_selects_knobs(step0_filters(_handoff_text())[0])


def live_fixture_is_the_repos_own() -> None:
    credentials, plain = fixture_from_env_sample(step0_filters(_handoff_text())[0])
    check_fixture_is_the_repos_own(credentials, plain)


def live_boot_path_notes() -> str | None:
    return check_boot_steps_state_the_path(_handoff_text())


def live_range_claims() -> None:
    check_reviewed_range_claims(_handoff_text())


def live_record_counts_name_their_endpoint() -> None:
    check_record_counts_name_their_endpoint(_handoff_text())


def live_runbook_tally_shape() -> None:
    check_runbook_states_the_tally_the_runner_prints(_handoff_text())


def live_handover_block_counts() -> None:
    check_handover_block_counts_name_their_rule(_handoff_text())


def live_handover_seed_probe_cite() -> str | None:
    return check_handover_seed_probe_cite(_handoff_text())


# Controls: each guard run against a document that must fail it. A guard that passes one of these
# has stopped biting, which is the failure this file exists to prevent.
def control_previous_sed_withholds_a_count() -> None:
    grep_pattern, sed_program = step0_filters(_handoff_text())
    credentials, plain = fixture_from_env_sample(grep_pattern)
    _expect_fail(
        lambda: check_step0_redaction(grep_pattern, PREVIOUS_SED_PROGRAM, credentials, plain),
        "the pre-fix credential filter (a credential word anywhere in the name), which withheld "
        "QWEN3_TTS_MAX_NEW_TOKENS",
    )


def control_handwritten_credential_fixture_is_rejected() -> None:
    _expect_fail(
        lambda: check_fixture_is_the_repos_own(PREVIOUS_CREDENTIAL_NAMES, PREVIOUS_PLAIN_NAMES),
        "the hand-written credential fixture (two names `.env_sample` never defined, "
        "VOICE_DESIGN_LLM_API_KEY missing)",
    )


def control_step0_promised_survivor_that_is_withheld_is_rejected() -> None:
    """The one non-identity assertion in the fixture case: step 0's comment promises specific knobs
    stay readable, and a promise about a name the filter withholds has to fail the case."""
    text = _handoff_text().replace("and TTS_MODEL (the engine", "and TTS_API_KEY (the credential")
    if "and TTS_API_KEY (the credential" not in text:
        raise AssertionError(
            "step 0's promise sentence no longer reads as this control expects, so it is no longer "
            "measuring the promise against the filter"
        )
    credentials, plain = fixture_from_env_sample(step0_filters(text)[0])
    _expect_fail(
        lambda: check_fixture_is_the_repos_own(credentials, plain, text),
        "a step-0 comment that promises TTS_API_KEY survives readable while its own sed withholds it",
    )


def control_promised_knob_named_after_the_phrase_is_still_caught() -> None:
    """The promise cross-check has to read the whole promise sentence, not the run up to the phrase that
    states it. This rewords step 0 so the only knob the comment promises that the filter withholds sits
    after 'survive readable'; if the extractor stops at the phrase, that knob never reaches the name set,
    `not_kept` is empty, and the case reports ok over half its subject without ever being wrong."""
    text = _handoff_text().replace(
        "and TTS_MODEL (the engine, verify-before-acting item 16) survive readable",
        "survive readable, TTS_API_KEY among them",
    )
    if "survive readable, TTS_API_KEY among them" not in text:
        raise AssertionError(
            "step 0's promise sentence no longer reads as this control expects, so it is no longer "
            "measuring the far side of the phrase"
        )
    credentials, plain = fixture_from_env_sample(step0_filters(text)[0])
    promised = _step0_promised_survivors(text)
    if "TTS_API_KEY" not in promised:
        raise AssertionError(
            f"the extractor reads {promised} out of a promise sentence that also names TTS_API_KEY, so a "
            "knob named after 'survive readable' is outside the cross-check and the case below can "
            "report ok while checking half the promise"
        )
    _expect_fail(
        lambda: check_fixture_is_the_repos_own(credentials, plain, text),
        "a step-0 comment whose only promised (withheld) knob sits after 'survive readable'",
    )


def control_runbook_tally_without_the_skip_clause_is_rejected() -> None:
    """The sentence as the runbook wrote it on 2026-11-09: right denominators, no skip clause."""
    stale = (
        "## Next piece of work\nits tally now reads "
        f'"N/{len(LIVE_CASES)} claims checked against the runbook, '
        f'M/{len(CONTROLS)} controls passed"'
    )
    _expect_fail(
        lambda: check_runbook_states_the_tally_the_runner_prints(stale),
        "the runbook's stated tally with the runner's skip clause left out",
    )


def control_narrower_grep_loses_knobs() -> None:
    _expect_fail(
        lambda: check_step0_grep_selects_knobs(NARROWER_GREP_PATTERN),
        "a prefix list that dropped TTS_ and LLM_",
    )


def control_boot_guard_reports_a_skip_not_an_ok() -> None:
    """A wrapper that execs an absolute path makes the PATH notes irrelevant - and then the boot case
    has measured nothing, so it must report SKIPPED, which the runner shows separately, not `ok`."""
    outcome = check_boot_steps_state_the_path(BOOT_FIXTURE_STEP5_UNSTATED, WRAPPER_WITHOUT_EXECVP)
    if outcome != SKIPPED:
        raise AssertionError(
            f"with a wrapper that does not exec a PATH-resolved vllm the boot case returned "
            f"{outcome!r}, and the runner would have printed `ok` for a case that checked nothing"
        )


def control_step5_without_the_note() -> None:
    _expect_fail(
        lambda: check_boot_steps_state_the_path(BOOT_FIXTURE_STEP5_UNSTATED),
        "a runbook where only step 2 states the PATH requirement",
    )
    try:
        check_boot_steps_state_the_path(BOOT_FIXTURE_BOTH_STATED)
    except AssertionError as exc:
        raise AssertionError(
            "the boot guard fails even when both steps state the PATH requirement, so it is "
            f"looking for something else: {exc}"
        )


def control_record_with_unmeasurable_counts() -> None:
    _expect_fail(
        lambda: check_reviewed_range_claims(RECORD_FIXTURE_NO_CHECKABLE_CLAIM),
        "a record whose counts are prose, with no range adjacent to them",
    )


def control_record_with_wrong_counts() -> None:
    _expect_fail(
        lambda: check_reviewed_range_claims(RECORD_FIXTURE_WRONG_COUNTS),
        "a record whose stated counts disagree with git",
    )


def control_record_with_wrong_single_sha_counts_is_rejected() -> None:
    """The other shape a count claim comes in: figures beside ONE sha, which is how a record pins its
    own work. Cycle 25 wrote its own-work figures that way; the pair was true and the sentence about
    the rest of the cycle was false, and nothing read the pair at all, so the next cycle inherited a
    ledger of three commits for a cycle of four. Mutates the live document's own claim rather than a
    hand-written fixture - a synthetic sha would prove only that the pattern matches, not that the
    figures the runbook prints are the ones under guard - and pins the refusal by sha, because
    `_expect_fail` accepts any AssertionError and a red from another half of this case would hide an
    unmeasured pair."""
    text = _handoff_text()
    first = _first_bare_owned_counts_paren(text)
    at, sha = (first[0], first[1]) if first else (None, "")
    if at is None:
        raise AssertionError(
            "the runbook nowhere states counts beside a single sha, so this control cannot mutate one: "
            "the own-work shape has been reworded out of every record, and the half that reads it "
            "should be re-scoped rather than left reporting ok over an empty scan"
        )
    stated = text[at + 1 : text.index(" added", at)]
    mutated = text[:at] + text[at:].replace(f"({stated} added", f"({int(stated) + 1} added", 1)
    if mutated == text:
        raise AssertionError(
            f"the counts beside `{sha}` no longer open with \"({stated} added\", so the substitution "
            "found nothing to change and this control measured nothing"
        )
    try:
        check_reviewed_range_claims(mutated)
    except AssertionError as exc:
        if sha not in str(exc):
            raise AssertionError(
                f"the mutated own-work claim was refused, but not for `{sha}`: {exc}. A refusal from "
                "another half of this case would let the own-work pair go unmeasured while the tally "
                "still prints red"
            )
        return
    raise AssertionError(
        f"the guard reported ok with `{sha}`'s own-work counts moved from {stated} added to "
        f"{int(stated) + 1} added - the figures a record prints beside its own sha are unmeasured again"
    )


def control_own_work_counts_behind_a_stray_backtick_are_rejected() -> None:
    """A stray backtick upstream of an own-work figure must not blind the scanner to it. The owner scan
    first found pointers by PAIRING backticks, and this document is not backtick-balanced - every fenced
    block contributes three and prose carries strays - so every code span downstream of an imbalance was
    mis-tokenised and its counts silently lost their owner (measured 2026-11-10 on the live document:
    the "(106 added / 34 removed)" claim at document line 2173 sits behind 4,355 backticks, an odd count,
    and the paired scan cannot see its owning range there). Stages the same imbalance by hand beside the
    live document's own own-work figure - the figure under test stays one the runbook prints - and
    requires the refusal by sha, because `_expect_fail` accepts any AssertionError."""
    text = _handoff_text()
    first = _first_bare_owned_counts_paren(text)
    if first is None:
        raise AssertionError(
            "the runbook nowhere states counts beside a single sha, so this control cannot stage an "
            "imbalance beside one: the own-work shape has been reworded out of every record"
        )
    at, sha, tok_start, _ = first
    stated = text[at + 1 : text.index(" added", at)]
    moved = text[:at] + text[at:].replace(f"({stated} added", f"({int(stated) + 1} added", 1)
    if moved == text:
        raise AssertionError(
            f"the counts beside `{sha}` no longer open with \"({stated} added\", so the substitution "
            "found nothing to change and this control measured nothing"
        )
    # The stray backtick goes UPSTREAM of the pointer: pairing from there swallows the pointer's own
    # opening backtick, which is exactly how an imbalance in one paragraph de-owns a claim in the next.
    mutated = moved[:tok_start] + "`" + moved[tok_start:]
    try:
        check_reviewed_range_claims(mutated)
    except AssertionError as exc:
        if sha not in str(exc):
            raise AssertionError(
                f"an own-work claim behind a stray backtick was refused, but not for `{sha}`: {exc}. "
                "A refusal raised by the fence walk or another half of this case would hide an "
                "unmeasured pair behind a red tally"
            )
        return
    raise AssertionError(
        f"the guard reported ok with one stray backtick inserted before `{sha}`'s own-work counts and "
        f"those counts moved from {stated} added to {int(stated) + 1} added - pointer ownership is "
        "being derived from paired backticks again, which this document breaks"
    )


def control_own_work_counts_beside_an_ellipsis_truncated_sha_are_rejected() -> None:
    """`95348d9…` is how this document writes a pointer it has already given in full, and a scanner that
    reads the ellipsis as part of the sha cannot resolve it, so the figures printed beside it go
    unmeasured (measured 2026-11-10 at document line 2281: a "(1 added / 1 removed" parenthesis owned by
    "`a3097e8…`" read as unowned). Truncates the live document's own own-work pointer, moves its figure
    by one, and requires the refusal by sha."""
    text = _handoff_text()
    first = _first_bare_owned_counts_paren(text)
    if first is None:
        raise AssertionError(
            "the runbook nowhere states counts beside a single sha, so this control cannot truncate one: "
            "the own-work shape has been reworded out of every record"
        )
    at, sha, _, tok_end = first
    stated = text[at + 1 : text.index(" added", at)]
    truncated = text[: tok_end - 1] + "…" + text[tok_end - 1 :]
    shifted = at + 1  # the inserted ellipsis sits before the parenthesis, so the claim has moved by one
    mutated = truncated[:shifted] + truncated[shifted:].replace(
        f"({stated} added", f"({int(stated) + 1} added", 1
    )
    if mutated == truncated:
        raise AssertionError(
            f"the counts beside `{sha}` no longer open with \"({stated} added\", so the substitution "
            "found nothing to change and this control measured nothing"
        )
    try:
        check_reviewed_range_claims(mutated)
    except AssertionError as exc:
        if sha not in str(exc):
            raise AssertionError(
                f"an own-work claim beside an ellipsis-truncated sha was refused, but not for `{sha}`: "
                f"{exc}. A refusal from another half of this case would let the pair go unmeasured while "
                "the tally still prints red"
            )
        return
    raise AssertionError(
        f"the guard reported ok with `{sha}` written as `{sha}…` and its own-work counts moved from "
        f"{stated} added to {int(stated) + 1} added - a pointer is being matched only in the one form "
        "this cycle happened to print it in"
    )


def control_record_with_moving_endpoint() -> None:
    _expect_fail(
        lambda: check_reviewed_range_claims(RECORD_FIXTURE_MOVING_ENDPOINT),
        "a record that quotes counts against a HEAD endpoint",
    )


def control_moving_commit_count_without_an_anchor_is_rejected() -> None:
    _expect_fail(
        lambda: check_record_counts_name_their_endpoint(RECORD_FIXTURE_MOVING_COMMIT_COUNT),
        "a record that quotes a commit count against a `..HEAD` range and names no measuring sha",
    )
    for label, fixture in (
        ("a count anchored to the sha it was measured at", RECORD_FIXTURE_MOVING_COUNT_ANCHORED),
    ):
        try:
            check_record_counts_name_their_endpoint(fixture)
        except AssertionError as exc:
            raise AssertionError(
                f"the guard rejects {label}, which is re-measurable and should be allowed: {exc}"
            )


def control_count_scope_spelled_stops_at_fifteen_digits_do_not() -> None:
    """Claim 6's scope boundary as behaviour, not as prose: a digit count of any size up to four
    characters next to a `..HEAD` range is policed, and a spelled count above fifteen is not. Cycle 11
    wrote both branches as stopping at fifteen, and the record it wrote in the same breath quotes a
    count of 19 - which is why the boundary is pinned here rather than described there."""
    _expect_fail(
        lambda: check_record_counts_name_their_endpoint(RECORD_FIXTURE_DIGIT_COUNT_ABOVE_FIFTEEN),
        "a record quoting 16 commits against `ab1a0be..HEAD` with no measured-at sha - the digit "
        "branch has no fifteen limit, so the case has to reject it",
    )
    try:
        check_record_counts_name_their_endpoint(RECORD_FIXTURE_SPELLED_COUNT_ABOVE_FIFTEEN)
    except AssertionError as exc:
        raise AssertionError(
            "the guard rejects a spelled count above fifteen, so the branch boundary this control "
            f"pins is gone and the docstring's stated scope is now wrong again: {exc}"
        )


def control_wrapped_claim_is_still_checked() -> None:
    try:
        check_reviewed_range_claims(RECORD_FIXTURE_WRAPPED)
    except AssertionError as exc:
        raise AssertionError(
            "a range and its counts split across a line wrap are not found, so whether a claim "
            f"is guarded depends on where the document wraps: {exc}"
        )


def control_handover_block_counts_without_their_rule_is_rejected() -> None:
    """Claim 8 with both counting rules struck out: the printed counts still match a real
    measurement exactly, so a case that only compared numbers would stay green on a sentence that no
    longer tells anyone which measurement it printed."""
    text = _handoff_text()
    mutated = CAPTURE_COUNT_RULE_RE.sub("at the block boundary", text)
    mutated = PLAIN_COUNT_RULE_RE.sub("somewhere in the runbook", mutated)
    if mutated == text:
        raise AssertionError(
            "neither counting rule appears in the runbook any more, so this control can no longer "
            "delete one - claim 8's sentence has stopped naming how it counts at all"
        )
    _expect_fail(
        lambda: check_handover_block_counts_name_their_rule(mutated),
        "a handover section whose printed block counts name no counting rule beside them",
    )


def control_handover_fence_pointers_that_are_off_by_one_are_rejected() -> None:
    """Claim 8 with every printed fence range moved down one line - the exact drift cycle 14 shipped,
    then re-shipped with the commit that set out to fix it. The ranges still read like the six blocks
    they name, so only a scan of the document can say they no longer hold the fences."""
    text = _handoff_text()
    live = _fence_line_pairs(text)
    if not any(
        len(PAIR_RE.findall(m.group(0))) == len(live)
        for m in PRINTED_FENCE_PAIRS_RE.finditer(text)
    ):
        raise AssertionError(
            "the runbook no longer prints the handover section's fence ranges, so this control can no "
            "longer shift them - claim 8's pointer sentence has been reworded away"
        )
    shifted = PRINTED_FENCE_PAIRS_RE.sub(
        lambda m: re.sub(
            r"(\d{1,4})-(\d{1,4})",
            lambda p: f"{int(p.group(1)) + 1}-{int(p.group(2)) + 1}",
            m.group(0),
        ),
        text,
    )
    _expect_fail(
        lambda: check_handover_block_counts_name_their_rule(shifted),
        "a handover section whose printed fence ranges sit one line off where the document's fences are",
    )


def control_dead_truncated_sha_quoted_on_its_own_is_rejected() -> None:
    """A truncated sha quoted by itself, with the ellipsis and no second endpoint. This is the shape
    cycle 18 actually shipped its dead pointer in - `1f662962…` for `1f62962b…`, one transposed
    character - and the endpoint scan added by 336ca64 read only ranges with two endpoints inside one
    pair of backticks, so the quoting form that carried the defect still reported ok."""
    text = _handoff_text()
    mutated = text.replace("`1f62962…`", "`1f662962…`")
    if mutated == text:
        raise AssertionError(
            "the runbook no longer quotes the live prefix `1f62962…`, so this control can no longer "
            "substitute the dead one - the dangling-quote form it guards has been reworded away"
        )
    _expect_fail(
        lambda: check_reviewed_range_claims(mutated),
        "a truncated sha quoted on its own that names no object in this repository",
    )


def control_reworded_record_header_is_rejected() -> None:
    """Every record-scoped scan gets its paragraphs from `_record_paragraphs`. A cycle that heads its
    record `**Reviewed:**` instead of `**What was reviewed:**` leaves that helper with no spans, and
    each scan then iterates zero paragraphs and prints ok - claim 6 entirely, and claim 4's
    moving-endpoint and unbacked-record halves, while the counts half keeps passing because it scans
    the document rather than the records. No control would have noticed: all eight record fixtures
    embed the header as a literal, so they track the constant only if someone remembers to."""
    text = _handoff_text()
    mutated = text.replace(RECORD_HEADER, "**Reviewed:**")
    if mutated == text:
        raise AssertionError(
            f"the runbook no longer contains {RECORD_HEADER!r}, so this control can no longer reword "
            "it - the record header this file keys on has already been changed"
        )
    _expect_fail(
        lambda: check_record_counts_name_their_endpoint(mutated),
        "a runbook whose record paragraphs the header key can no longer find",
    )
    _expect_fail(
        lambda: check_reviewed_range_claims(mutated),
        "the same runbook, in the case that re-measures what each review covered",
    )


def control_the_newest_record_reworded_out_of_the_key_is_rejected() -> None:
    """The refusal that catches a missing record header catches it only when EVERY header is gone.
    The way a record actually goes missing is narrower and was measured on the live document: reword
    just the newest record's header and the older ones keep matching, the helper still returns spans,
    and the newest record - the range-and-counts map the next cycle reads first - drops out of claim 6
    and out of claim 4's record-scoped halves with the tally line unchanged. So this control rewrites
    one header, not all of them."""
    text = _handoff_text()
    section = _newest_cycle_section(text)
    if section is None:
        raise AssertionError(
            "the document holds no numbered `## Cycle N` heading, so this control has no newest "
            "record to reword - the spine the guard locates records by has been reworded away"
        )
    number, start, _ = section
    at = text.find(RECORD_HEADER, start)
    if at == -1:
        raise AssertionError(
            f"the newest numbered section, `## Cycle {number}`, holds no {RECORD_HEADER!r} header, so "
            "this control cannot reword one - the document already sits in the state the guard refuses"
        )
    mutated = text[:at] + "**What this cycle reviewed:**" + text[at + len(RECORD_HEADER) :]
    _expect_fail(
        lambda: check_reviewed_range_claims(mutated),
        "a runbook whose newest record is headed with a label the key cannot find while the older records match",
    )
    _expect_fail(
        lambda: check_record_counts_name_their_endpoint(mutated),
        "the same runbook, in the case that re-measures each record's counts",
    )


def control_a_subheading_inside_the_newest_cycle_section_is_not_read_as_a_missing_record() -> None:
    """The newest-record refusal has to hold its fire on a document whose record is present. A
    heading of a deeper level sits inside its section, and the record-scoped scans find a labelled
    paragraph wherever it lies, so a record written under a `###` subheading is labelled, found, and
    measured - and the refusal that ended the section at any heading printed that the newest section
    holds no record paragraph while the document sat there with one in it. The same false absence
    comes from the other direction too: a line inside a ``` fence that merely LOOKS like a
    same-or-higher-level heading (every shell comment in this runbook's fenced blocks is a level-1
    heading to a line scan) ends the section just as wrongly, so both shapes are held to passing.
    The walk that skips fenced content trusts the opposite property as well - that every fence it
    toggles on gets closed - and that trust fails the loud way down but the silent way up, so its
    must-fail half is here too: an unclosed fence reworded off the newest record must still be
    refused, not read as a section running to the end of the file with some older record's paragraph
    inside it.
    The must-fail half below keeps the fix from being a mute button: a sibling heading of the same
    level really does end the section, so a record pushed under one is still refused."""
    text = _handoff_text()
    section = _newest_cycle_section(text)
    if section is None:
        raise AssertionError(
            "the document holds no numbered `## Cycle N` heading, so this control has no newest "
            "record to shelter - the spine the guard locates records by has been reworded away"
        )
    number, start, end = section
    at = text.find(RECORD_HEADER, start)
    if at == -1 or at >= end:
        raise AssertionError(
            f"the newest numbered section, `## Cycle {number}`, holds no {RECORD_HEADER!r} paragraph, "
            "so this control has nothing to shelter behind a subheading - the document already sits "
            "in the state the guard refuses"
        )
    line_end = text.index("\n", start) + 1
    sheltering = (
        ("\n### Notes\n\nA subheading between the heading and its record.\n\n",
         "a heading deeper than the cycle heading"),
        ("\n```\n## a heading-shaped line inside a code fence\n```\n\n",
         "a line shaped like a same-or-higher-level heading inside a ``` fence"),
    )
    for inserted, shape in sheltering:
        sheltered = text[:line_end] + inserted + text[line_end:]
        for fn, what in (
            (check_reviewed_range_claims, "the case that re-measures what each review covered"),
            (check_record_counts_name_their_endpoint, "the case that re-measures each record's counts"),
        ):
            try:
                fn(sheltered)
            except AssertionError as exc:
                raise AssertionError(
                    f"{shape} was read as the end of its section, so {what} refused a document whose "
                    f"newest record, `## Cycle {number}`, was present, labelled and about to be "
                    f"scanned: {exc}"
                )
    sibling = "## A sibling section\n\nInserted above the record, where a same-level heading belongs.\n\n"
    pushed = text[:line_end] + sibling + text[line_end:]
    _expect_fail(
        lambda: check_record_counts_name_their_endpoint(pushed),
        "a runbook whose newest record sits below a same-level heading inserted above it, which ends "
        "that section for real",
    )
    # The other trust the fence-aware walk leans on: that every fence it toggles on is closed. Opened
    # above the record and reworded there, an unclosed fence must still be refused - pre-fix it printed
    # ok on both record-scoped claims, because the section end became the end of the document and cycle
    # 16's paragraph (filed below cycle 23, as every older record is) fell inside that span.
    unclosed = text[:line_end] + "```\n# a shell block this record never closes\n" + text[line_end:]
    header_at = unclosed.find(RECORD_HEADER, line_end)
    if header_at == -1:
        raise AssertionError(
            "the newest numbered section holds no record paragraph once an unclosed fence is opened "
            "above it, so this control cannot hand the guard that shape - the document already sits "
            "in the state the guard refuses"
        )
    inverted = (
        unclosed[:header_at]
        + "**What this cycle reviewed:**"
        + unclosed[header_at + len(RECORD_HEADER):]
    )
    for fn, what in (
        (check_reviewed_range_claims, "the case that re-measures what each review covered"),
        (check_record_counts_name_their_endpoint, "the case that re-measures each record's counts"),
    ):
        _expect_fail(
            lambda: fn(inverted),
            f"a runbook whose newest record is reworded AND has an unclosed ``` fence opened above "
            f"it, where {what} could print ok only because an older record's labelled paragraph lies "
            "inside the span the inverted parity produces",
        )


def control_handover_seed_probe_cite_that_stops_short_is_rejected() -> None:
    """Cycle 32's handover paragraph carried `:587-609` for the probe while its own errors paragraph
    named `:603-621` for the same block - one window 16 lines early, one one line short of the last
    line the probe runs. A cite that overlaps the probe without covering it is the shape both got
    wrong, so each boundary is cut here by one line and the guard has to refuse each."""
    text = _handoff_text()
    extent = _seed_probe_extent()
    if extent is None:
        raise AssertionError(
            f"the seed-honour probe is gone from {PROBE_SCRIPT.relative_to(REPO_ROOT)}, so this control "
            "has no extent to cut - the live case reports a skip, and this one has to say so too"
        )
    span = _handover_paragraph(text)
    if span is None:
        raise AssertionError(
            "the live document's newest record holds no handover paragraph, so this control has nothing "
            "to mutate: the cite is unmeasured, not passed"
        )
    first, last = extent
    covering = [
        (a, b, s, e)
        for a, b, s, e in _ranges_attributed_to(text[span[0] : span[1]], "voice_design_ab_test.py")
        if a <= first and b >= last
    ]
    if not covering:
        raise AssertionError(
            f"the newest handover paragraph cites no range covering the probe ({first}-{last}), so no "
            "shortened cite can be staged against it: fix the paragraph, and this control gets its "
            "fail-before back"
        )
    _, _, span_start, span_end = covering[0]
    check_handover_seed_probe_cite(text)  # the legal paragraph has to pass, or the case over-fires
    for bad in ((first, last - 1), (first - 1, last - 1), (first + 1, last)):
        mutated = f":{bad[0]}-{bad[1]}"
        patched = text[: span[0] + span_start] + "`" + mutated + "`" + text[span[0] + span_end :]
        _expect_fail(
            lambda: check_handover_seed_probe_cite(patched),
            f"a handover paragraph citing the seed probe at `{mutated}`, which stops inside the probe "
            f"block at {first}-{last}",
        )


def _expect_fail(fn, description: str) -> None:
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError(
        f"the guard reported ok against {description}, which it is supposed to reject - the "
        "protection that fix bought is gone"
    )


LIVE_CASES = [
    ("step 0 redaction keeps count knobs, withholds credentials", live_step0_redaction),
    ("step 0 grep (real grep -E) captures every knob the runbook reads from it", live_step0_grep_selection),
    ("both boot steps state the PATH the wrapper's execvp needs", live_boot_path_notes),
    ("every backticked sha and range in the document names a real object, and the ones beside counts match git", live_range_claims),
    ("the redaction fixture is `.env_sample`'s own name set, and it has teeth", live_fixture_is_the_repos_own),
    ("no record quotes a commit count at an endpoint that cannot be re-measured", live_record_counts_name_their_endpoint),
    ("the runbook states the tally line this file's runner prints, skip clause included", live_runbook_tally_shape),
    ("the handover block's printed line counts match a re-measurement, rule named beside them", live_handover_block_counts),
    ("the seed-probe cite the newest handover paragraph prints covers the probe the script runs", live_handover_seed_probe_cite),
]

CONTROLS = [
    ("control: pre-fix credential filter is rejected", control_previous_sed_withholds_a_count),
    ("control: hand-written credential fixture is rejected", control_handwritten_credential_fixture_is_rejected),
    ("control: a promised survivor the filter withholds is rejected", control_step0_promised_survivor_that_is_withheld_is_rejected),
    ("control: a promised survivor named after the phrase is still caught", control_promised_knob_named_after_the_phrase_is_still_caught),
    ("control: a stated tally with no skip clause is rejected", control_runbook_tally_without_the_skip_clause_is_rejected),
    ("control: narrowed grep prefix list is rejected", control_narrower_grep_loses_knobs),
    ("control: step 5 without the PATH note is rejected", control_step5_without_the_note),
    ("control: a wrapper that needs no PATH reports a skip, not an ok", control_boot_guard_reports_a_skip_not_an_ok),
    ("control: unmeasurable record counts are rejected", control_record_with_unmeasurable_counts),
    ("control: record counts disagreeing with git are rejected", control_record_with_wrong_counts),
    ("control: a record's own-work counts beside one sha, moved by one, are rejected by name", control_record_with_wrong_single_sha_counts_is_rejected),
    ("control: an own-work count behind a stray backtick is still rejected by name", control_own_work_counts_behind_a_stray_backtick_are_rejected),
    ("control: an own-work count beside an ellipsis-truncated sha is still rejected by name", control_own_work_counts_beside_an_ellipsis_truncated_sha_are_rejected),
    ("control: a HEAD endpoint quoted with counts is rejected", control_record_with_moving_endpoint),
    ("control: an unanchored HEAD commit count is rejected", control_moving_commit_count_without_an_anchor_is_rejected),
    ("control: spelled counts stop at fifteen, digit counts do not", control_count_scope_spelled_stops_at_fifteen_digits_do_not),
    ("control: a claim split by a line wrap is still checked", control_wrapped_claim_is_still_checked),
    ("control: block counts with no counting rule named beside them are rejected", control_handover_block_counts_without_their_rule_is_rejected),
    ("control: fence-line pointers one line off the document's fences are rejected", control_handover_fence_pointers_that_are_off_by_one_are_rejected),
    ("control: a handover cite that stops inside the seed probe is rejected", control_handover_seed_probe_cite_that_stops_short_is_rejected),
    ("control: a dead truncated sha quoted on its own is rejected", control_dead_truncated_sha_quoted_on_its_own_is_rejected),
    ("control: a reworded record header is rejected, not read as no records", control_reworded_record_header_is_rejected),
    ("control: the newest record reworded out of the key is rejected, not skipped", control_the_newest_record_reworded_out_of_the_key_is_rejected),
    ("control: a nested heading, a fenced heading-shaped line or an unclosed fence does not hide the newest record", control_a_subheading_inside_the_newest_cycle_section_is_not_read_as_a_missing_record),
    ("this file's docstring agrees with LIVE_CASES", check_docstring_matches_the_live_cases),
]


def main() -> None:
    results = []
    for label, fn in LIVE_CASES + CONTROLS:
        try:
            outcome = fn()
        except Exception as exc:  # noqa: BLE001 - report every failure, don't mask it
            results.append((label, False))
            print(f"  FAIL  {label}: {exc}")
            continue
        if outcome == SKIPPED:
            results.append((label, "skip"))
            print(f"  skip  {label}: the code this case guards no longer applies, so it measured nothing")
        else:
            results.append((label, True))
            print(f"  ok    {label}")

    live_results = results[: len(LIVE_CASES)]
    live_skipped = sum(1 for _, state in live_results if state == "skip")
    live_passed = sum(1 for _, state in live_results if state is True)
    control_passed = sum(1 for _, state in results[len(LIVE_CASES):] if state is True)
    skip_note = f" ({live_skipped} skipped)" if live_skipped else ""
    print(
        f"\n{live_passed}/{len(LIVE_CASES)} claims checked against the runbook{skip_note}, "
        f"{control_passed}/{len(CONTROLS)} controls passed"
    )
    if live_passed + live_skipped != len(LIVE_CASES) or control_passed != len(CONTROLS):
        sys.exit(1)
    print("All handoff runbook claim cases and controls passed.")


if __name__ == "__main__":
    main()
