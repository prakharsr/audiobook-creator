"""
Offline guard for the five claims about the rewritten WP-B runbook that the GPU run consumes
verbatim.

No GPU and no LLM call: this reads docs/prerelease_productionize_implementation_handoff.md,
EXECUTES the two shell filters its step 0 records with the same binaries the block runs on the
box (real `grep -E` and real `sed -E`, not Python's regex engine), checks that BOTH boot steps
say the venv must be on PATH, and checks that the rewritten doc still holds the section
headings the operator navigates by and carries no line-number pointer into a document. It
exists because the runbook is executed by hand on the maintainer's box and read back by agent
sessions that cannot open .env at all (the sandbox denies **/.env), so step 0's snapshot is
the only .env evidence any later session gets.

Run from the repo root:  .venv/bin/python tests/test_handoff_runbook_claims.py

The five claims (CONTROLS below re-check each guard against a patched document that MUST fail
it, so a guard that has lost its bite cannot report ok; where a refusal can itself fire on a
legal document, the control for it hands the guard that document too and requires it to pass,
so over-firing is measured as well as under-firing):
  1. Step 0's redaction keeps the knobs   - the credential filter must withhold names that
     the provenance needs                    ARE credentials and must not withhold names that
                                           merely contain a credential word: the provenance
                                           bundle the baseline render has to record (plan 6.7)
                                           includes QWEN3_TTS_MAX_NEW_TOKENS, which is a count.
  2. Step 0's grep selects every knob the  - the engine choice (TTS_MODEL), the deploy profile,
     runbook reads off the snapshot, and     the memory fractions, both stage concurrency caps,
     every one of those names exists         the two batch caps and both server URLs are decided
                                             only by this file, so a prefix list that stops
                                             matching one of them leaves the run blind. The list
                                             is fed to grep as its own stdin, so each name is
                                             also required to be defined in .env_sample.
  3. Both boot steps say the venv must be  - scripts/serve_qwen3_tts.py ends in os.execvp("vllm",
     on PATH                                 ...), so .venv/bin/python boots only if .venv/bin
                                           is on PATH; the wrapper's own error message blames
                                           the install, not the activation, and that costs a
                                           GPU boot either way it goes wrong.
  4. The redaction fixture is `.env_sample`'s - a hand-written list passed green while inventing
     own names, has teeth, and keeps what      two names this repo never defined and leaving out
     step 0's comment promises survive         a real one, so the filter was tested against
                                            names it never meets and a whole prefix went
                                            untested. The names are now derived, so the
                                            identity half is true by construction: what gives
                                            the case bite is the teeth conditions and the
                                            cross-check against the knobs step 0's own comment
                                            promises stay readable.
  5. The doc holds the four headings the    - the rewrite moved the per-session record into the
     operator navigates by and carries no     commit messages, and a guard may no longer assert
     line-number pointer into a `.md` file    on document wording or dated readings: what
                                            stays is structural - the headings a session
                                            jumps to - plus the ban on `name.md:NN` cites and
                                            "at line N" / "lines N-M" phrases aimed at a `.md`
                                            file, whose numbers expire under the next edit
                                            above them. Code cites (`file.py:123`) stay legal.

The filter is taken from the document, not restated here: a guard that carried its own copy
would keep passing after the runbook's own line changed. So are the two fixture sets (claims 1
and 4): they are built from `.env_sample` - tracked and readable, unlike `.env` - through the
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
# the control below can show that the derived fixture is what makes claim 4 bite.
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

# Every knob the runbook says it reads out of env_snapshot.txt: the engine path (TTS_MODEL), the
# profile, the two memory fractions, the two stage-0/1 concurrency caps, the reference-clip and
# render batch caps, and both server URLs. Case 2 now cross-checks these names against
# .env_sample, because they are fed to grep as their own stdin and a stale name matches itself.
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


def _handoff_text() -> str:
    if not HANDOFF.exists():
        raise AssertionError(f"{HANDOFF.relative_to(REPO_ROOT)} is missing")
    return HANDOFF.read_text(encoding="utf-8")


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
    # The stdin above is the list itself, so grep cannot tell whether these names exist: only
    # .env_sample can. Without this half, an invented or renamed knob passes while a real knob
    # that stopped being defined goes unnoticed.
    defined = env_sample_definitions()
    undefined = sorted(name for name in KNOBS_THE_RUN_READS if name not in defined)
    if undefined:
        raise AssertionError(
            f"the runbook's knob list asserts it reads {undefined}, which .env_sample never "
            "defines: the list is fed to grep as its own stdin, so a stale or invented name "
            "matches itself here, and a knob really renamed in .env_sample would slip through "
            "the same way."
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


# --- Claim 5: the doc's own shape: the headings it navigates by, no pointers into docs -------

# A guard may assert on code, config, prompts and the command blocks the operator types - never on
# a document's wording, its line counts, or dated readings taken from it. With the per-session
# record moved into the commit messages, what is left worth pinning about the doc is structure:
# the four section headings the operator and the next session jump to, and the ban on writing a
# line number into a citation of a .md file. The doc's opening paragraph says line numbers are not
# written into it, but that is prose and this case does not read prose - it reads the pointers.
DOC_HEADINGS = (
    "## What is done",
    "## What is left",
    "## Waiting on you",
    "## Next piece of work",
)
# A markdown line-number pointer into a document: `name.md:NN` backticked into a sentence. The
# code-cite style `file.py:NN` is deliberately NOT in this pattern: a pointer into code is re-
# measurable against the tree this very file is versioned with, a pointer into a doc is not.
DOC_POINTER_RE = re.compile(r"`[A-Za-z0-9_./-]+\.md:[0-9]+`")
# The same pointer as prose. The range form ("lines 77-80") fires on its own; the single-number
# form has to be attributed by a preposition ("at line 2173", "on lines 12"), so ordinary words -
# "line numbers are not written", "a line short", "line 46 is blank" - cannot trip it.
DOC_LINE_PHRASE_RE = re.compile(
    r"(?i)(?:\b(?:at|on|in|from|around|near)\s+lines?\s+\d{1,4}\b"
    r"|\blines?\s+\d{1,4}\s*[—–-]\s*\d{1,4}\b)"
)
# A phrase is a DOCUMENT pointer only when a `.md` file is named next to it; a line reading out of
# `scripts/serve_qwen3_tts.py:214` or a profile YAML is a code or config reading and stays legal.
MD_FILE_TOKEN_RE = re.compile(r"[A-Za-z0-9_./-]+\.md\b")
# How far from the phrase the `.md` name may sit and still own it: long enough for the doc's wrapped
# sentences, short enough that the `.md` file lists (untracked files, the git-log command) cannot
# sweep an unrelated number into the ban.
MD_PHRASE_WINDOW = 200


def check_doc_headings_and_no_doc_pointers(text: str) -> None:
    """The rewritten status board has to hold the four section headings a session navigates by, and
    it has to hold no line-number pointer into a document. Both halves guard the same failure from
    two sides: a `name.md:NN` cite or an "at line N" / "lines N-M" reading is true only until the
    next edit above the cited line, and inside a document there is no git and no `git show` to
    re-measure it against - unlike a `file.py:NN` cite, which the next session CAN re-open. The
    heading half is what is left of the old document-integrity coverage that still has a subject:
    section headings are stable structure, the per-cycle spine and its tallies were dated prose."""
    missing = [h for h in DOC_HEADINGS if re.search(rf"(?m)^{re.escape(h)}\s*$", text) is None]
    if missing:
        raise AssertionError(
            f"{HANDOFF.relative_to(REPO_ROOT)} no longer holds the section heading(s) {missing} on a "
            "line of their own: 'What is done', 'What is left', 'Waiting on you' and 'Next piece of "
            "work' are how the operator finds the six steps and how the next session finds what is "
            "already closed - a renamed or merged section leaves the reader at the top of a 600-line "
            "status board with nothing to jump to."
        )
    pointers = sorted(set(DOC_POINTER_RE.findall(text)))
    if pointers:
        raise AssertionError(
            f"the doc now cites line numbers inside a document: {pointers}. A `name.md:NN` pointer "
            "dies with the first edit above the cited line - it lands the next session in unrelated "
            "prose, and nothing re-measures a pointer into a doc the way `git show` re-measures one "
            "into code. Cite the heading or symbol instead."
        )
    for hit in DOC_LINE_PHRASE_RE.finditer(text):
        window = text[max(0, hit.start() - MD_PHRASE_WINDOW) : hit.end() + MD_PHRASE_WINDOW]
        named = MD_FILE_TOKEN_RE.search(window)
        if named:
            raise AssertionError(
                f'the doc says "{hit.group(0).strip()}" while naming `{named.group(0)}` within '
                f'{MD_PHRASE_WINDOW} characters: an "at line N" / "lines N-M" reading into a `.md` '
                "file is a dated measurement, not a navigable pointer - the number was true when it "
                "was written and expires under every later edit above it, and a line count over a "
                "document is exactly the guard subject this repo's rule retired."
            )


def check_docstring_matches_the_live_cases() -> None:
    """The header says how many claims this guard checks; it has to agree with the code, or the
    next agent adds a case that exists or skips one that does not."""
    docstring = __doc__ or ""
    stated = re.findall(
        r"\b(one|two|three|four|five)\b(?=\s+(?:claims|cases))",
        docstring,
    )
    digits = re.findall(r"(\d+)\s+(?:claims|cases)", docstring)
    if not stated and not digits:
        raise AssertionError(
            "this file's docstring no longer states how many claims it guards, so nothing keeps "
            "that number in step with LIVE_CASES"
        )
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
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


# The claims the GPU run consumes.
def live_step0_redaction() -> None:
    grep_pattern, sed_program = step0_filters(_handoff_text())
    credentials, plain = fixture_from_env_sample(grep_pattern)
    check_step0_redaction(grep_pattern, sed_program, credentials, plain)


def live_step0_grep_selection() -> None:
    check_step0_grep_selects_knobs(step0_filters(_handoff_text())[0])


def live_boot_path_notes() -> str | None:
    return check_boot_steps_state_the_path(_handoff_text())


def live_fixture_is_the_repos_own() -> None:
    credentials, plain = fixture_from_env_sample(step0_filters(_handoff_text())[0])
    check_fixture_is_the_repos_own(credentials, plain)


def live_doc_headings_and_no_doc_pointers() -> None:
    check_doc_headings_and_no_doc_pointers(_handoff_text())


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


def control_doc_shape_refuses_an_injected_doc_pointer() -> None:
    """Claim 5's bite in both directions. The live doc has to pass the case (the live case says so
    too, but the control pins it so a green run cannot rest on a check that quietly never fired);
    an injected legal `file.py:42` code cite must still pass, because the runbook cites code by
    line constantly and a case that bans those would be refused by the operator, not obeyed; and
    each banned shape - an injected `something.md:42`, an "at line 77" reading that names a `.md`
    file, a section heading reworded out of the nav set - has to be refused."""
    text = _handoff_text()
    check_doc_headings_and_no_doc_pointers(text)  # the live doc has to pass, or the case over-fires

    legal = text + "\n\nRead `scripts/serve_qwen3_tts.py:42` before the boot step.\n"
    try:
        check_doc_headings_and_no_doc_pointers(legal)
    except AssertionError as exc:
        raise AssertionError(
            "the doc-shape case refused an injected `scripts/serve_qwen3_tts.py:42` code cite, so "
            f"it is banning the cite style the runbook is written in, not just doc pointers: {exc}"
        )

    injected = text + "\n\nAs `docs/something.md:42` shows.\n"
    _expect_fail(
        lambda: check_doc_headings_and_no_doc_pointers(injected),
        "a doc carrying an injected `something.md:42` line-number pointer into a document",
    )

    phrase = text + "\n\nSee `docs/some_plan.md`, at line 77.\n"
    _expect_fail(
        lambda: check_doc_headings_and_no_doc_pointers(phrase),
        'a doc carrying an injected "at line 77" reading attributed to a `.md` file',
    )

    renamed = text.replace("## Waiting on you", "## Waiting on you all", 1)
    if renamed == text:
        raise AssertionError(
            "the live doc no longer has a '## Waiting on you' heading, so this control cannot "
            "reword one - the heading half of the case has already lost its subject"
        )
    _expect_fail(
        lambda: check_doc_headings_and_no_doc_pointers(renamed),
        "a doc whose 'Waiting on you' section heading was reworded away",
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
    ("the redaction fixture is `.env_sample`'s own name set, and it has teeth", live_fixture_is_the_repos_own),
    ("the doc holds its four headings and no line-number pointer into a .md file", live_doc_headings_and_no_doc_pointers),
]

CONTROLS = [
    ("control: pre-fix credential filter is rejected", control_previous_sed_withholds_a_count),
    ("control: hand-written credential fixture is rejected", control_handwritten_credential_fixture_is_rejected),
    ("control: a promised survivor the filter withholds is rejected", control_step0_promised_survivor_that_is_withheld_is_rejected),
    ("control: a promised survivor named after the phrase is still caught", control_promised_knob_named_after_the_phrase_is_still_caught),
    ("control: narrowed grep prefix list is rejected", control_narrower_grep_loses_knobs),
    ("control: step 5 without the PATH note is rejected", control_step5_without_the_note),
    ("control: a wrapper that needs no PATH reports a skip, not an ok", control_boot_guard_reports_a_skip_not_an_ok),
    ("control: an injected doc pointer, a doc-line phrase or a reworded heading is rejected", control_doc_shape_refuses_an_injected_doc_pointer),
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
