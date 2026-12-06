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

Offline guard for the five claims about the rewritten WP-B runbook that the GPU run consumes
verbatim.

No GPU and no LLM call: this reads docs/prerelease_productionize_implementation_handoff.md,
EXECUTES the two shell filters its step 0 records with the same binaries the block runs on the
box (real `grep -E` and real `sed -E`, not Python's regex engine), checks that BOTH boot steps
say the venv must be on PATH, and bans a line-number pointer into a `.md` file. It exists
because the runbook is executed by hand on the maintainer's box and read back by agent sessions
that cannot open .env at all (the sandbox denies **/.env), so step 0's snapshot is the only .env
evidence any later session gets.

What is deliberately NOT guarded is that document's wording. This file used to pin step 0's
promise sentence - two controls carried it as a `.replace()` needle and had to be re-edited
whenever the sentence was reworded - and the four section headings the operator navigates by.
Both were cut on 2026-11-27, each measured first: rewording the promise sentence reddened two
cases, and rewording one heading reddened two more, on a document whose text moves every cycle.
The same day the extraction lost its last sentence needle: step 0 used to be found by the words
"capture the live .env" and searched forward from there with no bound, which both reddened the
two step-0 cases when that comment was reworded and read a filter assembled from two different
command blocks when the block itself changed. Step 0 is now found by the pipeline it runs - one
pipeline carrying its own `grep -E`, its own `sed -E` and a write to the snapshot file - after
backslash continuations are folded and a line's `&&`, `||` and `;`-joined command list is split, so
neither a neighbouring fence, nor a neighbouring step in the SAME fence, nor a neighbouring
pipeline on the SAME line can lend it a half. Four controls hold the four ways that went wrong:
`control_step0_filters_cannot_pair_two_blocks` (halves from two fences),
`control_snapshot_filters_never_pair_two_commands` (halves from two commands in one fence - the
live snapshot fence holds steps 0, 1, 1c and 2, so fence-bounding alone left that open, measured
2026-11-27), `control_snapshot_pipelines_on_one_line_are_read_apart` (halves from two pipelines
folded onto one line, measured 2026-11-27) and `control_extraction_survives_a_reworded_comment_line`.
Two more hold what that extraction reads rather than how it is found:
`control_a_joiner_inside_a_quoted_program_does_not_split` (a `;` sitting inside a quoted program, in
single *and* double quotes - without quote tracking the step stops looking like a filter at all and
the guard checks one snapshot step fewer, silently) and
`control_definitions_outside_the_plain_shape_are_invisible_to_both_sides` (step 0's grep, this file's
name reader and the app's own `python-dotenv` all keying on one shape, in both directions).
A test speaks for the
shipped system - behaviour, config, prompts, and the command blocks an operator actually types -
and a needle sentence turns every later edit of that text into a red run nobody broke. The number
of cases in this file is likewise no longer a test subject: that count lived in prose, and the
count that runs is `LIVE_CASES`.

Run from the repo root:  .venv/bin/python tests/test_handoff_runbook_claims.py

The five claims (CONTROLS below run each guard against the documents and inputs it must refuse -
and, where a refusal can itself fire on a legal document, against that document too, requiring it
to pass, so over-firing is measured as well as under-firing, and against the input where a check
stops applying, where it must report SKIPPED rather than ok, so a guard that has lost its bite
cannot report ok):
  1. Every snapshot filter withholds  - the credential filter must withhold names that
     credentials and keeps counts       the provenance needs and must not withhold names that
                                       merely contain a credential word: the provenance
                                       bundle the baseline render has to record (plan 6.7)
                                       includes QWEN3_TTS_MAX_NEW_TOKENS, which is a count.
                                       Every filter the runbook ships is checked, not just step
                                       0's: any of them can print a key into the log directory.
  2. Step 0's grep selects every knob the  - the engine choice (TTS_MODEL), the deploy profile,
     runbook reads off the snapshot, and     the memory fractions, both stage concurrency caps,
     every one of those names exists         the two batch caps, both server URLs and every name
                                             that reaches char_id_fingerprint are decided only by
                                             that file, so a filter that stops selecting one
                                             leaves the run blind. The list is fed to grep as its
                                             own stdin, so each name is also required to be
                                             defined in .env_sample - that half is what can go
                                             stale, since the shipped grep selects everything.
  3. Each boot command puts .venv/bin      - scripts/serve_qwen3_tts.py ends in os.execvp("vllm",
     first on PATH                           ...), so a .venv/bin/python line typed in a shell
                                           that never activated the venv dies on "vllm executable
                                           not found on PATH", and that message blames the
                                           install. Checked on the command the operator pastes,
                                           not on a comment that can only mention it: the needle
                                           is a PATH assignment leading with the venv, which no
                                           sentence - assertion, denial or unrelated mention -
                                           can satisfy.
  4. The redaction fixture is `.env_sample`'s - a hand-written list passed green while inventing
     own names, and it has teeth.           two names this repo never defined and leaving out
                                            a real one, so the filter was tested against
                                            names it never meets and a whole prefix went
                                            untested. The names are derived now, so that half
                                            is true by construction and cannot fail; what
                                            gives the case content is the teeth conditions -
                                            at least one credential and one plain knob reach
                                            the filter, and one plain knob shares a credential
                                            word - because a fixture that stopped holding
                                            either would let claim 1 report ok having withheld
                                            and kept nothing.
  5. The doc carries no line-number        - a `name.md:NN` cite, and an "at line N" / "lines
     pointer into a `.md` file                N-M" reading aimed at a `.md` file, are true only
                                             until the first edit above the cited line, and
                                             inside a document there is no `git show` to
                                             re-measure them against. Code cites (`file.py:123`)
                                             stay legal - the next session can open that file.
                                             The section headings this case also pinned are
                                             navigation for a reader, not a property of the
                                             shipped system, so they are now nobody's test.

The filter is taken from the document, not restated here: a guard that carried its own copy
would keep passing after the runbook's own line changed. So are the two fixture sets (claims 1
and 4): they are built from `.env_sample` - tracked and readable, unlike `.env` - through the
document's own grep, so a knob or credential the repo adds is covered the moment it lands.
"""

from __future__ import annotations

import re
import subprocess
import sys
from io import StringIO
from pathlib import Path

# The app's own reader for `.env`, used here to decide which spellings of a name are live. It is a
# locked runtime dependency (`pyproject.toml`, `uv.lock`), so the guard and the shipped code parse the
# file with the same grammar rather than with a hand-written guess at it.
from dotenv import dotenv_values

REPO_ROOT = Path(__file__).resolve().parent.parent
# Running this file as a script puts ITS directory, not the repo root, on `sys.path`, so the root is
# inserted explicitly before the settings import — the same bootstrap the `scripts/qa` probes use.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from utils.llm_settings import GUARD_SUBPROCESS_TIMEOUT  # noqa: E402

HANDOFF = REPO_ROOT / "docs" / "prerelease_productionize_implementation_handoff.md"
SERVE_WRAPPER = REPO_ROOT / "scripts" / "serve_qwen3_tts.py"

ENV_SAMPLE = REPO_ROOT / ".env_sample"

# Step 0's rule: a value is withheld only when the name's last component is a credential word.
# The limit is the naming convention, and no case here can police it: a secret named outside the
# convention - a `QWEN3_TTS_BEARER`, say - is one both the runbook's sed and this regex let through,
# so the case prints ok while the snapshot carries the value in cleartext, and an operator who
# redacted such a name in the sed would instead redden the keeps-non-credential-knobs half.
# Measured 2026-11-28 over `.env_sample` with the filter step 0 now ships: 6 credentials withheld,
# 58 knobs kept, every credential today named `*_API_KEY`. Step 0 greps every defined name, so that
# convention now stands in front of every line of the snapshot, not the 45 the old prefix list let
# through - widening what reaches the log dir is a decision about this line.
CREDENTIAL_NAME_RE = re.compile(r"(?:\A|[A-Z0-9_]+_)(?:KEY|TOKEN|SECRET|PASSWORD)\Z")
# The substring a count knob can share with a credential (MAX_NEW_TOKENS) without being one.
CREDENTIAL_SUBSTRING_RE = re.compile(r"KEY|TOKEN|SECRET|PASSWORD")


# The one shape this file and step 0 share: a name at column 0 with its `=` immediately after it.
# `control_definitions_outside_the_plain_shape_are_invisible_to_both_sides` holds that step 0's own
# grep selects exactly this shape and no more, so neither side can move to a wider or narrower one
# without reddening that control; the app's reader honours more of it, which is the limit the runbook
# states and that control pins from the parser too.
ENV_DEFINITION_RE = re.compile(r"(?m)^([A-Z0-9_]+)=(.*)$")


def env_sample_definitions() -> dict[str, str]:
    """Every NAME=value that `.env_sample` defines. `.env` is read-denied in this sandbox; the
    sample is tracked, so it is the list of names the block can actually meet."""
    if not ENV_SAMPLE.exists():
        raise AssertionError(
            f"{ENV_SAMPLE.relative_to(REPO_ROOT)} is missing, so no fixture can say what `.env` holds"
        )
    return dict(ENV_DEFINITION_RE.findall(ENV_SAMPLE.read_text(encoding="utf-8")))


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

# Every knob whose live value this run has to be able to name afterwards: the engine path
# (TTS_MODEL), the profile, the two memory fractions, the two stage-0/1 concurrency caps, the
# reference-clip and render batch caps, both server URLs, and EVERY name that reaches
# `char_id_fingerprint` from env (utils/character_extraction_llm.py's payload, whose values come
# from utils/llm_settings.py): the five size and threshold names, NO_THINK_MODE, the three
# reasoning/schema flags, the five sampling names, and LLM_TIMEOUT. The last three families are in
# the hash only indirectly - the payload embeds `build_model_settings` twice (utils/llm_utils.py),
# and that dict carries temperature, top_p, timeout and an extra_body holding top_k, min_p,
# repetition_penalty and the thinking flag - which is why they went unlisted once: nothing names
# them beside the payload. They belong here because the fingerprint is the only thing that
# invalidates a stale character map and no session can open .env.
#
# Step 0 greps every defined name, so the snapshot's completeness does NOT depend on this list;
# what the list does is assert, which is the half that can go stale: the defined-name cross-check
# below (case 2, against .env_sample, because these names are fed to grep as their own stdin and a
# stale name matches itself) reddens when one of them stops existing. Measured 2026-11-28 with the
# nine sampling and reasoning names absent: renaming LLM_TOP_K in `.env_sample` left this file
# green, so a hashed input could vanish with nobody to notice. What the list cannot do is grow
# itself: a name a *later* edit to the payload adds never enters it, so this half can only lose
# names, never gain them - the cross-check proves every name here is defined, never that this list
# is complete. A new input needs a line here by hand until something reads the payload mechanically.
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
    "MAX_BATCH_TOKENS",
    "MAX_CONTEXT_TOKENS_PER_DIRECTION",
    "MAX_CONTEXT_LINES",
    "NAME_MAX_EDIT_DISTANCE",
    "NAME_ABBREVIATION_MIN_TOKEN_LENGTH",
    "NO_THINK_MODE",
    "LLM_SCHEMA_REASONING_FIELDS",
    "LLM_REASONING_EFFORT",
    "LLM_REASONING_EFFORT_SPEAKER_MATCHING",
    "LLM_TEMPERATURE",
    "LLM_TOP_P",
    "LLM_TOP_K",
    "LLM_MIN_P",
    "LLM_REPETITION_PENALTY",
    "LLM_TIMEOUT",
]

# The filter as step 0 carried it before the 2026-11-09 fix: a credential word ANYWHERE in the
# name withheld the value, which silently swallowed QWEN3_TTS_MAX_NEW_TOKENS. Kept here so the
# guard can show that case 1 actually bites, after the fact and in this file.
PREVIOUS_SED_PROGRAM = (
    r"s/^([A-Za-z0-9_]*(KEY|TOKEN|SECRET|PASSWORD)[A-Za-z0-9_]*)=.*/\1=<value withheld>/"
)

# A prefix list that dropped TTS_ and LLM_ - what case 2 must catch.
NARROWER_GREP_PATTERN = "^(QWEN3_TTS|VOICE_DESIGN_)"

# A runbook in which only step 2's command carries the PATH prefix: the shape where the step-5 boot
# still depends on a shell the operator set up earlier, which is what shipped until 2026-11-09 (step 5
# inherited the requirement from a sentence in step 2's comment) and what the case must still refuse.
# Neither step's comment is what decides: step 5's comment outright DENIES the requirement, so the
# failure it produces can only come from its own command line.
BOOT_FIXTURE_STEP5_UNPREFIXED = '''
```
# 2. boot the VoiceDesign role - the wrapper ends in os.execvp("vllm", ...)
PATH="$PWD/.venv/bin:$PATH" .venv/bin/python scripts/serve_qwen3_tts.py voicedesign
```
```
# 5. stop the VoiceDesign server, boot the base role - this one needs no PATH at all
.venv/bin/python scripts/serve_qwen3_tts.py base
```
'''

# A wrapper that execs an absolute path: then the PATH prefixes are the stale thing, and the boot
# case has stopped measuring the runbook. The control below insists the runner is told so.
WRAPPER_WITHOUT_EXECVP = 'def serve(argv):\n    os.execv("/opt/vllm/bin/vllm", argv)\n'

BOOT_FIXTURE_BOTH_PREFIXED = '''
```
# 2. boot the VoiceDesign role - the wrapper ends in os.execvp("vllm", ...)
PATH="$PWD/.venv/bin:$PATH" .venv/bin/python scripts/serve_qwen3_tts.py voicedesign
```
```
# 5. stop the VoiceDesign server, boot the base role
PATH="$PWD/.venv/bin:$PATH" .venv/bin/python scripts/serve_qwen3_tts.py base
```
'''

# A comment-only runbook: both steps state the requirement in prose, exactly as the runbook did
# until 2026-11-28, and neither command carries it. The pre-fix claim 3 passed this - its needle
# was `PATH|activate|venv/bin on` over the whole region, so the prose was the subject. It fails now.
BOOT_FIXTURE_NOTE_ONLY = '''
```
# 2. boot the VoiceDesign role - activate the venv or put .venv/bin on PATH first
.venv/bin/python scripts/serve_qwen3_tts.py voicedesign
```
```
# 5. stop the VoiceDesign server, boot the base role - same venv-on-PATH requirement as step 2
.venv/bin/python scripts/serve_qwen3_tts.py base
```
'''


def _handoff_text() -> str:
    if not HANDOFF.exists():
        raise AssertionError(f"{HANDOFF.relative_to(REPO_ROOT)} is missing")
    return HANDOFF.read_text(encoding="utf-8")


_FENCED_BLOCK_RE = re.compile(r"^```[^\n]*\n(.*?)^```", re.MULTILINE | re.DOTALL)
SNAPSHOT_TARGET = "env_snapshot.txt"


def _fenced_blocks(text: str) -> list[str]:
    """The contents of every fenced block, in document order: the text an operator pastes."""
    return [match.group(1) for match in _FENCED_BLOCK_RE.finditer(text)]


def snapshot_filter_blocks(text: str) -> list[str]:
    """The fenced blocks that write SNAPSHOT_TARGET: the fences a snapshot step can sit in.

    Membership is decided per *command*, not per fence (`snapshot_filter_commands`), because a
    runbook fence holds several steps - the live snapshot fence carries steps 0, 1, 1c and 2 - so a
    fence that names the target says only where to look, not which command is the filter. The
    controls splice doctored steps into one of these fences, which is what they are for.

    The fence used to be the unit of extraction, and before that a sentence of step 0's own comment
    was, searched forward from there with no bound. Both were measured wrong on 2026-11-27, on
    doctored copies of the runbook: with step 0's `sed` line removed, the unbounded search paired
    step 0's grep with the next block's sed and returned a pipeline the runbook tells nobody to run
    (and the cases then asserted about that fiction and passed); rewording the comment sentence
    alone, commands untouched, reddened both step-0 cases; and the fence-level reader that replaced
    it still took the first `grep -E` and the first `sed -E` of a whole fence, which inside a
    four-step fence are again halves of two different commands."""
    return [body for body in _fenced_blocks(text) if SNAPSHOT_TARGET in body]


def _split_command_list(command: str) -> list[str]:
    """One folded line split into the commands a shell would run in sequence: the separators `&&`,
    `||` and `;` that sit outside quotes.

    A pipeline is deliberately NOT split - `grep | sed | tee` is one filter and one filter is the
    unit this file reads. Splitting the list matters because the gate below asks only that a
    command carry a grep, a sed and the target somewhere in its text: on a line spelled
    `grep ... && grep ... | sed ... | tee target` the first segment's grep and the second segment's
    sed would otherwise answer as one filter that ships nowhere (measured 2026-11-27). Quote-aware
    because a sed program or an ERE can hold any of these characters: an unbalanced quote leaves
    the rest of the line in the same segment, which is the fewer-splits direction."""
    parts: list[str] = []
    current: list[str] = []
    quote: str | None = None
    index = 0
    while index < len(command):
        char = command[index]
        if quote is not None:
            current.append(char)
            if char == quote:
                quote = None
            index += 1
            continue
        if char in "\"'":
            quote = char
            current.append(char)
            index += 1
            continue
        if command[index:index + 2] in ("&&", "||"):
            parts.append("".join(current).strip())
            current = []
            index += 2
            continue
        if char == ";":
            parts.append("".join(current).strip())
            current = []
            index += 1
            continue
        current.append(char)
        index += 1
    parts.append("".join(current).strip())
    return [part for part in parts if part]


def _shell_commands(body: str) -> list[str]:
    """The fenced block's shell commands, each backslash continuation folded onto the line it
    continues, its `&&` / `||` / `;`-joined command list split into its parts, and comment and blank
    lines dropped.

    Folding is what makes the reader see what the operator pastes: step 0's filter is three physical
    lines and one pipeline. Comments are dropped because they are the runbook's prose - they move
    every cycle, and a name mentioned in one must not make an unrelated command look like a
    snapshot step."""
    commands: list[str] = []
    pending: list[str] = []
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            pending.append(stripped[:-1].rstrip())
            continue
        pending.append(stripped)
        commands.extend(_split_command_list(" ".join(pending)))
        pending = []
    if pending:                      # a block that ends mid-continuation
        commands.extend(_split_command_list(" ".join(pending)))
    return commands


def snapshot_filter_commands(text: str) -> list[str]:
    """Every pipeline the runbook ships that snapshots `.env`: one pipeline carrying its own
    `grep -E`, its own `sed -E` and a write to SNAPSHOT_TARGET.

    One pipeline is the unit because one pipeline is what produces the file: a filter assembled from
    one pipeline's grep and another's sed is a filter the runbook ships nowhere, and the two step-0
    cases would assert about it as if it were real - whether the two sit in different fences, in
    different steps of one fence, or on either side of an `&&` on one line."""
    return [command for body in _fenced_blocks(text) for command in _shell_commands(body)
            if SNAPSHOT_TARGET in command and "grep -E '" in command and "sed -E '" in command]


def _filters_of(command: str) -> tuple[str, str] | None:
    grep_match = re.search(r"grep -E '([^']+)'", command)
    sed_match = re.search(r"sed -E '([^']+)'", command)
    if grep_match is None or sed_match is None:
        return None
    return grep_match.group(1), sed_match.group(1)


def snapshot_filters(text: str) -> list[tuple[str, str]]:
    """Every snapshot filter the runbook tells the operator to run, as (grep -E, sed -E) pairs."""
    pairs = [pair for command in snapshot_filter_commands(text) if (pair := _filters_of(command))]
    if not pairs:
        raise AssertionError(
            f"{HANDOFF.relative_to(REPO_ROOT)} holds no command that greps .env, redacts it and "
            f"tees it into {SNAPSHOT_TARGET}, so the runbook no longer records how the live knobs "
            "reach a session that cannot read .env")
    return pairs


def step0_filters(text: str) -> tuple[str, str]:
    """The provenance snapshot's filters: the first snapshot command in the document, which is step
    0 because the runbook numbers its steps in document order - no sentence of comment is read to
    decide it. A later step may deliberately snapshot a narrower set of names, so this one alone is
    held to naming every knob."""
    return snapshot_filters(text)[0]


def _run_step0_pipeline(grep_pattern: str, sed_program: str, stdin: str) -> str:
    """Run step 0's filter with the same binaries the block runs on the box - real `grep -E`, real
    `sed -E` - but as two processes instead of one shell pipeline.

    The two stages are the same programs with the same arguments the operator pastes; only the join
    differs, and that join is what this guard needs: a shell answers with the LAST stage's status, so
    a `sed` whose program fails to compile (GNU sed exits 1 and writes nothing, e.g. the `s/x/y//I`
    spelling measured on 2026-11-30) looked like a legal run that kept nothing, and claim 1 then
    reported every credential as copied into the log dir when the snapshot would have been empty. One
    stage per process keeps each stage's own status and stderr, which is the only thing that names the
    side that moved. Nothing else about the run changes: grep -E and sed -E both read the pattern or
    program from argv, so passing it as one argv element is what the shell's single quotes do."""
    for label, value in (("grep pattern", grep_pattern), ("sed program", sed_program)):
        if "'" in value:
            raise AssertionError(
                f"step 0's {label} contains a single quote, so this guard can no longer read it out "
                "of the block, which carries both halves inside single quotes: " + repr(value)
            )
    try:
        grep_proc = subprocess.run(
            ["grep", "-E", grep_pattern], input=stdin, capture_output=True, text=True, check=False,
            timeout=GUARD_SUBPROCESS_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(
            f"step 0's grep ran past GUARD_SUBPROCESS_TIMEOUT={GUARD_SUBPROCESS_TIMEOUT}s (pattern "
            f"{grep_pattern!r}), so either that stage is wedged or GUARD_SUBPROCESS_TIMEOUT sits below "
            "what it needs, and no value can be called withheld or kept: the bound exists so a hung "
            "filter still leaves this run a named verdict and a tally instead of silence") from exc
    if grep_proc.returncode not in (0, 1):  # grep exits 1 when it matches nothing: a real outcome, not a crash
        raise AssertionError(
            f"step 0's grep did not run (grep pattern {grep_pattern!r}): {grep_proc.stderr.strip()}"
        )
    try:
        sed_proc = subprocess.run(
            ["sed", "-E", sed_program], input=grep_proc.stdout, capture_output=True, text=True,
            check=False, timeout=GUARD_SUBPROCESS_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(
            f"step 0's sed ran past GUARD_SUBPROCESS_TIMEOUT={GUARD_SUBPROCESS_TIMEOUT}s (program "
            f"{sed_program!r}), so either that stage is wedged or GUARD_SUBPROCESS_TIMEOUT sits below "
            "what it needs, and no value can be called withheld or kept: the bound exists so a hung "
            "filter still leaves this run a named verdict and a tally instead of silence") from exc
    if sed_proc.returncode != 0:
        raise AssertionError(
            f"step 0's sed program did not run (exit {sed_proc.returncode}): "
            f"{sed_proc.stderr.strip() or 'sed wrote nothing to stderr'} - the program is "
            f"{sed_program!r}, and with sed dead no line reaches the snapshot, so nothing here can "
            "say whether a value was withheld or kept"
        )
    return sed_proc.stdout


# The two credential values this file feeds the filter, and the only two places that spell them.
#
# Two members of ONE shape, not two shapes. The claim judges a filter over the values it feeds it,
# and a credential rule keyed on what a credential value looks like - replace the value wherever it
# is key-shaped - is one of the spellings the runbook is free to choose; measured 2026-11-30 against
# such a rule, every credential line the claim feeds was withheld under the block's own marker and
# every knob was kept, yet the redaction claim went red with "writes credential values into
# ~/tts_bump_logs/ verbatim", because the marker probe was asking about a value of a shape no
# credential line in the claim carried, so that single line came back in cleartext and the helper
# read "no marker to read". A probe value has to be a line the filter really meets in both of its
# halves - the name `893955a` fixed, and this value is the other.
#
# Still two different strings, because the probe's job is to tell a marker from the values the claim
# feeds: a rule keyed on the fixture's own sentinel string withholds every line of the claim's own
# output and would copy every real key in `.env`, and only a probe carrying a different value of the
# same shape can see that difference.
CREDENTIAL_FIXTURE_VALUE = "sk-not-for-the-log-dir"
PROBE_CREDENTIAL_VALUE = "sk-probe-not-for-the-log-dir"

# The shape both values above belong to, stated once because the rule the value-shape control injects
# is built from it and its premise is that the values are members of it. Kept apart from the two
# values, it silently disagrees with them: measured 2026-11-30, spelling the fixture value outside the
# shape (the sentinel renamed to `not-for-the-log-dir`) left the injected rule matching nothing, the
# redaction claim correctly reporting all six credentials as copied, and the control red with a
# message that still recited "every credential line withheld" - a measurement it had never made. The
# control now measures both halves of that sentence before it trusts them. Nothing here asks Python's
# `re` what the shape means: the shape only ever goes to `sed -E`, and the control runs the injected
# rule over the fixture with that same binary and reads the answer off its output, so a spelling the
# two engines read differently (measured 2026-12-01: `sk-[\w-]+`, which this box's GNU sed does not
# honour) is a withheld-nothing rule the control says so about, not a green model of one.
CREDENTIAL_VALUE_SHAPE = r"sk-[A-Za-z0-9_-]+"


def step0_fixture_stdin(credential_names, plain_names) -> str:
    """The lines step 0's filter is judged on: every credential name carrying a value that must never
    reach the log dir, every plain knob carrying its own `.env_sample` value. One home, because a
    control that builds its own copy can quietly judge the filter on a different set of names than
    claim 1 judged."""
    defs = env_sample_definitions()
    return "".join(
        [f"{name}={CREDENTIAL_FIXTURE_VALUE}\n" for name in credential_names]
        + [f"{name}={defs[name]}\n" for name in plain_names]
    )


def step0_withheld_placeholder(grep_pattern: str, sed_program: str, probe_name: str) -> str:
    """What a snapshot `sed` writes in place of a credential value, read by running that program over
    one line the filter can actually meet.

    The marker's text is not a fact the redaction claim needs: what the claim decides is that the value
    does not survive the filter. Two places compared the snapshot against a hand-written
    `<value withheld>`, so an operator who reworded the marker got red cases whose messages said values
    were being copied into `~/tts_bump_logs/` in cleartext - the opposite of a block that withholds,
    under a different word. Reading the marker here costs that exact string as a pinned fact inside the
    claim and keeps the failure that matters: a program that writes the value back is named by this
    helper, with the text it wrote.

    All three parts of the probe line are the filter's own, or a member of the class it is judged
    over: `probe_name` is one of the credential names that filter's own grep selects, `grep_pattern`
    is the grep that selects it, and the value is `PROBE_CREDENTIAL_VALUE`, a second member of the
    value shape the claim feeds (`CREDENTIAL_FIXTURE_VALUE`). A made-up name asks the block for a rule
    over a name it has no reason to know - measured 2026-11-30 against the runbook with its step-0
    credential rule spelled as an explicit list of the names `.env_sample` defines, a filter that
    withheld every credential it can meet went red, in five cases, with "writes credential values into
    ~/tts_bump_logs/ verbatim", because the invented probe line named a name its list had no reason to
    contain - and a made-up *value* does the same damage to a rule keyed on what a credential value
    looks like, which is what the constants above record. This file refuses invented names in this
    same check for the same reason (`check_fixture_is_the_repos_own`), and a probe that only the
    block's current shape-rule happens to match is one sample of that shape rather than the class of
    filters that withholds. The probe still carries its own secret, and that is the half neither the
    name nor the value's shape can do: the claim feeds every credential the same sentinel value, so
    reading the marker off the claim's own output cannot tell a shared marker from a shared
    cleartext."""
    secret = PROBE_CREDENTIAL_VALUE
    lines = _run_step0_pipeline(grep_pattern, sed_program, f"{probe_name}={secret}\n").splitlines()
    if not lines:
        raise AssertionError(
            f"step 0's filter wrote nothing for the credential line {probe_name} it was given (grep "
            f"{grep_pattern!r}, sed {sed_program!r}): the marker cannot be read, so no value can be "
            "called withheld or copied")
    name, _, value = lines[0].partition("=")
    if name != probe_name:
        raise AssertionError(
            f"step 0's filter rewrote the name of the line it was given ({lines[0]!r}), so the snapshot "
            f"would not record which knob {probe_name} belongs to")
    if secret in value:
        raise AssertionError(
            f"step 0's own replacement kept the probe's secret ({lines[0]!r}), so there is no marker to "
            "read: the block writes credential values into ~/tts_bump_logs/ verbatim")
    return value


def check_step0_redaction(grep_pattern, sed_program, credential_names, plain_names) -> None:
    defs = env_sample_definitions()
    stdin = step0_fixture_stdin(credential_names, plain_names)
    out = dict(
        line.split("=", 1)
        for line in _run_step0_pipeline(grep_pattern, sed_program, stdin).splitlines()
        if "=" in line
    )

    if stdin.strip() and not out:
        # Reached when the filter runs and keeps nothing (a sed program like `d`, which exits 0): the
        # snapshot file would be empty, which is not a credential leak, and naming credentials here
        # sends the operator to widen the redaction rule for a filter that redacts nothing at all.
        raise AssertionError(
            f"step 0's filter produced no `NAME=value` line from {len(stdin.splitlines())} input "
            f"line(s) (grep {grep_pattern!r}, sed {sed_program!r}), so "
            f"~/tts_bump_logs/ would hold an empty snapshot and this case can say nothing about "
            "withholding")

    absent = [name for name in credential_names if name not in out]
    if absent:
        # A name the filter never emitted cannot have had its value copied: the line reached neither
        # the snapshot nor the redaction rule. Emptiness is not the only way to arrive at that - a
        # program that drops just the credential lines leaves the plain knobs behind and answers 0 - so
        # the verdict is taken per name. Claiming a copy here sends the operator to widen the
        # credential rule for lines that are nowhere in ~/tts_bump_logs/.
        raise AssertionError(
            f"step 0 wrote no line for {len(absent)} of {len(credential_names)} credential name(s) it "
            f"was asked to withhold: {absent} - those values are absent from ~/tts_bump_logs/, not "
            "copied into it, so this run says nothing about whether the rule that withholds them is "
            f"wide enough (the filter kept {len(out)} of {len(stdin.splitlines())} line(s))")

    # The marker is read from the program under test, not copied in this file, so rewording it in the
    # runbook moves the claim with it instead of reddening it for the wrong reason. Equality, because
    # the block replaces the whole value. The probe is one of the names this filter was already asked
    # to withhold, so the program is asked what it writes for a line it will really meet; a filter
    # given no credential name at all (a step that snapshots knobs only) has no such line and no
    # leakage to decide, which is why the read is conditional rather than a probe invented for it.
    placeholder = (step0_withheld_placeholder(grep_pattern, sed_program, credential_names[0])
                   if credential_names else None)
    leaked = [name for name in credential_names if out[name] != placeholder]
    if leaked:
        raise AssertionError(
            f"step 0 would copy these credential values into ~/tts_bump_logs/: {leaked} - the block's "
            f"own marker is {placeholder!r} and those names arrived as "
            f"{[out[name] for name in leaked]}; that snapshot is read back by agent sessions and lives "
            "beside the repo's log dir")

    redacted = [name for name in plain_names if out.get(name) != defs[name]]
    if redacted:
        raise AssertionError(
            f"step 0 withholds non-credential knobs it must keep: {redacted}. Each is a number "
            "or an engine name the render needs, and the baseline's provenance bundle (plan 6.7) "
            "cannot be reconstructed afterwards because no session can open .env."
        )


def check_fixture_is_the_repos_own(credential_names, plain_names, text: str | None = None) -> None:
    """The redaction case only earns trust over names the block can actually meet, and it only has
    teeth if both kinds are present: a credential to withhold, and a plain name that shares a
    credential substring (the MAX_NEW_TOKENS class) so a rule keyed on a substring cannot pass.
    The name comparison itself is an identity - both sides derive from `.env_sample` through the
    block's own grep - so the teeth conditions below are what the case actually decides, and
    `control_handwritten_credential_fixture_is_rejected` is what shows they hold."""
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
            "(VOICE_DESIGN_LLM_API_KEY) that step 0's own filter does capture."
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
            f"step 0's grep does not select {missed}, and the runbook reads those values off "
            "env_snapshot.txt (the engine path, the profile, the KV/memory knobs, the render's "
            "concurrency, and every name that reaches char_id_fingerprint): the shipped filter "
            "selects every defined name, so a name it stops selecting is a narrowed filter - and no "
            "session can open .env, so the value is recorded nowhere and a run reads it as absent."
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

# The PATH prefix a boot command has to carry: an assignment whose FIRST entry is the venv's bin
# directory. Double quotes are what make `$PWD` and `$PATH` expand, so a single-quoted prefix is a
# broken line this needle must not wave through, and an unquoted one is legal. The venv has to lead:
# an older `vllm` sitting earlier on PATH wins the execvp lookup and boots a different engine than
# the profile pins, which is the failure the runbook exists to catch rather than cause.
BOOT_PATH_PREFIX_RE = re.compile(r'\A(?:env )?PATH=(?:"[^":]*\.venv/bin:|[^"\'$:]*\.venv/bin:)')
# The prefix the live runbook ships on both boot lines, quoted here so a control can strip it and
# put it back without retyping it: the venv's bin dir first, then whatever the shell already had.
BOOT_COMMAND_PREFIX = 'PATH="$PWD/.venv/bin:$PATH"'


def boot_commands(region: str) -> list[str]:
    """The commands in one boot step's region that boot the TTS server.

    Comment lines are dropped by `_shell_commands`, which is what makes this the step's own lines:
    a sentence in this block, in a later block, or in the same comment can no longer answer for a
    command that does not carry the requirement itself."""
    return [c for c in _shell_commands(region) if "serve_qwen3_tts.py" in c]


def check_boot_steps_state_the_path(text: str, wrapper: str | None = None) -> str | None:
    """Every boot command the runbook ships puts `.venv/bin` first on PATH in the line itself.

    The serve wrapper replaces itself with a PATH lookup for `vllm`, so a bare `.venv/bin/python`
    line typed in a shell that never activated the venv dies on "vllm executable not found on
    PATH", a message that blames the install rather than the missing entry - and the operator is
    standing at that step, pasting that line, with the note several steps behind them. A prefix on
    the command makes the paste self-contained, so the requirement is checked on the command and
    not on a comment: the needle is an assignment, which no sentence can satisfy - not one that
    states the need, not one that denies it, not an unrelated mention of `PATH` three lines later
    (all three measured 2026-11-27 against the old `PATH|activate|venv/bin on` needle, which read
    each of them as the assertion). If the wrapper ever execs an absolute path instead, the
    prefixes are what go stale - and the case returns SKIPPED rather than ok, because it has then
    stopped measuring the runbook."""
    wrapper = SERVE_WRAPPER.read_text(encoding="utf-8") if wrapper is None else wrapper
    if 'os.execvp("vllm"' not in wrapper and "os.execvp('vllm'" not in wrapper:
        return SKIPPED  # the wrapper no longer needs a PATH-resolved vllm: the prefixes are what go stale
    for label, marker in (
        ("step 2 (VoiceDesign boot)", r"# 2\..*boot the VoiceDesign role"),
        ("step 5 (base-role boot)", r"# 5\..*base role"),
    ):
        region = _boot_region(text, marker)
        boots = boot_commands(region)
        if not boots:
            raise AssertionError(
                f"the runbook's {label} region holds no command that runs "
                f"{SERVE_WRAPPER.relative_to(REPO_ROOT)}, so the boot this claim covers is no "
                "longer where the claim looks (a step heading that has drifted outside its fence "
                "used to widen the search into the next 1200 characters of prose and answer green)")
        unprefixed = [c for c in boots if not BOOT_PATH_PREFIX_RE.match(c)]
        if unprefixed:
            raise AssertionError(
                f"the runbook's {label} boots with {unprefixed[0]!r}: "
                f"{SERVE_WRAPPER.relative_to(REPO_ROOT)} ends in os.execvp(\"vllm\", ...), so a "
                "boot line that does not put .venv/bin first on PATH dies on 'vllm executable not "
                "found on PATH', whose message points at reinstalling rather than at the missing "
                "entry, and a GPU boot is what that costs")
    return None


# --- Claim 5: no line-number pointer into a document --------------------------------------

# A guard may assert on code, config, prompts and the command blocks the operator types - never on
# a document's wording, its line counts, its headings or a dated reading taken from it. What is
# worth pinning about the doc is the ban on writing a line number into a citation of a `.md` file:
# not a claim about what the doc says, but a form that cannot survive the next edit above the line
# it cites. The doc's own opening paragraph says line numbers are not written into it, and that is
# prose - this case does not read prose, it reads the pointers.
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


def check_no_doc_pointers(text: str) -> None:
    """The status board has to hold no line-number pointer into a document: neither a backticked
    `name.md:NN` cite nor an "at line N" / "lines N-M" reading aimed at a `.md` file. Either is true
    only until the first edit above the cited line, and inside a document there is no git and no
    `git show` to re-measure it against - unlike a `file.py:NN` cite, which the next session CAN
    open. Section headings are not this case's subject: they are how a reader navigates, not a
    property of the shipped system, and pinning them made every later edit of the board a red
    run (measured on 2026-11-27, when the heading half was cut)."""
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


def check_every_snapshot_filter_is_checked(text: str) -> None:
    """Run the redaction check over every snapshot filter the runbook ships, each over the names its
    OWN grep selects.

    Every filter, not just step 0's: whichever prefix list a snapshot step chooses, the file it
    writes sits outside the sandbox's read deny and is read back by later sessions, so no step may
    print a credential's value into it. Each filter is run against a fixture the filter itself
    builds (`fixture_from_env_sample`), so which half of the check has teeth is the document's
    choice: a credential in its list buys the leakage half, a non-credential name buys the keeping
    half. A step that snapshots credentials only - the shape of "check that no key-shaped value
    reached the log" - therefore earns a leakage check and no keeping check, which is honest: it
    carries no knob to keep. What it may not be is empty. Without the floor below a filter that
    matches no name `.env_sample` defines runs both assertions over empty lists and prints ok;
    measured on 2026-11-27, appending such a step left this case green, and so did a document whose
    ONLY snapshot filter named two credentials and no knob. Step 0's own filter is held to both
    halves by claim 4 (`check_fixture_is_the_repos_own`), which is where its teeth are pinned."""
    for grep_pattern, sed_program in snapshot_filters(text):
        credentials, plain = fixture_from_env_sample(grep_pattern)
        if not credentials and not plain:
            raise AssertionError(
                f"a snapshot filter of the runbook greps {grep_pattern!r}, which selects no name "
                f"{ENV_SAMPLE.relative_to(REPO_ROOT)} defines: it writes an empty "
                f"{SNAPSHOT_TARGET}, and the redaction case would report ok having withheld no "
                "credential and kept no knob. Name names the file actually has, or drop the step.")
        check_step0_redaction(grep_pattern, sed_program, credentials, plain)


# The claims the GPU run consumes.
def live_step0_redaction() -> None:
    check_every_snapshot_filter_is_checked(_handoff_text())


def live_step0_grep_selection() -> None:
    check_step0_grep_selects_knobs(step0_filters(_handoff_text())[0])


def live_boot_path_notes() -> str | None:
    return check_boot_steps_state_the_path(_handoff_text())


def live_fixture_is_the_repos_own() -> None:
    credentials, plain = fixture_from_env_sample(step0_filters(_handoff_text())[0])
    check_fixture_is_the_repos_own(credentials, plain)


def live_no_doc_pointers() -> None:
    check_no_doc_pointers(_handoff_text())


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


def control_narrower_grep_loses_knobs() -> None:
    _expect_fail(
        lambda: check_step0_grep_selects_knobs(NARROWER_GREP_PATTERN),
        "a prefix list that dropped TTS_ and LLM_",
    )


# Two filter programs that cannot do the redaction at all, both with a legal-looking shell result.
# UNCOMPILABLE is the `s/x/y//I` spelling measured on 2026-11-30: GNU sed answers
# "sed: -e expression #1, char 74: unknown option to `s'" and exits 1 with no output. KEEPS_NOTHING
# compiles and exits 0 having deleted every line. Either way the snapshot would be empty, and either
# way the pre-2026-11-30 pipeline reader reported "step 0 would copy these credential values into
# ~/tts_bump_logs/" - the one conclusion the empty output rules out - because a shell pipeline answers
# with sed's status only, and sed's 1 was inside the (0, 1) set that means "grep matched nothing".
UNCOMPILABLE_SED_PROGRAM = PREVIOUS_SED_PROGRAM + "//I"
KEEPS_NOTHING_SED_PROGRAM = "d"


def control_a_dead_filter_is_reported_as_a_dead_filter_not_a_leak() -> None:
    """A filter that does not write a line must not be reported as leaking that line into the log dir.

    Three arms, one rule. A program that does not compile, a program that keeps nothing, and a program
    that withholds correctly and then drops only the credential lines all leave a credential value out
    of `~/tts_bump_logs/`, and the pre-2026-11-30 reader called all three "step 0 would copy these
    credential values" - the one conclusion those outputs rule out. Every arm checks the message, not
    only the failure: a red run has to name the side that moved (the broken stage, or the names that
    never arrived) rather than send the operator to widen the credential rule - one of the two step-0
    decisions still with the maintainer - over lines that reached the log dir nowhere at all. Every arm
    checks which layer refuses the filter as well as what the message says, and the comment below the
    fixture states why the message alone could not pin that."""
    grep_pattern, live_sed = step0_filters(_handoff_text())
    credentials, plain = fixture_from_env_sample(grep_pattern)
    if not credentials:
        raise AssertionError(
            "this control needs a credential name whose line a filter can drop and the live grep "
            "selected none: with no credential line there is no value for a dead filter to withhold, "
            "so no arm here can say what reached the log dir")
    # Derived from the fixture's own names, so no second copy of the block's credential rule is here:
    # the arm deletes exactly the names claim 1 expects to see withheld.
    drops_credential_lines = live_sed + ";/^(" + "|".join(credentials) + ")=/d"
    stdin = step0_fixture_stdin(credentials, plain)
    for label, program, must_name, stage_must_refuse in (
        ("a sed program that does not compile", UNCOMPILABLE_SED_PROGRAM, "sed", True),
        ("a sed program that keeps no line", KEEPS_NOTHING_SED_PROGRAM, "empty snapshot", False),
        ("a sed program that drops the credential lines", drops_credential_lines,
         credentials[0], False),
    ):
        # The refusal must come from the stage reader, not from the withholding verdict: that is what
        # names which half of the pipeline moved, and no message check pins it. Measured 2026-11-30,
        # deleting the sed-status branch left this control at 16/16 - the "no `NAME=value` line"
        # message reprs the sed program, so it always contains the "must name sed" string the arm
        # asked for. Arm 1 therefore demands that `_run_step0_pipeline` refuse the program itself;
        # arms 2 and 3 demand the opposite of the same helper, which is what stops arm 1 passing on
        # a helper that refuses everything.
        refused = None
        kept = None
        try:
            kept = _run_step0_pipeline(grep_pattern, program, stdin)
        except AssertionError as exc:
            refused = str(exc)
        if stage_must_refuse and refused is None:
            raise AssertionError(
                f"{label} was accepted by the pipeline reader (it returned {kept!r}), so a stage's "
                "nonzero exit no longer reaches the report and the run can only say that nothing "
                "survived - which names neither stage")
        if not stage_must_refuse and refused is not None:
            raise AssertionError(
                f"{label} was refused by the pipeline reader ({refused}), but a program that "
                "compiles and exits 0 reports a filter outcome, not a broken stage")
        try:
            check_step0_redaction(grep_pattern, program, credentials, plain)
        except AssertionError as exc:
            message = str(exc)
            if "would copy these credential values" in message:
                raise AssertionError(
                    f"{label} was reported as a credential leak: {message}") from exc
            if must_name not in message:
                raise AssertionError(
                    f"{label} failed, but the message does not name the broken side (it must "
                    f"contain {must_name!r}): {message}") from exc
        else:
            raise AssertionError(
                f"{label} passed claim 1, which then compared nothing at all")


def control_a_reworded_snapshot_marker_is_not_reported_as_a_cleartext_copy() -> None:
    """Renaming step 0's marker is a wording change in the runbook, not a copy into the log dir.

    The redaction claim and the shape control used to compare against a hand-written
    `<value withheld>`, so an operator who reworded the marker got red cases whose messages said
    credential values were being copied into `~/tts_bump_logs/` in cleartext - the opposite of what a
    block that withholds, under a different word, does. Both directions are held here: a reworded marker
    has to pass the claim, and a program that writes the secret back has to redden naming the text it
    wrote, which is what stops reading the marker from the block turning claim 1 into a comparison that
    cannot fail. The marker string the block ships is then pinned once, in the demand below, and not
    inside the claim."""
    live_grep, live_sed = step0_filters(_handoff_text())
    credentials, plain = fixture_from_env_sample(live_grep)
    if not credentials:
        raise AssertionError(
            "this control needs a credential name to probe the marker with and the live grep selected "
            "none: with no credential line the block writes nothing to the snapshot, so there is no "
            "marker to read and no value to call withheld or copied")
    marker = step0_withheld_placeholder(live_grep, live_sed, credentials[0])
    if marker != "<value withheld>":
        raise AssertionError(
            f"step 0's marker, read from the block, is {marker!r} and not the `<value withheld>` the "
            "runbook's step-0 comment tells the operator to look for. The claim follows the block now, "
            "so restate that comment's wording in its own terms rather than re-pin this line to "
            "whatever the block happens to write")
    for renamed in ("<redacted-in-the-snapshot>", "<withheld-for-the-log-dir>"):
        try:
            check_step0_redaction(live_grep, live_sed.replace(marker, renamed), credentials, plain)
        except AssertionError as exc:
            raise AssertionError(
                f"a block that withholds under the marker {renamed!r} was reported as a copy: "
                f"{exc}") from exc
    # A program that rewrites nothing: the fixture's credential values reach the log dir verbatim, and
    # the probe's own secret is what has to surface, since no fixture name can be a marker here.
    try:
        check_step0_redaction(live_grep, "s/$//", credentials, plain)
    except AssertionError as exc:
        if PROBE_CREDENTIAL_VALUE not in str(exc):
            raise AssertionError(
                "a filter that writes the value back reddened without naming what it wrote: "
                f"{exc}") from exc
    else:
        raise AssertionError(
            "step 0 under a filter that rewrites nothing (`s/$//`) passed the redaction claim, so "
            "reading the marker from the block compares nothing")
    # The collision the probe's distinct secret exists for: a program that writes one uniform text for
    # every value, and that text happens to be a value the filter was just shown. Read off the claim's
    # own output this is indistinguishable from a marker - every credential answers the same string -
    # and only the probe line tells a withheld value from a copied one.
    collision_sed = f"s/=.*/={PROBE_CREDENTIAL_VALUE}/"
    try:
        check_step0_redaction(live_grep, collision_sed, credentials, plain)
    except AssertionError as exc:
        if PROBE_CREDENTIAL_VALUE not in str(exc):
            raise AssertionError(
                f"the marker collided with the probe's own secret ({collision_sed!r}) and the failure "
                f"named nothing about it: {exc}") from exc
    else:
        raise AssertionError(
            f"step 0 under {collision_sed!r} wrote the probe's secret in place of every value and the "
            "claim passed, so the marker read from the block was a value, not a marker")


def control_a_credential_rule_spelled_as_a_name_list_is_not_reported_as_a_leak() -> None:
    """A credential rule that names its credentials is a spelling, not a leak - and one that misses a
    name is.

    The redaction claim now reads the marker by running the block's program over a line it picks from
    the caller's own credential names. That buys the runbook freedom in how it states the credential
    rule, which the shape-rule spelling hid: measured 2026-11-30, replacing step 0's `sed` with one
    listing the six names `.env_sample` defines - every credential withheld, nothing leaked - reddened
    a claim and four controls with "writes credential values into ~/tts_bump_logs/ verbatim", because
    the line the helper probed was a name that list had no reason to contain. Both directions are
    pinned here, and both are built from the fixture rather than spelled out, the marker text
    included.

    The second arm is also the only thing that pins the comparison deciding a copied value. Before the
    probe took a real name, the helper's own secret check answered every broad shape first, and
    deleting that comparison left the file green with the leak half of claim 1 deciding nothing."""
    live_grep, live_sed = step0_filters(_handoff_text())
    credentials, plain = fixture_from_env_sample(live_grep)
    if len(credentials) < 2:
        raise AssertionError(
            f"this control needs at least two credential names and found {credentials}: with one it "
            "cannot name a list that withholds everything and a list that misses one")
    marker = step0_withheld_placeholder(live_grep, live_sed, credentials[0])

    def name_list_rule(names: list[str]) -> str:
        return "s/^(({}))=.*/\\1={}/".format("|".join(names), marker)

    try:
        check_step0_redaction(live_grep, name_list_rule(credentials), credentials, plain)
    except AssertionError as exc:
        raise AssertionError(
            f"a step-0 credential rule listing all {len(credentials)} credential names `.env_sample` "
            f"defines was reported as a copy into ~/tts_bump_logs/: {exc}") from exc
    # The last name, not the first: the first is the probe this filter reads the marker with, and the
    # failure asked for here is the claim's own verdict, not that check refusing to read a marker.
    dropped = credentials[-1]
    partial = name_list_rule([name for name in credentials if name != dropped])
    try:
        check_step0_redaction(live_grep, partial, credentials, plain)
    except AssertionError as exc:
        message = str(exc)
        if "would copy these credential values" not in message:
            raise AssertionError(
                f"a step-0 credential rule omitting {dropped} was reported as something other than a "
                f"copy into the log dir: {message}") from exc
        if dropped not in message or CREDENTIAL_FIXTURE_VALUE not in message:
            raise AssertionError(
                f"a step-0 credential rule omitting {dropped} reddened without naming that credential "
                f"and the cleartext value that arrived: {message}") from exc
    else:
        raise AssertionError(
            f"step 0 under {partial!r} - a credential rule missing {dropped} - passed the redaction "
            "claim, so the comparison that decides whether a credential value reached "
            "~/tts_bump_logs/ answers about names it never looked at")


def control_a_credential_rule_keyed_on_the_value_shape_is_not_reported_as_a_leak() -> None:
    """A credential rule keyed on what a credential value looks like withholds, and is not a copy.

    `893955a` gave the probe line a name the filter really meets; this holds the other half of that
    line. A `sed` written over the value rather than the name - the block's own marker text, written
    wherever the value is key-shaped - withholds every credential the claim feeds it and keeps every
    knob, and measured 2026-11-30 the redaction claim still went red with "writes credential values
    into ~/tts_bump_logs/ verbatim": the probe was asking about a value of a shape no credential line
    in the claim carried, so that one line came back in cleartext and the helper read "no marker to
    read" about a block that had a marker for everything it meets. The probe value is now a second
    member of the shape the claim feeds, which is what the first arm asks for.

    The second arm is the mirror, and the reason the two values stay two different strings: a rule
    keyed on the fixture's own sentinel value withholds every line of the claim's own output and would
    copy every real key in `.env`, and only a probe carrying a different value of that same shape can
    tell that test-tuned spelling from a rule that withholds. Both arms are built from the two
    constants, the shape constant and the block's own marker text; neither asks about a value invented
    beside them. What the first arm claimed as a measurement - every credential withheld, every knob
    kept - is measured before the arm runs, with `grep -E` and `sed -E` themselves rather than with a
    Python model of the rule, so a drift in the shape, in a fixture value, or in how the two regex
    engines read either names itself instead of reading as a copy the runbook never made."""
    live_grep, live_sed = step0_filters(_handoff_text())
    credentials, plain = fixture_from_env_sample(live_grep)
    if not credentials:
        raise AssertionError(
            "this control needs a credential name to key a rule on and the live grep selected none: "
            "with no credential line there is no value shape to ask the filter about")
    marker = step0_withheld_placeholder(live_grep, live_sed, credentials[0])

    value_shape_rule = "s/=({})$/={}/".format(CREDENTIAL_VALUE_SHAPE, marker)

    # Premises, measured with the same two binaries the claim uses instead of modelled in Python.
    # `CREDENTIAL_VALUE_SHAPE` is only ever handed to `sed -E`, so what arm 1 needs is what `sed`
    # writes for the fixture, and a Python model of the same string is a different rule. Measured
    # 2026-12-01 on the Python-model version: spelling the shape `sk-[\w-]+` (this box's GNU sed
    # leaves such a line untouched, Python `re` matches it) passed both membership checks, and arm 1
    # then reddened with this control's message reciting "every credential line withheld, every knob
    # kept verbatim" over an output that withheld nothing, blaming the runbook. A knob whose value
    # merely ENDS in a key-shaped tail (`…/v1?key=sk-not-a-key`) slipped the same way: the rule is
    # anchored on the `=` before the value, not on the whole value, so `fullmatch` called that knob
    # untouched while `sed` rewrote it, and the same sentence lied again.
    defs = env_sample_definitions()
    shape_probe = {}
    for line in _run_step0_pipeline(
            live_grep, value_shape_rule, step0_fixture_stdin(credentials, plain)).splitlines():
        name, sep, value = line.partition("=")
        if sep:
            shape_probe[name] = value
    not_withheld = [
        f"{name} -> {shape_probe.get(name)!r}"
        for name in credentials if shape_probe.get(name) != marker]
    if not_withheld:
        raise AssertionError(
            f"the rule this control injects ({value_shape_rule!r}) did not withhold these credential "
            f"lines: {not_withheld}. Arm 1 can only ask about a filter that withholds every credential, "
            "so put the fixture values back inside the shape or move the shape with them - and the "
            "shape is read by `sed -E`, not by Python `re`, so what decides it is what `sed` writes")
    not_kept = [
        f"{name} -> {shape_probe.get(name)!r}"
        for name in plain if shape_probe.get(name) != defs[name]]
    if not_kept:
        raise AssertionError(
            f"the rule this control injects ({value_shape_rule!r}) withheld these non-credential "
            f"fixture lines it must keep: {not_kept}. It is anchored on the `=` before the value, so a "
            "value that only ends in a key-shaped tail is rewritten too. Arm 1 can only ask about a "
            "filter that keeps every knob, so narrow the shape until `sed` leaves the knobs alone "
            "rather than hand-pick a smaller knob set - the fixture's set is derived from `.env_sample` "
            "on purpose, and a hand-narrowed one judges the filter on fewer names than claim 1 judged")

    try:
        check_step0_redaction(live_grep, value_shape_rule, credentials, plain)
    except AssertionError as exc:
        raise AssertionError(
            "a step-0 credential rule keyed on the key-shaped value - measured over the fixture with "
            f"the block's own binaries: {len(credentials)} credential lines withheld under {marker!r}, "
            f"{len(plain)} knobs kept verbatim - was reported as a copy into ~/tts_bump_logs/: "
            f"{exc}") from exc

    sentinel_rule = "s/=({})$/={}/".format(CREDENTIAL_FIXTURE_VALUE, marker)
    # That value is a pattern here, not just a value, so `sed` has to rewrite its own line: measured
    # 2026-12-01, a sentinel carrying a regex metacharacter (`sk-ab+cd`, which `sed -E` reads as "a"
    # then one or more "b") matched nothing at all, the claim then reddened because the probe's secret
    # survived rather than because a copied value was named, and this control printed ok on an arm
    # that compared nothing.
    sentinel_probe = _run_step0_pipeline(
        live_grep, sentinel_rule, f"{credentials[0]}={CREDENTIAL_FIXTURE_VALUE}\n").splitlines()
    if not sentinel_probe or sentinel_probe[0].partition("=")[2] != marker:
        raise AssertionError(
            f"{sentinel_rule!r} did not rewrite its own value (the line it was given came back "
            f"{sentinel_probe[:1]!r}), so arm 2 cannot tell a rule tuned to this file's sentinel from "
            "one that withholds: CREDENTIAL_FIXTURE_VALUE is used as a pattern, so keep it free of "
            "characters `sed -E` reads as syntax")
    try:
        check_step0_redaction(live_grep, sentinel_rule, credentials, plain)
    except AssertionError as exc:
        if PROBE_CREDENTIAL_VALUE not in str(exc):
            raise AssertionError(
                f"a step-0 credential rule keyed on the fixture's own sentinel value ({sentinel_rule!r}) "
                "reddened without naming the probe value that arrived in cleartext, which is the only "
                f"thing telling that rule from one that withholds: {exc}") from exc
    else:
        raise AssertionError(
            f"step 0 under {sentinel_rule!r} - a rule that rewrites exactly the value the claim feeds "
            "and no other - passed the redaction claim, so a filter tuned to this file's own sentinel "
            "counts as withholding a real key")


SNAPSHOT_STEP_COMMENT = "# 7. the operator's own check that no key-shaped value reaches the log"
SNAPSHOT_STEP_SED = "s/=.*/=<value withheld>/"


def defined_names(count: int, *, credentials: bool) -> list[str]:
    """`count` of the names `.env_sample` really defines, in its own order - credential-shaped when
    `credentials` is set, plain knobs when it is not.

    The injected snapshot steps below have to grep names the file actually has:
    `check_every_snapshot_filter_is_checked` refuses a filter that selects none, because such a step
    writes an empty snapshot and the redaction check would print ok having withheld nothing. Hardcoding
    real names to satisfy that is a second copy of the sample, and it fails in the wrong place: rename
    one of the names a fixture hardcodes and that fixture's grep quietly selects one name instead of
    two, and rename both and the control reddens with "greps a pattern that selects no name
    `.env_sample` defines" - a message about the sample, on a control that is about quoting, one-line
    folding or fence pairing. Deriving the names is what
    `control_definitions_outside_the_plain_shape_are_invisible_to_both_sides` already does with its
    credential, so a rename moves every fixture with the sample and the control keeps testing its own
    shape.

    The count is demanded, not assumed: a sample that lost names would otherwise hand a control a
    one-name alternation where the control means to distinguish two names."""
    defs = env_sample_definitions()
    names = [n for n in defs if bool(CREDENTIAL_NAME_RE.match(n)) == credentials]
    if len(names) < count:
        kind = "credential" if credentials else "non-credential"
        raise AssertionError(
            f"this file needs {count} {kind} name(s) that `{ENV_SAMPLE.relative_to(REPO_ROOT)}` "
            f"defines and found {len(names)} ({names}): re-point the fixture rather than let it inject "
            "a name list the sample no longer has")
    return names[:count]


# The greps the fixture controls append as synthetic snapshot steps, each built from names
# `.env_sample` really defines. Each is a function the control that uses it calls, not a constant
# computed at import: the name lists come from the sample, and the five constants made a sample that
# had lost its credential-shaped names an import traceback — no `ok`, no `FAIL`, no printed tally,
# only `this file needs 2 credential name(s) …` — although this file's whole report is one line per
# case plus a tally, which is how a run names the several things a renamed knob family broke instead
# of one traceback about the first (the guard workflow keys on this script's exit code, which an
# import failure already reddened — what the move buys is the per-case report, not the verdict).
# The fail-closed floor inside `defined_names` is the right choice and stays; only the
# place it fires moved, so a starved sample now reddens the cases that need the names and still
# answers about everything else.


def within_fence_decoy_grep() -> str:
    """The second pipeline the within-fence control appends: two names `.env_sample` really defines,
    held to by a pattern step 0's filter does not produce (step 0 selects every defined name, this one
    two), so the answer can be told apart from step 0's filter."""
    return "^(" + "|".join(defined_names(2, credentials=False)) + ")="


def cross_block_decoy_grep() -> str:
    """The filter the cross-block control appends as the runbook's next snapshot step. The trailing `$`
    is a device of this fixture, not a spelling the runbook ships (the block carries one snapshot
    filter, `^[A-Z0-9_]+=`, with no `$`): anchored after the name it matches no `NAME=value` line,
    which is what makes the decoy select nothing, and that control reads only how the halves pair up —
    no name claim."""
    return "^(" + "|".join(defined_names(2, credentials=True)) + ")$"


def credential_pair_grep() -> str:
    """A grep selecting exactly two credential names `.env_sample` defines. Three controls inject a
    step keyed on it — `control_credential_only_snapshot_step_is_accepted` (the shape of "prove no key
    reached the log"), `control_snapshot_pipelines_on_one_line_are_read_apart` and
    `control_a_joiner_inside_a_quoted_program_does_not_split`, both of which append a snapshot
    pipeline — and all three want the same class of step, so one derivation rather than three
    spellings of it."""
    return "^(" + "|".join(defined_names(2, credentials=True)) + ")="


def knob_pair_grep() -> str:
    """A grep selecting exactly two plain knobs whose values the runbook's own rule keeps.

    The mirror of `credential_pair_grep`, and one step derivation rather than a second spelling of
    "a step that snapshots knobs only". Picking the two names is not free: step 0's rule rewrites a
    value that carries a secret inside it whatever the name says — an `?api_key=…` in a `*_BASE_URL` —
    so the first two plain names in `.env_sample` order can be names the rule withholds, and a
    knobs-only step built from those fails the keeping half for a reason that has nothing to do with
    the shape under test. The names are therefore read out of the live rule: every plain name whose
    value survives step 0's own pipeline, which is exactly the class a knobs-only step can promise to
    keep. Derived rather than listed, so a rename in `.env_sample` moves the fixture with the sample
    instead of leaving this control to complain about a pattern that selects nothing.
    """
    live_grep, live_sed = step0_filters(_handoff_text())
    plain = {n: v for n, v in env_sample_definitions().items() if not CREDENTIAL_NAME_RE.match(n)}
    if not plain:
        raise AssertionError(
            f"{ENV_SAMPLE.relative_to(REPO_ROOT)} defines no name outside the credential shape, so no "
            "knobs-only snapshot step can be written and this file's knobs-only control has lost the "
            "shape it asserts")
    stdin = "".join(f"{n}={v}\n" for n, v in plain.items())
    kept = {
        line.split("=", 1)[0]: line.split("=", 1)[1]
        for line in _run_step0_pipeline(live_grep, live_sed, stdin).splitlines() if "=" in line
    }
    survivors = [n for n in plain if kept.get(n) == plain[n]]
    if len(survivors) < 2:
        raise AssertionError(
            f"step 0's own rule rewrites the value of every but {survivors} of the "
            f"{len(plain)} plain names {ENV_SAMPLE.relative_to(REPO_ROOT)} defines, so a step that "
            "snapshots knobs only cannot promise to keep two of them: the knobs-only control's shape "
            "no longer exists in this sample and the case must be rewritten, not the rule widened")
    return "^(" + "|".join(survivors[:2]) + ")="


def same_line_noise_grep() -> str:
    """The first of the two pipelines the one-line control puts on a single physical line: it greps
    `.env` and writes nothing, so it is no filter. The name it carries is real."""
    return "^(" + defined_names(1, credentials=False)[0] + ")="


def _snapshot_step_lines(grep_pattern: str, sed_program: str = SNAPSHOT_STEP_SED) -> str:
    """A snapshot step's four lines - comment, grep, sed, tee into the snapshot file - spelled the
    way the runbook spells them, so a control can drop one in and see what the reader answers.

    The sed defaults to the withhold-everything program the credential-shaped steps use; the knobs-only
    control passes step 0's own name rule instead, because a step that promises to keep a knob has to
    carry a program that keeps it, and `SNAPSHOT_STEP_SED` withholds every value it is handed."""
    return (
        f"{SNAPSHOT_STEP_COMMENT}\n"
        f"grep -E '{grep_pattern}' .env \\\n"
        f"  | sed -E '{sed_program}' \\\n"
        f"  | tee ~/tts_bump_logs/{SNAPSHOT_TARGET}\n")


def _snapshot_step_fence(grep_pattern: str, sed_program: str = SNAPSHOT_STEP_SED) -> str:
    """The same step in a fence of its own, which is what a new runbook step looks like."""
    return "\n```bash\n" + _snapshot_step_lines(grep_pattern, sed_program) + "```\n\n"


def control_step0_filters_cannot_pair_two_blocks() -> None:
    """The filter this file executes has to be one the runbook tells someone to run.

    Doctored copy, built in document order the way the runbook writes it: step 0's three pipeline
    lines (its `grep`, its `sed` and its `tee` go together, so the fence they lived in stays a set
    of complete commands an operator could paste) are taken out, and the next snapshot step - with
    its own grep, sed and tee - is appended as the fenced block right after it. The two
    implementations answer that document differently: the command-bounded one reads the appended
    step's own filter, while the forward-unbounded search that used to locate step 0 read step 0's
    grep together with the appended step's sed - halves of two different commands, a pipeline the
    runbook tells nobody to run, which both step-0 cases then asserted about (measured 2026-11-27
    against the pre-fix file)."""
    text = _handoff_text()
    step0 = snapshot_filter_blocks(text)[0]
    pipeline = [line for line in step0.splitlines()
                if "grep -E '" in line or "| sed -E" in line
                or ("| tee" in line and SNAPSHOT_TARGET in line)]
    if len(pipeline) != 3:
        raise AssertionError(
            f"this control expects step 0's pipeline to be three physical lines (grep, sed, tee) "
            f"and found {len(pipeline)}: {pipeline}. It cannot remove the pipeline it is replacing, "
            "so it must be re-pointed rather than left measuring nothing")
    live_grep, live_sed = step0_filters(text)
    if not any("grep -E '" + live_grep in line for line in pipeline) or \
            not any("sed -E '" + live_sed in line for line in pipeline):
        raise AssertionError(
            "the lines this control strips do not carry the halves of the filter the reader takes "
            "as step 0's, so the doctored document no longer tests the pairing it names")
    kept = [line for line in step0.splitlines() if line not in pipeline]
    broken = "\n".join(kept).rstrip() + "\n"
    decoy_grep = cross_block_decoy_grep()
    decoy = _snapshot_step_fence(decoy_grep)
    fence_at = text.index(step0) + len(step0)
    tail = text[fence_at:]                      # starts with the block's closing fence
    if not tail.startswith("```"):
        raise AssertionError(
            "this control no longer knows where the snapshot block's fence is, so it cannot place "
            "the appended step and must be re-pointed rather than left measuring nothing")
    doctored = text[:text.index(step0)] + broken + "```" + "\n\n" + decoy + tail[3:]
    # Assert the answer, not that it appears somewhere: `snapshot_filter_commands` only yields
    # commands that carry a grep, a sed and the target, and `_filters_of` takes both halves out of
    # the one string it was handed, so "the pair is inside one such command" is true by construction
    # and could never report a cross-block pairing (measured 2026-11-27).
    expected = [(decoy_grep, SNAPSHOT_STEP_SED)]
    seen = snapshot_filters(doctored)
    if seen != expected:
        raise AssertionError(
            f"a runbook whose step-0 pipeline was removed and whose next snapshot step was appended "
            f"as its own block answers {seen}, expected {expected}: either the halves come from "
            "different fenced blocks - so both step-0 cases would assert about a pipeline the "
            "operator is never told to run - or the appended step is not being read at all and this "
            "control has stopped measuring anything")


def control_extraction_survives_a_reworded_comment_line() -> None:
    """A comment line inside the snapshot block is the runbook's own wording and moves every cycle;
    the command lines are what the operator runs. The extractor used to find step 0 by one sentence
    of that comment, so rewording it alone reddened both step-0 cases with a message blaming a
    missing snapshot step (measured 2026-11-27: two synonyms of the sentence each did it)."""
    text = _handoff_text()
    live = step0_filters(text)
    comment = next((line for line in snapshot_filter_blocks(text)[0].splitlines()
                    if line.lstrip().startswith("#")), "")
    if not comment:
        raise AssertionError(
            "the snapshot block carries no comment line, so this control can no longer measure "
            "whether the extraction ignores comment wording")
    if text.count(comment) != 1:
        raise AssertionError(
            f"the comment line this control rewords occurs {text.count(comment)} times in the "
            "document, so `replace(..., 1)` would edit a different copy (or none in the block) and "
            "the control would report ok having reworded nothing the reader sees")
    reworded = text.replace(comment, "# reworded by an editor; every command line untouched", 1)
    if step0_filters(reworded) != live:
        raise AssertionError(
            f"rewording one comment line changed the filter this file reads ({live} -> "
            f"{step0_filters(reworded)}), so the extraction still hangs off a sentence of prose "
            "rather than off the command the operator runs")


def control_snapshot_filter_naming_no_defined_name_is_rejected() -> None:
    """A snapshot filter whose name list matches nothing the repo defines is checked and measures
    nothing: both halves of the redaction check iterate over the names that filter's own grep
    selects, so with none selected the case reports ok having withheld no credential and kept no
    knob (measured 2026-11-27 on the pre-fix case: the live runbook plus such a step ran green, and
    a document whose only snapshot filter named two credentials and no knob also ran green)."""
    _expect_fail(
        lambda: check_every_snapshot_filter_is_checked(
            _handoff_text() + _snapshot_step_fence("^(NOT_A_KNOB|ALSO_NOT_A_KNOB)=")),
        "a snapshot step whose grep selects no name `.env_sample` defines",
    )


def control_credential_only_snapshot_step_is_accepted() -> None:
    """The floor must not fire on the legal shape of a narrow step.

    A step that exists to prove no key-shaped value reached the log names only credentials, so its
    snapshot carries no knob and its keeping half is empty by the document's own choice - it still
    gets the leakage check, which has teeth (the two names are real: `.env_sample` defines both, and
    `check_step0_redaction` demands their values be withheld). Refusing that shape would redden a
    correct runbook for its prefix list rather than for a leak, which is the over-firing direction
    this file's controls measure as well.

    It asserts that the appended step was read before requiring the guard to pass: this file's other
    controls fail by raising, so a success-direction control that only demanded "no exception" would
    still print ok if the reader stopped seeing the injected step at all - which is exactly the
    narrowing (a new spelling the three literals miss) this control exists to catch."""
    text = _handoff_text()
    live = snapshot_filters(text)
    only_grep = credential_pair_grep()
    doctored = text + _snapshot_step_fence(only_grep)
    expected = (only_grep, SNAPSHOT_STEP_SED)
    seen = snapshot_filters(doctored)
    if seen != live + [expected]:
        raise AssertionError(
            f"appending a credentials-only snapshot step answers {seen}, expected {live + [expected]}: "
            "the step this control hands the guard is not being read, so a pass proves nothing")
    check_every_snapshot_filter_is_checked(doctored)


def control_knob_only_snapshot_step_is_accepted() -> None:
    """The other shape the conditional probe exists for: a step that snapshots knobs only.

    `check_step0_redaction` reads the marker out of the program under test for
    `credential_names[0]`, and guards that read with `if credential_names else None`, because a step
    grepping only plain knobs meets no credential line and has no leakage to decide. Measured
    2026-12-01, deleting that conditional left this file green at 19/19: the knobs-only shape had no
    case, so the load-bearing half of the helper was policed by nothing, and the day an operator writes
    such a step the guard dies with a bare `IndexError` where every neighbour prints a named verdict.
    This is the mirror of `control_credential_only_snapshot_step_is_accepted`, which covers the shape
    where the probe *does* run; between them the two shapes the conditional can meet are both in the
    file, which is what makes removing it a red run rather than a quiet one.

    Like the control it mirrors, it asserts the injected step was read before demanding the guard pass:
    a success-direction control that only demanded "no exception" would print ok even if the reader
    stopped seeing the step, and then this case would be reporting on the live document instead."""
    text = _handoff_text()
    live = snapshot_filters(text)
    live_grep, live_sed = step0_filters(text)
    only_grep = knob_pair_grep()
    doctored = text + _snapshot_step_fence(only_grep, live_sed)
    expected = (only_grep, live_sed)
    seen = snapshot_filters(doctored)
    if seen != live + [expected]:
        raise AssertionError(
            f"appending a knobs-only snapshot step answers {seen}, expected {live + [expected]}: the "
            "step this control hands the guard is not being read, so a pass proves nothing")
    credentials, plain = fixture_from_env_sample(only_grep)
    if credentials or len(plain) != 2:
        raise AssertionError(
            f"{only_grep!r} was meant to select two plain knobs and no credential, and the fixture "
            f"derived from it is credentials={credentials} plain={plain}: the shape this control "
            "asserts is then not the shape the guard is being handed")
    check_every_snapshot_filter_is_checked(doctored)


def control_knob_only_step_that_withholds_a_knob_is_rejected_through_the_loop() -> None:
    """The knobs-only step's keeping half, demanded through the live loop and not through the helper.

    Two teeth, one injection. The step greps the same two plain knobs the acceptance control above
    uses, and carries `SNAPSHOT_STEP_SED`, which rewrites every value it is handed - so it promises to
    keep two knobs and keeps neither, and the keeping half of `check_step0_redaction` has to name
    them. That half is not reachable from the acceptance control, which injects step 0's own name rule
    and therefore holds its keeping assertion true by construction; nor from a `return` taken early on
    an empty credential list, which is the shape that left the keeping half unpined.

    The failure arrives through `check_every_snapshot_filter_is_checked`'s loop, which is the second
    and larger point: this is the only place the file demands that the loop *call* the check. Measured
    2026-12-01 on the tree that added the acceptance control - replacing that loop's call with `pass`
    left the file printing 5/5 claims and 20/20 controls, exit 0, because the controls that do exercise
    the helper call it directly and so prove the helper works without proving that the runbook's own
    filter is judged. The live claim that decides whether step 0 withholds the keys was the one left
    reporting ok on nothing, and that snapshot is what later agent sessions read back into model
    context.

    The message is checked, not just the raise: `_expect_fail` discards it, and an `IndexError` from a
    removed conditional or the empty-fixture floor would otherwise be reported as this failure."""
    text = _handoff_text()
    live = snapshot_filters(text)
    only_grep = knob_pair_grep()
    doctored = text + _snapshot_step_fence(only_grep, SNAPSHOT_STEP_SED)
    expected = (only_grep, SNAPSHOT_STEP_SED)
    seen = snapshot_filters(doctored)
    if seen != live + [expected]:
        raise AssertionError(
            f"appending a knobs-only step that withholds every value answers {seen}, expected "
            f"{live + [expected]}: the step this control hands the guard is not being read, so a "
            "failure raised over some other step would be reported as this one")
    names = fixture_from_env_sample(only_grep)[1]
    if len(names) != 2:
        raise AssertionError(
            f"{only_grep!r} was meant to select two plain knobs and the fixture derived from it is "
            f"{names}: the keeping half is then demanded of a different number of names than the step "
            "under test promises to keep")
    try:
        check_every_snapshot_filter_is_checked(doctored)
    except AssertionError as exc:
        message = str(exc)
        if "withholds non-credential knobs it must keep" not in message:
            raise AssertionError(
                f"a knobs-only step that withholds both its knobs failed with {message!r}, which names "
                "the keeping half of the redaction check: the step was read, but not for the reason "
                "this control asserts")
        missing = [name for name in names if name not in message]
        if missing:
            raise AssertionError(
                f"the refusal of a knobs-only step that withholds both its knobs did not name {missing} "
                f"(message: {message!r}): an operator told that knobs are withheld has to know which "
                "two, or they go looking through the runbook")
        return
    raise AssertionError(
        "the guard reported ok against a knobs-only step that withholds the two knobs it promises to "
        "keep: either the keeping half of the redaction check stopped running, or "
        "`check_every_snapshot_filter_is_checked` stopped calling it, and the live claim about step 0 "
        "then measures nothing behind its ok")


def control_snapshot_pipelines_on_one_line_are_read_apart() -> None:
    """`&&`, `||` and `;` join pipelines into one line the operator pastes as one command, but each
    half of a filter still has to come from the pipeline that writes the snapshot file.

    A fence holding one line - `grep .env` for its own purposes, then the snapshot pipeline after a
    joiner - carries a grep, a sed and the target, so a reader that folds lines but not command lists
    takes the first segment's grep with the second segment's sed and reports a filter the document
    ships nowhere, which both step-0 cases then assert about (measured 2026-11-27 on the pre-fix
    reader, which answered `^(MAX_CONTEXT_LINES)=` for exactly this document).

    Every joiner `_split_command_list` claims to split on is run through here, not just `&&`: a
    control that injects one spelling leaves the other two branches of that splitter with no fixture,
    and the branch count is what a later reader trusts (measured 2026-11-27 - deleting the `;` branch
    or narrowing the two-token test to `&&` alone left this file green while the module docstring,
    `_shell_commands` and this splitter's own comment all still promised three)."""
    text = _handoff_text()
    live = snapshot_filters(text)
    noise_grep, snapshot_grep = same_line_noise_grep(), credential_pair_grep()
    expected = [(snapshot_grep, SNAPSHOT_STEP_SED)]
    for joiner in ("&&", "||", ";"):
        line = (f"grep -E '{noise_grep}' .env {joiner} "
                f"grep -E '{snapshot_grep}' .env | sed -E '{SNAPSHOT_STEP_SED}' "
                f"| tee ~/tts_bump_logs/{SNAPSHOT_TARGET}")
        doctored = text + "\n```bash\n" + line + "\n```\n\n"
        seen = snapshot_filters(doctored)
        if seen != live + expected:
            raise AssertionError(
                f"two pipelines folded onto one line and joined with {joiner!r} answer {seen}, "
                f"expected {live + expected}: the snapshot step's own grep was traded for the "
                "neighbouring pipeline's, so the step-0 cases would redact a file the runbook never "
                "tells anyone to write")


def control_definitions_outside_the_plain_shape_are_invisible_to_both_sides() -> None:
    """Step 0's grep and `env_sample_definitions()` select one shape - a name at column 0 - and the
    app's own reader honours more of it.

    Measured 2026-11-28 with the locked `python-dotenv` 1.2.2: `NAME=v`, `  NAME=v`, `export NAME=v`,
    `NAME = v` and a quoted `'NAME'=v` all come back with their values, and a later spelling of a name
    the file has already defined **wins**. So a knob spelled any of those ways is live in the render
    and absent from the snapshot, and the redaction fixture this file derives from
    `env_sample_definitions()` shrinks by the same amount. That direction is an omission, not a leak:
    the widened spellings never reach the `sed`, so nothing unredacted enters the log dir - only true
    while both sides key on the same shape, because widen the grep alone and an indented `*_API_KEY=`
    line reaches the `sed` unanchored and is copied in cleartext. There is a third direction, which
    the runbook's "look for the other spellings" advice does not reach: with `KNOB=plain` earlier in
    the file and `  KNOB=indented` later, the app reads `indented` while the snapshot records `plain`,
    so a knob that is *present* in the snapshot can carry a value no render ever used, and the
    operator is never told to go looking. Pinned here and stated in step 0's comment.

    Three teeth. (1) The shipped filter, run through real grep, answers for all three spellings of one
    defined knob and one defined credential: only the column-0 lines survive, the credential's value
    withheld and its indented sibling gone entirely - and `python-dotenv` answers that same input with
    the *last* spelling, which is the shadowing pair above. (2) Step 0's grep run over `.env_sample`
    itself yields exactly the names `env_sample_definitions()` returns, and the same pair is held over
    one name per spelling, because a sample written entirely at column 0 cannot see a reader
    widening: with the reader regex widened to `^[ \t]*(?:export[ \t]+)?` and step 0's grep left
    alone, the sample-level comparison still passed on all 64 names (measured 2026-11-28) while the
    two shapes had moved apart. That is the pair agreeing, which an earlier version of this docstring
    claimed while its code held one side. (3) `python-dotenv` and `env_sample_definitions()` define the
    same names over `.env_sample`, compared against the parser itself instead of a hand-written
    pattern for the spellings one review had enumerated: `NAME = v` and `'NAME'=v` are honoured by the
    parser and were missed by that pattern, so they were invisible on *both* sides of the difference -
    renaming one credential line to `NAME = v` dropped it from the defined-name set (64 to 63) and
    from the redaction fixture's credentials (6 to 5) with all 20 cases green, measured 2026-11-28."""
    text = _handoff_text()
    live_grep, live_sed = step0_filters(text)
    defs = env_sample_definitions()
    # Both names come from `defined_names`, taken here rather than at import: this control demonstrates
    # a *shape*, so which plain knob and which credential it writes is not a fact it needs, and a
    # hand-picked `TTS_MODEL` made an unrelated rename in `.env_sample` redden it on its own floor
    # (measured 2026-11-30: renaming that knob left this control answering "re-point it rather than let
    # it report ok on nothing" with the shape untouched). `defined_names` also refuses a sample with too
    # few names, which is the same floor the old local check carried, in the one place that holds it.
    knob = defined_names(1, credentials=False)[0]
    credential = defined_names(1, credentials=True)[0]
    stdin = (f"{knob}=plain\n  {knob}=indented\nexport {knob}=exported\n"
             f"{credential}=real-value\n  {credential}=real-value\n")
    kept = _run_step0_pipeline(live_grep, live_sed, stdin).splitlines()
    marker = step0_withheld_placeholder(live_grep, live_sed, credential)
    if kept != [f"{knob}=plain", f"{credential}={marker}"]:
        raise AssertionError(
            f"step 0's filter answered {kept} for the three spellings dotenv all honours; the shape it "
            f"selects is `{live_grep}`, so only the column-0 lines belong in the snapshot - and an "
            "indented credential reaching the sed would be copied there in cleartext")
    # The shadowing pair, on the input this control already writes. Both answers are pinned so the
    # direction the runbook and `docs/decisions.md`'s entry on step 0's snapshot filter (under its "The
    # operator's evidence trail" heading, which holds that entry alone) tell the operator stays true:
    # dotenv takes the last spelling, the snapshot keeps the first, and nothing else here says so.
    app_value = dotenv_values(stream=StringIO(stdin)).get(knob)
    if app_value != "exported" or f"{knob}=plain" not in kept:
        raise AssertionError(
            f"for {stdin!r} the app reads {app_value!r} where the snapshot keeps "
            f"{[ln for ln in kept if ln.startswith(knob)]}. Step 0's comment and the `docs/decisions.md` "
            "entry on step 0's snapshot filter state that gap in one direction (a missing knob) while "
            "the render actually "
            "prefers the later spelling, so whichever side moved, the sentence that tells the operator "
            "what to read out of the snapshot has to move with it")
    sample_text = ENV_SAMPLE.read_text(encoding="utf-8")
    grep_names = {line.split("=", 1)[0]
                  for line in _run_step0_pipeline(live_grep, live_sed, sample_text).splitlines()}
    grep_only = sorted(grep_names - set(defs))
    reader_only = sorted(set(defs) - grep_names)
    if grep_only or reader_only:
        raise AssertionError(
            f"step 0's own grep run over `.env_sample` and `env_sample_definitions()` no longer "
            f"select one name set: the grep alone selects {grep_only}, the reader alone "
            f"{reader_only}. Either side moved to a different shape while the other stayed put, and "
            "each of those states has a silent failure - a name the grep cannot select is a live knob "
            "the snapshot never mentions, and a name the grep selects that the redaction rule does "
            "not know is a value copied to the log dir in cleartext.")
    # The same pair held over the spellings the sample does not happen to contain, because a sample
    # written entirely at column 0 cannot tell a widened reader from a stable one: with the reader
    # regex widened to `^[ \t]*(?:export[ \t]+)?` and step 0's grep left alone, the comparison above
    # still passed on all 64 names (measured 2026-11-28) while the two shapes had moved apart - which
    # is the state where an indented credential reaches the `sed` in cleartext or a live knob leaves
    # the snapshot unmentioned. One distinct name per spelling, so a name that becomes visible to one
    # side cannot hide behind another spelling of a name both sides already select.
    #
    # The fifth arm is a name written in lower case, and it pins the character class rather than the
    # shape. Every name in `.env_sample` and every name the probe above carries is upper case, so a
    # grep widened to `[A-Za-z0-9_]` matched this control on all 64 names (measured 2026-11-28) while
    # the two sides had stopped keying on one class: the widened grep hands a `guard_shape_e_api_key=`
    # line to a `sed` anchored on upper case, which has no credential rule to withhold it with, so the
    # secret goes into `~/tts_bump_logs/` in cleartext with the whole file green - that last link is
    # pinned below rather than argued, because widening the shipped `sed`'s credential words to cover
    # lower case left all five claims and every control green (measured 2026-11-28) while the comment
    # and the board still promised the cleartext. That argument needs the lower-case name to be one an
    # app reader would honour, and the comparison further down reads only `.env_sample`, whose names
    # are all upper case, so the probe is fed to the parser too.
    #
    # Each arm is written once, as (spelling, name, value) with the line built from the parts: the
    # probe text, the names the parser is expected to return and the values it is expected to return
    # all come from this one list, so rewording an arm's value moves its own expectation and leaves no
    # second literal behind to blame the parser for agreeing with the probe (measured 2026-11-28, when
    # the expected value sat beside the probe as its own copy and rewording the arm printed "parsed as
    # 'guard-secret', not its written value" - the parse answering exactly as written, and the
    # operator sent to python-dotenv for a test that had two copies of one fact).
    shape_probe_arms = [
        ("{name}={value}", "GUARD_SHAPE_A", "plain"),
        ("  {name}={value}", "GUARD_SHAPE_B", "indented"),
        ("export {name}={value}", "GUARD_SHAPE_C", "exported"),
        ("{name} = {value}", "GUARD_SHAPE_D", "spaced"),
        ("{name}={value}", "guard_shape_e_api_key", "lowercase"),
    ]
    shape_probe_lines = [spell.format(name=n, value=v) for spell, n, v in shape_probe_arms]
    shape_probe = "".join(f"{line}\n" for line in shape_probe_lines)
    probe_grep = sorted({line.split("=", 1)[0] for line in
                         _run_step0_pipeline(live_grep, "s/$//", shape_probe).splitlines()})
    probe_reader = sorted({name for name, _ in ENV_DEFINITION_RE.findall(shape_probe)})
    if probe_grep != probe_reader:
        raise AssertionError(
            f"over {shape_probe!r} step 0's grep selects {probe_grep} and this file's name reader "
            f"selects {probe_reader}. The two are meant to key on one shape - an upper-case name at "
            "column 0 with its `=` immediately after - and a one-sided move is what turns the "
            "snapshot into a "
            "cleartext copy (grep wider) or a record missing a live knob (grep narrower) with every "
            "case green.")
    # The lower-case credential name through the filter that ships, with the grep widened to the class
    # the comment above says would select it: the `sed` keeps the whole line, which IS the cleartext
    # the comment promises. Pinning it here is what notices if the `sed` side ever moves.
    lower_arms = [(spell.format(name=n, value=v), n, v)
                  for spell, n, v in shape_probe_arms if not n.isupper()]
    if len(lower_arms) != 1:
        raise AssertionError(
            f"this control needs exactly one lower-case arm in `shape_probe_arms` and found "
            f"{[a[1] for a in lower_arms]}: the character-class argument above and the cleartext check "
            "below are both about that one arm, so re-point them rather than let them compare nothing")
    lower_arm = lower_arms[0]
    widened = _run_step0_pipeline("[A-Za-z0-9_]+=", live_sed, f"{lower_arm[0]}\n").splitlines()
    if widened != [lower_arm[0]]:
        raise AssertionError(
            f"run with the grep widened to `[A-Za-z0-9_]+=`, the shipped filter {live_sed!r} answered "
            f"{widened} for the lower-case credential arm {lower_arm[0]!r}, expected "
            f"[{lower_arm[0]!r}]: the argument above - and the board's cleartext trade - rests on that "
            "`sed` being anchored on upper case and therefore having no rule to withhold a lower-case "
            "credential name. If it gained one, say so here and narrow the comment and the board line, "
            "because the cleartext they describe would no longer be what the step does.")
    # The parser's answer over the same probe. The label of this control claims `python-dotenv`
    # honours every spelling the probe carries, lower case included, and the leak argument above
    # rests on that claim; until 2026-11-28 no parser input in this control carried a lower-case name
    # (the stdin above is parsed for one knob's value, and the name-set comparison further down reads
    # `.env_sample`, whose 64 names are all upper case), so nothing held the lower-case half. The
    # claim held here is the weaker one the argument actually needs - the parser returns every name
    # the probe defines, which is strictly more than the grep or the reader can select.
    probe_names = {name for _, name, _ in shape_probe_arms}
    probe_parsed = dotenv_values(stream=StringIO(shape_probe))
    if set(probe_parsed) != probe_names:
        raise AssertionError(
            f"this control writes one arm per spelling for {sorted(probe_names)}, and "
            f"`python-dotenv` answers {sorted(probe_parsed)} - missing "
            f"{sorted(probe_names - set(probe_parsed))}, extra "
            f"{sorted(set(probe_parsed) - probe_names)}. The label of this control says the parser "
            "honours every spelling the probe carries, lower case included, and the cleartext-leak "
            "argument above rests on the lower-case arm being a name a reader honours; an arm whose "
            "name the parser does not return pins an input nothing reads, and an arm the parser "
            "returns under another name means the probe no longer writes what this control thinks it "
            "writes.")
    written_values = {name: value for _, name, value in shape_probe_arms}
    wrong_values = {n: probe_parsed.get(n) for n, v in written_values.items()
                    if probe_parsed.get(n) != v}
    if wrong_values:
        raise AssertionError(
            f"this control writes the arms as {written_values} and `python-dotenv` answers "
            f"{wrong_values}: the parse disagrees with what the probe literally says. The expectation "
            "is the probe's own arm list, so a reworded arm moves it and a failure here is the parser "
            "reading an arm differently - which for the lower-case arm is the arm the cleartext-leak "
            "argument rests on.")
    parser_names = set(dotenv_values(ENV_SAMPLE))
    parser_only = sorted(parser_names - set(defs))
    reader_blind = sorted(set(defs) - parser_names)
    if parser_only or reader_blind:
        raise AssertionError(
            f"`python-dotenv` and `env_sample_definitions()` disagree about what `.env_sample` "
            f"defines: the parser alone sees {parser_only}, the reader alone {reader_blind}. A name "
            "the reader skips is live in the render, absent from the snapshot, and gone from the "
            "redaction fixture and claim 2's cross-check with every case green - which is why this "
            "compares the parser's answer to the reader's instead of a hand-written pattern for the "
            "spellings to look out for: the pattern and the reader agreed on `NAME = v` and `'NAME'=v` "
            "and both missed them.")


def control_a_joiner_inside_a_quoted_program_does_not_split() -> None:
    """`_split_command_list` splits on `&&`, `||` and `;` only when they sit outside quotes, because a
    `sed -E` program or an ERE can hold all three - and a program with two statements separated by
    `;` is the ordinary shape of one.

    That promise had no fixture: deleting the quote-tracking lines left all five claims and
    every other control green (measured 2026-11-28), while the module docstring, `_shell_commands`
    and this splitter's own comment all still promised quote-awareness. The mis-read it would have
    allowed is fail-open, not loud: split at a `;` inside the `sed` program, the grep and the
    snapshot target land in different segments, neither segment carries the three literals
    `snapshot_filter_commands` looks for, and the step disappears from `snapshot_filters` - so
    `check_every_snapshot_filter_is_checked` simply checks one filter fewer and prints ok.

    The control therefore asserts the read pair, not the absence of an exception: a reader that lost
    quote-awareness answers with the live runbook's filters only, and that is a different list.

    Its grep is derived, not spelled out: this control runs the doctored document through
    `check_every_snapshot_filter_is_checked`, so the injected step's names have to be names
    `.env_sample` defines, and hardcoding two of them made this control about the sample's contents -
    measured 2026-11-28, renaming those two entries in the sample reddened this control and the
    credential-only one with "greps a pattern that selects no name `.env_sample` defines", a message
    about a rename on a control about quoting, while the derived names followed the sample and stayed
    green. `defined_names` is where that now comes from."""
    text = _handoff_text()
    live = snapshot_filters(text)
    sed_program = (r"s/^(([A-Za-z0-9_]+_)?(KEY|TOKEN|SECRET|PASSWORD))=.*/\1=<value withheld>/; "
                   r"s/[[:space:]]+$//")
    snapshot_grep = credential_pair_grep()
    line = (f"grep -E '{snapshot_grep}' .env | sed -E '{sed_program}' "
            f"| tee ~/tts_bump_logs/{SNAPSHOT_TARGET}")
    doctored = text + "\n```bash\n" + line + "\n```\n\n"
    expected = [(snapshot_grep, sed_program)]
    seen = snapshot_filters(doctored)
    if seen != live + expected:
        raise AssertionError(
            f"a snapshot step whose `sed -E` program holds a `;` answers {seen}, expected "
            f"{live + expected}: the splitter cut the command inside the quotes, so the step is not "
            "read as a filter at all and the guard checks one snapshot step fewer than the runbook "
            "ships")
    check_every_snapshot_filter_is_checked(doctored)
    # The double-quoted half of the same branch, which no fixture reached: narrowing
    # `if char in "\"'":` to single quotes alone left every claim and control green (measured
    # 2026-11-28) while a step that carries its snapshot target inside a double-quoted `bash -c`
    # program depends on it. Read as one command it is a filter; a splitter blind to double quotes
    # ends the command at the `;` inside those quotes, the segment that holds the `tee` target stops
    # carrying the grep or the sed, and the step disappears from the checked set.
    dq_line = (f"grep -E '{snapshot_grep}' .env | sed -E '{sed_program}' "
               f'| xargs -I{{}} bash -c "cp {{}} /tmp/x; tee ~/tts_bump_logs/{SNAPSHOT_TARGET}"')
    dq_doctored = text + "\n```bash\n" + dq_line + "\n```\n\n"
    dq_seen = snapshot_filters(dq_doctored)
    if dq_seen != live + expected:
        raise AssertionError(
            f"a snapshot step whose target sits inside a double-quoted program answers {dq_seen}, "
            f"expected {live + expected}: the splitter ended the command at the `;` inside the double "
            "quotes, so the segment holding the snapshot target no longer carries the grep or the sed "
            "and the guard checks one snapshot step fewer than the runbook ships")
    check_every_snapshot_filter_is_checked(dq_doctored)


def control_snapshot_filters_never_pair_two_commands() -> None:
    """A returned (grep, sed) pair has to come from one command the operator can paste.

    Doctored copy of the live runbook: the fence that holds step 0 loses only its `sed` line - its
    `grep`, its `tee` and every other step in that fence stand untouched - and a second snapshot
    pipeline of its own (a different prefix list, its own `sed`, the same target file) is appended
    later inside that SAME fence, which is where a later step naturally goes: the live snapshot
    fence already carries steps 0, 1, 1c and 2. The fence-level reader answered that document with
    step 0's grep and the appended pipeline's `sed` - one command's first grep plus one command's
    first sed, a pipeline the runbook ships nowhere - and the command-level reader answers with the
    appended pipeline alone (both measured 2026-11-27, the first against the pre-fix file)."""
    text = _handoff_text()
    block = snapshot_filter_blocks(text)[0]
    sed_lines = [line for line in block.splitlines() if "| sed -E" in line]
    if len(sed_lines) != 1:
        raise AssertionError(
            "this control expects exactly one `sed -E` line in the live snapshot fence (the one it "
            f"removes) and found {len(sed_lines)}, so it can no longer build the doctored document "
            "and must be re-pointed rather than left measuring nothing")
    decoy_grep = within_fence_decoy_grep()
    decoy_lines = _snapshot_step_lines(decoy_grep)
    doctored_block = "\n".join(
        line for line in block.splitlines() if "| sed -E" not in line).rstrip()
    doctored_block = doctored_block + "\n" + decoy_lines
    doctored = text.replace(block, doctored_block, 1)
    expected = [(decoy_grep, SNAPSHOT_STEP_SED)]
    seen = snapshot_filters(doctored)
    if seen != expected:
        raise AssertionError(
            f"a snapshot step added inside the live fence answers {seen}, expected {expected}. The "
            "runbook ships one pipeline there and the appended one next to it; anything else is a "
            "filter assembled from two commands - the step-0 cases would then assert about a "
            "pipeline the operator is never told to run")
    if step0_filters(doctored) != expected[0]:
        raise AssertionError(
            f"step0_filters picked {step0_filters(doctored)!r} out of a document whose step-0 "
            "pipeline lost its sed line, so the reader is still pairing halves across commands")


def control_boot_guard_reports_a_skip_not_an_ok() -> None:
    """A wrapper that execs an absolute path makes the PATH prefixes irrelevant - and then the boot
    case has measured nothing, so it must report SKIPPED, which the runner shows separately,
    not `ok`."""
    outcome = check_boot_steps_state_the_path(BOOT_FIXTURE_STEP5_UNPREFIXED, WRAPPER_WITHOUT_EXECVP)
    if outcome != SKIPPED:
        raise AssertionError(
            f"with a wrapper that does not exec a PATH-resolved vllm the boot case returned "
            f"{outcome!r}, and the runner would have printed `ok` for a case that checked nothing"
        )


def control_step5_without_the_prefix() -> None:
    _expect_fail(
        lambda: check_boot_steps_state_the_path(BOOT_FIXTURE_STEP5_UNPREFIXED),
        "a runbook where only step 2's command carries the PATH prefix",
    )
    try:
        check_boot_steps_state_the_path(BOOT_FIXTURE_BOTH_PREFIXED)
    except AssertionError as exc:
        raise AssertionError(
            "the boot guard fails even when both boot commands carry the PATH prefix, so it is "
            f"looking for something else: {exc}"
        )


def control_boot_note_cannot_answer_for_the_command() -> None:
    """Prose is no longer what claim 3 reads, in both directions.

    Three documents, each measured 2026-11-28 against the case as it stood until then - a needle of
    `PATH|activate|venv/bin on` over the step's region, which every one of them satisfied: the live
    runbook with the prefix stripped from BOTH boot commands while every comment keeps its
    venv-on-PATH sentence; a runbook whose two comments state the requirement in prose and whose
    commands carry nothing (the shape the runbook itself shipped); and a comment that DENIES the
    requirement over a command that lacks the prefix, which is the same prose read the other way and
    is what `BOOT_FIXTURE_STEP5_UNPREFIXED` spells. All three must redden. The fourth check runs the
    other way - the live document with every `PATH` word in a comment rewritten - and must still
    pass, because the commands are what carry the requirement now and no amount of comment editing
    may be what turns this case green."""
    text = _handoff_text()
    prefix_on_both = f'{BOOT_COMMAND_PREFIX} .venv/bin/python scripts/serve_qwen3_tts.py'
    stripped = text.replace(prefix_on_both, ".venv/bin/python scripts/serve_qwen3_tts.py")
    removed = text.count(prefix_on_both)
    if removed != 2:
        raise AssertionError(
            f"this control expects the PATH prefix on exactly both boot commands and found "
            f"{removed}, so it can no longer build the stripped document and must be re-pointed "
            "rather than left comparing nothing")
    _expect_fail(
        lambda: check_boot_steps_state_the_path(stripped),
        "both boot commands stripped of their PATH prefix while the comments still describe it",
    )
    _expect_fail(
        lambda: check_boot_steps_state_the_path(BOOT_FIXTURE_NOTE_ONLY),
        "a runbook whose two comments state the PATH requirement - in the assertion form and, with "
        "the same words, in the denial form - and whose commands carry nothing",
    )
    prose_free = "\n".join(
        line.replace("PATH", "the search path") if line.lstrip().startswith("#") else line
        for line in text.splitlines())
    if prose_free == text:
        raise AssertionError(
            "no comment line in the runbook mentions PATH, so the comment-free document this check "
            "needs was never built")
    try:
        check_boot_steps_state_the_path(prose_free)
    except AssertionError as exc:
        raise AssertionError(
            "renaming PATH inside the comments alone reddens the boot case, so a sentence is still "
            f"what the case reads: {exc}")


def control_doc_pointer_case_refuses_an_injected_pointer() -> None:
    """Claim 5's bite in both directions. The live doc has to pass the case (the live case says so
    too, but the control pins it so a green run cannot rest on a check that quietly never fired);
    an injected legal `file.py:42` code cite must still pass, because the runbook cites code by
    line constantly and a case that bans those would be refused by the operator, not obeyed; and
    each banned shape - an injected `something.md:42`, an "at line 77" reading that names a `.md`
    file - has to be refused."""
    text = _handoff_text()
    check_no_doc_pointers(text)  # the live doc has to pass, or the case over-fires

    legal = text + "\n\nRead `scripts/serve_qwen3_tts.py:42` before the boot step.\n"
    try:
        check_no_doc_pointers(legal)
    except AssertionError as exc:
        raise AssertionError(
            "the doc-pointer case refused an injected `scripts/serve_qwen3_tts.py:42` code cite, so "
            f"it is banning the cite style the runbook is written in, not just doc pointers: {exc}"
        )

    injected = text + "\n\nAs `docs/something.md:42` shows.\n"
    _expect_fail(
        lambda: check_no_doc_pointers(injected),
        "a doc carrying an injected `something.md:42` line-number pointer into a document",
    )

    phrase = text + "\n\nSee `docs/some_plan.md`, at line 77.\n"
    _expect_fail(
        lambda: check_no_doc_pointers(phrase),
        'a doc carrying an injected "at line 77" reading attributed to a `.md` file',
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
    ("the doc holds no line-number pointer into a .md file", live_no_doc_pointers),
]

CONTROLS = [
    ("control: pre-fix credential filter is rejected", control_previous_sed_withholds_a_count),
    ("control: hand-written credential fixture is rejected", control_handwritten_credential_fixture_is_rejected),
    ("control: narrowed grep prefix list is rejected", control_narrower_grep_loses_knobs),
    ("control: a filter that cannot write the snapshot is named, not called a leak",
     control_a_dead_filter_is_reported_as_a_dead_filter_not_a_leak),
    ("control: rewording the snapshot marker is not a cleartext copy",
     control_a_reworded_snapshot_marker_is_not_reported_as_a_cleartext_copy),
    ("control: a credential rule spelled as a name list is not reported as a leak",
     control_a_credential_rule_spelled_as_a_name_list_is_not_reported_as_a_leak),
    ("control: a credential rule keyed on the value shape is not reported as a leak",
     control_a_credential_rule_keyed_on_the_value_shape_is_not_reported_as_a_leak),
    ("control: filter halves are never taken from two fenced blocks",
     control_step0_filters_cannot_pair_two_blocks),
    ("control: a reworded comment line does not move the extraction",
     control_extraction_survives_a_reworded_comment_line),
    ("control: two pipelines on one line are read as two commands",
     control_snapshot_pipelines_on_one_line_are_read_apart),
    ("control: a `;` inside a quoted sed program does not split the command",
     control_a_joiner_inside_a_quoted_program_does_not_split),
    ("control: step 0's grep and this file's reader agree on one name shape (`export`, indented, "
     "spaced, lower-case, and `python-dotenv` honours all of them)",
     control_definitions_outside_the_plain_shape_are_invisible_to_both_sides),
    ("control: a snapshot filter naming no defined name is rejected",
     control_snapshot_filter_naming_no_defined_name_is_rejected),
    ("control: a credential-only snapshot step is accepted",
     control_credential_only_snapshot_step_is_accepted),
    ("control: a knobs-only snapshot step is accepted",
     control_knob_only_snapshot_step_is_accepted),
    ("control: a knobs-only step that withholds a knob is rejected through the live loop",
     control_knob_only_step_that_withholds_a_knob_is_rejected_through_the_loop),
    ("control: a filter added inside the live fence is read as its own command",
     control_snapshot_filters_never_pair_two_commands),
    ("control: step 5 whose boot command lacks the PATH prefix is rejected",
     control_step5_without_the_prefix),
    ("control: a PATH sentence in a comment cannot answer for a boot command",
     control_boot_note_cannot_answer_for_the_command),
    ("control: a wrapper that needs no PATH reports a skip, not an ok", control_boot_guard_reports_a_skip_not_an_ok),
    ("control: an injected doc pointer or a doc-line phrase is rejected", control_doc_pointer_case_refuses_an_injected_pointer),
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
