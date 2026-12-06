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

Offline guard for the shipped app environment and the serving install: the lock, its export, the
image that installs them, and the pairing an operator installs beside the image. No GPU, no LLM
call, no network, no installer - it reads the seven tracked files the build, the serving install
and the job that runs this guard are made of (pyproject.toml, uv.lock, requirements.txt,
Dockerfile, scripts/serve_qwen3_tts.py, README.md, .github/workflows/guards.yml), walks every
other tracked `.py` for the import check, and asserts they still describe
the same environment and the same code.

Run from the repo root:  .venv/bin/python tests/test_app_dependency_lock.py

Why this exists: before 2026-11-24 the app image was built from a hand-maintained
pinned list installed with `--no-deps`, so nothing anywhere checked the transitive
closure (plan WP-C). It did not hold - the first resolution found 19 required
distributions missing from the file and an unsatisfiable pin pair. These are the
checks that keep that from coming back silently.

Regenerate the shipped set after changing dependencies (recorded here because the
README install block is WP-D's to rewrite):
    uv lock --python 3.12
    uv export --frozen --no-dev --no-emit-project --no-hashes -o requirements.txt

Cases:
  1. The lock and the install file agree  - every distribution the linux runtime
     resolution contains is in requirements.txt and at the locked version, and the
     package the dev extra adds on top of that closure (ruff) is not. The types-*
     stubs are in the runtime closure itself - temporalio and cohere require them -
     so they ship, which is why the dev check compares the extra's export with the
     runtime export instead of trusting the manifest's dev section. This is the
     closure check `--no-deps` skipped. The case also censuses the platform marker on
     every pin line against [tool.uv].environments, because the name/version
     comparisons strip markers and a different uv writes the same pins without them.
  2. The serving stack stays out           - no torch, torchvision, torchaudio, vllm or
     vllm-omni in the app environment, named either in the manifest or in the install file,
     which is what keeps the lock portable across GPUs (decision 2).
  3. The image pins what it builds with    - the shipped stage's FROM (the last one, the only
     one whose filesystem becomes the image) carries a full X.Y.Z (a variant or codename
     suffix and an exact `@sha256` digest pin it tighter and are accepted), and the uv layer
     carries a full version at or above MIN_IMAGE_UV_VERSION, so neither the interpreter nor the
     tool that reads the lock moves under the lock - and that tool needs its own floor because
     it verifies TLS against vendored roots, not certifi's - and the image really installs the
     exported file with `--no-deps`.
  4. The overrides go both ways         - the four names [tool.uv].override-dependencies
     declares are exactly the four this file names. The first three let the image install
     newer libraries than textract allows; the fourth is the only way to ship a pdfminer whose
     advisories are closed, and an override named by nothing can be deleted with every case
     still green until the next resolve moves the vulnerable version back. Names are not
     enough, so the case also holds a floor for what the lock resolves: that release is the
     one the image installs, and an older one can arrive with every comparison here satisfied.
  5. The manifest still describes the lock - every pin the manifest declares is the
     version the lock holds, because `uv export --frozen` reads the lock as it is and
     never notices a manifest that drifted from it (measured: declaring click==99.0.0
     over a lock holding 8.4.1 exports 8.4.1 and exits 0). Cases 1-4 check the lock
     against the file built from it; this is the only one that reads the manifest.
  6. The serving pairing has one home   - the vllm / vllm-omni pairing lives in one constant in
     scripts/serve_qwen3_tts.py, which builds its own usage and install text from it, holds no
     other serving version, and is pinned for both names at exact versions; the README install
     block, which is what an operator copies, has to name exactly those pins. This pairing cannot
     go into the lock (case 2), so a copy nothing compares is the only way it can rot - and it
     had: the README and the wrapper's error text both still said 0.28.0 after the profiles moved.
  7. Every repo import resolves           - each name one tracked .py imports from another tracked
     .py is something the target binds at module level. A dead-import deletion is where this bites:
     a module that only passes a name through is unused IN ITS OWN FILE, so a formatter removes it
     and every reader of the pass-through breaks - and if that reader imports inside a function
     body, nothing at import time, `import app` or byte-compile notices (measured 2026-11-27: the
     lint sweep did exactly that to `AUDIO_QUALITY_MAX_RETRIES` and both Qwen3-TTS render paths
     raised the first time audio was asked for). A name with no dots is resolved in the importing
     file's own directory before the repo root, in `sys.path` order, because the files that make
     bare imports are run as scripts and the `scripts/qa` harnesses insert their own directory
     ahead of the root. What the case still does not follow: `import a.b` read as `a.b.NAME`, a
     provider module deleted outright (its consumers then read as third-party), and a bare sibling
     name in a module that is only ever imported - nothing under `utils/` puts itself on
     `sys.path`, so a bare `from llm_settings import X` written there could never resolve.
  8. The job that runs the guards checks    - the workflow that builds the environment from the
     committed lock has to assert that lock still answers the manifest (`--locked` on its
     `uv sync` step, or a `uv lock --check` step), because `--frozen` installs whatever the lock
     says without asking: measured 2026-11-27 on a HEAD checkout with the image's pinned uv
     (0.13.4), a manifest `version` bump with `uv.lock` untouched passes `uv sync --frozen
     --extra dev` at exit 0 and fails `--locked` at exit 1. Case 5 catches drift in the pins the
     manifest DECLARES; the freshness assertion is what covers the rest of the graph (markers,
     `environments`, whatever the resolver adds). The job also installs uv itself, exactly once, in
     a step this case can read, and the same advisory floor that holds the image's uv (case 3) is
     applied to that step here by the same reader: uv is what fetches the locked set and validates
     the TLS of every wheel it downloads, and the step is not a Dockerfile `RUN`, so the image check
     never saw it and the two copies of the pin could move apart with every case green. The step has
     to be *present* as well as pinned (measured 2026-11-27 on the pre-fix case: replacing it with
     `uses: astral-sh/setup-uv@v6`, and deleting it outright, both passed 8/8 - the job then resolves
     and TLS-validates the whole locked set with a uv no case has ever read, which is the exact
     situation the image's pin exists to escape, reported green). The reader sees `pip install` /
     `python -m pip install` spellings with an `==` pin (see `_uv_install_of`); a uv install written
     any other way is invisible to it, so the count below is what keeps "invisible" from being
     silently re-read as "absent". The job also has to name every tracked guard
     under `tests/` - a tracked `.py` there whose top-level statements hold a
     `__name__ == "__main__"` comparison: a module-level `if` (its `else:` arm too - `elif` and
     `else` both live in `orelse`), an `elif` arm of one, or such an
     `if` inside a module-level `try:` body, one of its `except` handlers, or a `try` nested in one
     of those. The walk stops there (measured 2026-11-27 against a copy of
     `_driver_candidate_statements`): a driver wrapped in an `if` body, an `elif` body, a `with`, a
     `for` or `match` body, or in a `try:`'s `else:` or `finally:` arm, classifies as a helper
     module and demands no step, so those placements are the
     fail-open edge of this case, not covered ones — and since 2026-11-28 each of those seven shapes is
     written out as a file in case 8's shape fixture, which holds that the walk declines a driver the
     file really does hold: a walk over every statement outside a function or class body
     (`_module_level_nodes`), which asks which drivers the module could run rather than which
     placements the walk opens, finds each one, while the walk sees none of them — and since
     2026-11-30 the same fixture writes a marker inside a `def` and inside a `class` and demands that
     outside-the-body walk decline both, which is what makes deleting the exclusion redden the case
     (before that fixture existed, returning the whole `ast.walk` left the file at 8/8). What the
     miss costs is stated from the demand side
     beside it (the same one-step job reports a seen driver unrun and demands nothing for the missed
     one; its `demanded` clause re-runs a call the first half already made and can add no failure of
     its own, while its seen-driver clause is the only place a `_unwired_guards` that stopped
     reporting guards would show up once the commented-step control is removed — measured
     2026-11-28, with that control deleted and the helper made to return `[]`, the pair is the sole
     failure). Widening the walk is a contract decision, and that fixture is where it reddens first.
     That driver is what makes the file runnable
     and is the only thing a workflow step could point at, while a
     shared helper module runs no cases of its own (the discriminator, not the extension) and so
     is not demanded as a step. These are standalone scripts, a bare `pytest` collects zero cases
     from them, and nothing else invokes them, so a guard added without a step is verification
     nobody runs (`docs/decisions.md`, decision 7). Nothing keeps pytest out of the locked set on
     purpose, and no case asserts its absence: pytest is in neither the lock, the exported install
     file nor the venv (measured 2026-11-27; the tree's `.pytest_cache` holds `nodeids: []` from the
     ephemeral install that measured the zero-collection figure), and this file asserts what the job
     names, so whether a pytest happens to be installed changes no assertion here. Pinning its
     absence would guard a comment, not the shipped system.
  9. The environment handed to `uv export`  - the parent's, minus the whole `UV_*` namespace, plus
     this run's cache dir. `utils.llm_settings` runs `load_dotenv()` at import and uv reads its
     configuration out of that namespace, so a name in a developer's untracked `.env` decides what
     this file compares: measured 2026-12-01 at the PATH's uv 0.8.11, `UV_PROJECT` pointing
     elsewhere makes `uv export --frozen` fail with "Unable to find lockfile", and the same
     environment passes once the namespace is denied. The case pins the subtraction against a
     fixture parent; it does not pin the call site that performs it — restoring an inline
     `{**os.environ, ...}` at the call leaves 9/9 green — which is booked with its cost on the
     status board rather than papered over here.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import sys
import tempfile
import subprocess
import tomllib
from packaging.version import InvalidVersion, Version
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
# Run as a script, this file's own directory is what `sys.path` gets, not the repo root, so the root
# is inserted before the settings import rather than left to the interpreter.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
# The settings import below is where this guard stops being hermetic, stated here because nothing else
# in the file shows it: `utils/llm_settings.py` runs `load_dotenv()` at import, so the developer's
# untracked `.env` can name things before this file reads anything, and dotenv's default
# `override=False` means a name the shell already exported wins over the file's line either way — so
# what reaches a child process is the union of the two, whichever side put it there. `_uv_export` used
# to hand that union straight to uv, and one ambient name in it is enough to move the comparison this
# file exists to make: measured 2026-12-01 with `uv export --frozen`, `UV_PROJECT` in the parent
# environment sends uv to another directory's lock and changes or aborts the run, while
# `UV_INDEX_URL`, `UV_EXCLUDE_NEWER`, `UV_HTTP_TIMEOUT`, `UV_CONFIG_FILE` and `UV_NO_CONFIG` each left
# the exported set byte-identical (925 lines, same digest) — the measurement is of the PATH's uv,
# 0.8.11, and `.github/workflows/guards.yml` installs 0.13.4 in a job that has never run, so the CI
# arm is unmeasured. That is why `_uv_child_env` denies the whole `UV_*` namespace rather than keeping
# a list of names shown to be safe: the list would have to track uv's own `--help`, and `--frozen`
# needs nothing from it. Two inputs the close does not reach, both stated rather than measured: a
# `$HOME/.config/uv/uv.toml` is read through `HOME`, which stays, and the real `.env` was never opened
# here at all — in this sandbox the path resolves to a character device, which python-dotenv's
# `_is_file_or_fifo` declines — so nothing in this file claims to know what that file holds.
from utils.llm_settings import GUARD_SUBPROCESS_TIMEOUT  # noqa: E402


def _subprocess_run(args: list[str], note: str, **kwargs):
    """Every subprocess this guard runs, bounded by one knob.

    Two of the three calls carried their own literals (`timeout=300` and `timeout=120`) and the third
    carried nothing at all, so a wedged `git ls-files` hung the guard, its per-case report and the
    workflow step that runs it — the same silence the runbook guard measured on 2026-12-01 with a
    looping `sed`. One bound from the central settings module replaces all three spellings; the
    120 s it loosens only ever decided when a hang surfaced, never what a run answered.
    """
    try:
        return subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True,
                              timeout=GUARD_SUBPROCESS_TIMEOUT, **kwargs)
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(
            f"{note} ran past GUARD_SUBPROCESS_TIMEOUT={GUARD_SUBPROCESS_TIMEOUT}s (`{' '.join(args)}`"
            f"), so either that program is wedged or GUARD_SUBPROCESS_TIMEOUT sits below what this call "
            "needs: a bound is what keeps this run able to name the call that never returned instead of "
            "printing nothing") from exc
PYPROJECT = REPO_ROOT / "pyproject.toml"
LOCK = REPO_ROOT / "uv.lock"
REQUIREMENTS = REPO_ROOT / "requirements.txt"
DOCKERFILE = REPO_ROOT / "Dockerfile"
SERVE_WRAPPER = REPO_ROOT / "scripts" / "serve_qwen3_tts.py"
README = REPO_ROOT / "README.md"
# The job that runs the six guards. It is checked here because the guards are the repo's only
# verification and a `pytest` run collects zero cases from them, so a step nobody wired, or an
# install step that trusts a lock nobody asserted on, is invisible until a render breaks.
GUARDS_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "guards.yml"

DEV_EXTRA = "dev"
SERVING_STACK = ("torch", "torchvision", "torchaudio", "vllm", "vllm-omni")
# The four names `[tool.uv] override-dependencies` declares, and this list has to hold all of
# them in both directions (see `case_textract_overrides_are_still_declared`). The first three
# record the pair the shipped image has installed against textract's narrower caps since
# 0b0b558 (2025-11-15) - reality, nothing else. The fourth, `pdfminer-six`, is a different kind
# of override and the reason this list is now checked symmetrically: textract demands
# `pdfminer.six==20191110` outright, so the only way to ship a pdfminer with its advisories
# closed is to override that demand, and an override that no case names can be deleted without
# anything reddening until the next resolve puts the vulnerable version back.
TEXTRACT_OVERRIDES = ("six", "argcomplete", "docx2txt", "pdfminer-six")
# A floor for the uv the image installs, and the reason is an advisory, not a preference: uv
# verifies TLS against its own vendored webpki-root-certs bundle instead of certifi, and every
# release before 0.13.4 trusts the emSign ECC Root CA - G3 whose intermediate CA keys were
# compromised (GHSA-hq85-5cpj-mr62, CRITICAL; PYSEC-2026-4321). uv is what downloads and
# unpacks every wheel this image runs, so the certifi bump inside the locked set does not cover
# that trust path. Two weaker advisories sit under the same floor: arbitrary file write through
# entry-point names (GHSA-4gg8-gxpx-9rph, fixed 0.11.15) and RECORD path traversal
# (GHSA-pjjw-68hj-v9mw, fixed 0.11.6). The Windows-only wheel-extraction traversal
# (GHSA-2cv4-cqwr-gwf7) is cleared by the same floor and cannot run on this linux image.
MIN_IMAGE_UV_VERSION = (0, 13, 4)
# The same floor as a PEP 440 version, because the comparison has to be the installer's: a
# prerelease sorts BEFORE the release it precedes, so `uv==0.13.4rc1` predates the patch this
# floor names even though its digits are the floor's, while `uv==0.14.0rc1` clears it. packaging
# is a declared runtime dependency (pyproject), so the guard reads versions the way uv does.
MIN_IMAGE_UV_PEP440 = Version(".".join(map(str, MIN_IMAGE_UV_VERSION)))
# A floor for the pdfminer the lock resolves and the image installs, and the reason is an
# advisory, not a preference: its CMap loader (`pdfminer/cmapdb.py`, `_load_data`) handed a name
# taken from the PDF's own `/CIDSystemInfo` to `pickle.loads`. GHSA-wf5f-4jwr-ppcp
# (CVE-2025-64512) is fenced at 20251107 by an `os.path.realpath` containment check, and
# GHSA-f83h-ghpp-7wcc (CVE-2025-70559) reports that the fence does not stop the deserialization
# and holds 20251107 affected until 20251230 - the first release whose loader reads `*.json.gz`
# through `json.load` and imports no pickle at all (read in the 20251230 wheel: `pickle` appears
# zero times in `cmapdb.py`, and the fence survives). OSV lists nothing open for this package at
# or above the floor (queried 2026-11-27); `20260107` is a later clean release nobody measured.
MIN_PDFMINER_PEP440 = Version("20251230")
# The two ways the uv layer can fail, named once so the controls below can assert on them
# without retyping them - the guard and its control carried copies and had already drifted.
NO_UV_INSTALL_PROBLEM = "no RUN line installs uv, so the pinned lock is installed by nothing"
UV_UNPINNED_PROBLEM = ("`pip install uv` is unpinned: the image's uv moves whenever the base "
                       "layer is rebuilt, and uv is what reads the lock and wrote requirements.txt")


def _normalized(name: str) -> str:
    """A distribution name in PEP 503's canonical form: lower case, and every run of `-`, `_` or
    `.` collapsed to a single `-`. That is the spelling pip, the resolver and uv's own output all
    treat as one package, so it has to be the spelling this file compares in: a manifest or an
    override list written by hand can say `pdfminer.six` where the lock says `pdfminer-six`, and a
    comparison that leaves dots alone calls the same distribution two names, or neither."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _pin_lines(text: str) -> list[tuple[str, str, str]]:
    """Every `name==version[ ; marker]` pin in `text`, as (canonical name, version, marker text).

    One reader for the format, because three readings of it is how they drift: the install file,
    uv's own export and the marker census each parsed it their own way, and only two of them were
    ever compared to each other. Marker text is returned rather than discarded so the census does
    not have to re-parse the line to count markers.
    """
    pins: list[tuple[str, str, str]] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if "==" not in line:
            continue
        name, _, rest = line.partition("==")
        version, _, marker = rest.partition(";")
        pins.append((_normalized(name.strip()), version.strip(), marker.strip()))
    return pins


def _pin_map(text: str) -> dict[str, str]:
    """Canonical name -> version for a requirements-format file.

    A file that pins one distribution twice at two **different** versions fails here. The marker is
    dropped on the way into the dict (the third slot of `_pin_lines` is bound and unused), so a
    resolver that writes one line per platform for the same package at the same version collapses
    quietly to one entry - and that collapse is caught one level up, not here:
    `case_lock_and_install_file_agree` compares this reader's entry count against
    `_requirements_marker_census`'s line count for the same file, so any repeated name, hand-edited
    or emitted per-edge, reddens there whatever its version. The checks in between compare one name
    to one version and would otherwise pass on whichever line happened to come last.
    """
    pins: dict[str, str] = {}
    for name, version, _marker in _pin_lines(text):
        if name in pins and pins[name] != version:
            raise AssertionError(
                f"a requirements-format file pins {name} twice, at {pins[name]} and {version}: the "
                f"guard compares one name to one version, so the winner would be decided by line "
                f"order alone. Two lines for one name are also what a resolver writes when it scopes "
                f"the package per platform by its marker, so read the two lines' markers before "
                f"touching the order: if the platforms differ, the two versions still have to match, "
                f"and the fix is to re-resolve the file rather than sort it. A pin chosen by ordering "
                f"is a pin nobody chose")
        pins[name] = version
    return pins


# The spaces around a marker's comparison operators, compiled once for the fold below. PEP 508 puts
# no requirement on them, so `sys_platform=="linux"` and `sys_platform == "linux"` are one marker, and
# a fold that normalizes one spelling and not the other reads the tight one as unmarked. The word
# operators (`in`, `not in`) are deliberately left alone: uv's export writes none of them, and both
# sides of every comparison go through this same fold, so leaving them spaced on both sides still
# compares. Longest alternatives first, or `<` would eat `<=`.
_MARKER_OPERATOR_SPACING_RE = re.compile(r"\s*(<=|>=|==|!=|~=|<|>)\s*")


def _marker_text(marker: str) -> str:
    """A marker expression in the form it is compared in: single quotes folded to double, runs of
    whitespace collapsed, and the spaces around comparison operators removed. A manifest may declare
    `sys_platform == "linux"` while uv's export writes `sys_platform == 'linux'`, and a raw substring
    test cannot see that they name the same platform - it reads every pin line as unmarked and
    reddens the file at once. PEP 508 also puts no requirement on the spaces around the operator, so
    `sys_platform=="linux"` is the same marker again; folding quotes but leaving operator spacing
    alone would redden that one for the same reason, and the file it reddens is correct."""
    return _MARKER_OPERATOR_SPACING_RE.sub(
        r"\1", " ".join(marker.replace("'", '"').split()))


def _requirements_entries() -> dict[str, str]:
    """Pinned name -> version from the file the image installs from."""
    return _pin_map(REQUIREMENTS.read_text(encoding="utf-8"))


def _requirements_marker_census(text: str, declared: list[str],
                                ) -> tuple[int, list[str], list[str]]:
    """(pinned lines, pinned lines whose marker names none of `declared`, declared platforms that no
    pin line mentions).

    A pin line with no platform marker, or one scoped to a platform the manifest never declared, is
    the failure this counts. uv writes one marker per line from the lock's `resolution-markers`
    header, and a resolver that reads that header differently writes the same pins at the same
    versions with no markers at all - a difference no name/version comparison can see, and one
    `--no-deps` in the image would hide completely.

    The rule is each line against the declared **set**, not each line against each declared platform
    in turn. A lock resolved for two platforms legitimately writes a line scoped to only one of
    them; demanding that every line carry every platform reddens the whole file the day someone adds
    the second environment, on an export that is correct. Quote spellings are folded, and a declared
    platform that appears on no line at all is reported separately - that is the export having
    dropped the platform's pins, which is a different failure and wants a different sentence. The rule
    is about *naming* on purpose: a line scoped narrower than declared (`... and os_name == "posix"`)
    and one widened by an `or` to a platform nobody declared both count as scoped, because the failure
    being counted is an export that stopped writing platform markers at all, not a resolver that
    scoped one line differently. `control_scope` below pins that boundary so moving it takes a
    decision. A parsed comparison was weighed against this fold and rejected: `packaging.markers`
    needs an environment to evaluate in (which for this job means the runner's floating interpreter,
    or a hardcoded one nothing observes), and "the marker evaluates true" would newly accept a line
    scoped to no platform at all - `python_version >= "3.10"` - which is the very failure being
    counted here.
    """
    wanted = [(str(marker), _marker_text(marker)) for marker in declared]
    pins = 0
    off_platform: list[str] = []
    mentioned: set[str] = set()
    for name, _version, marker in _pin_lines(text):
        pins += 1
        line_marker = _marker_text(marker)
        matched = [canon for _raw, canon in wanted if canon and canon in line_marker]
        if not matched:
            off_platform.append(name)
        mentioned.update(matched)
    # The third element reports each platform in the spelling the manifest declared it in, because
    # that is the line the reader has to go compare.
    return pins, off_platform, [raw for raw, canon in wanted if canon not in mentioned]


def _uv_child_env(cache_dir: str, parent: dict[str, str] | None = None) -> dict[str, str]:
    """The environment the `uv export` child runs with: the parent's environment minus every
    `UV_*` name, plus the cache directory uv insists on touching.

    This file's whole job is the pinned environment, and the parent's `UV_*` names are an input to it
    from outside the repo: `utils.llm_settings` runs `load_dotenv()` at import, so an untracked `.env`
    or the shell that started the guard can set one. Measured 2026-12-01 at uv 0.8.11,
    `UV_PROJECT=another-project uv export --frozen` fails with "Unable to find lockfile", so the guard
    would report a resolution problem in this repo rather than the ambient name — and a name that
    happens to resolve would compare another project's closure against `requirements.txt`. Dropping the
    namespace is the general form; naming the inert ones instead would mean re-deriving uv's env
    surface on every version bump, and would still leave one unmeasured name to decide the question.
    Nothing under `--frozen` needs a `UV_*` name: the export re-reads the committed lock with no
    network and no install, and the cache directory is written here after the filter.

    `parent` exists so the case that pins this rule can hand it a fixture environment carrying the
    names the filter is for; the shipped call passes nothing and reads `os.environ`."""
    source = os.environ if parent is None else parent
    child = {k: v for k, v in source.items() if not k.startswith("UV_")}
    child["UV_CACHE_DIR"] = cache_dir
    return child


def _uv_export(include_dev: bool) -> dict[str, str]:
    """Ask uv itself for the locked closure (name -> version) for the environment the
    image installs. `--frozen` reads the committed lock: no network, no install, and no
    second resolver implementation in this file to drift out of step with uv's own."""
    uv = shutil.which("uv")
    if uv is None:
        raise AssertionError(
            "uv is not on PATH, so the locked closure cannot be recomputed here - the lock "
            "and the install file are exactly the pair that drifted once, so this guard may "
            "not quietly pass without uv"
        )
    args = [uv, "export", "--frozen", "--no-emit-project", "--no-hashes"]
    # `--extra`, not `--dev`: uv's `--dev` selects a [dependency-groups] group, and this
    # project declares its dev tools as a [project.optional-dependencies] extra, so
    # `--dev` exports exactly the runtime set and the dev comparison below compares
    # nothing. The control in case 1 fails if the flag is ever changed back.
    args += ["--extra", DEV_EXTRA] if include_dev else ["--no-dev"]
    # uv insists on touching its cache dir even for a --frozen read of the lock, and a
    # read-only or shared cache (a sandbox, CI with a mounted cache) must not decide
    # whether the closure can be checked. The directory goes away with the export: `mkdtemp`
    # left one behind per call, so every run of this guard piled two more into the temp dir and
    # a CI loop filled it up a session at a time.
    with tempfile.TemporaryDirectory(prefix="audiobook-uv-cache-") as cache_dir:
        env = _uv_child_env(cache_dir)
        proc = _subprocess_run(args, "the uv export of the locked set", env=env)
    if proc.returncode != 0:
        raise AssertionError(
            f"`{' '.join(args)}` failed ({proc.returncode}): {proc.stderr.strip()[:400] or 'no stderr'}"
        )
    return _pin_map(proc.stdout)


def case_lock_and_install_file_agree() -> None:
    for path in (PYPROJECT, LOCK, REQUIREMENTS, DOCKERFILE):
        if not path.exists():
            raise AssertionError(f"{path.relative_to(REPO_ROOT)} is missing")
    entries = _requirements_entries()
    runtime = _uv_export(include_dev=False)
    with_dev = _uv_export(include_dev=True)
    if not runtime:
        raise AssertionError("uv's runtime export is empty - is uv.lock stale or empty?")

    missing = sorted(n for n in runtime if n not in entries)
    if missing:
        raise AssertionError(
            f"{len(missing)} distribution(s) the locked runtime closure requires are absent "
            f"from {REQUIREMENTS.name}, and the image installs with --no-deps, so they "
            f"simply never get installed: {missing}"
        )

    dev_only = sorted(set(with_dev) - set(runtime))
    if not dev_only:
        raise AssertionError(
            f"the [{DEV_EXTRA}] extra's export is byte-for-byte the runtime set, so this "
            f"case compared two identical files and could not fail: uv's `--dev` reads a "
            f"[dependency-groups] group and this manifest declares an optional-dependencies "
            f"extra, so the extra has to be asked for by name (`--extra {DEV_EXTRA}`)"
        )
    shipped_dev = sorted(n for n in dev_only if n in entries)
    if shipped_dev:
        raise AssertionError(
            f"{REQUIREMENTS.name} ships {shipped_dev}, which the [{DEV_EXTRA}] extra alone "
            f"asks for: the runtime image carries a linter or stub packages nothing at "
            f"runtime imports. A dev-extra name a runtime package also requires - "
            f"types-protobuf, required by temporalio - is not in this list and is fine."
        )

    extra = sorted(n for n in entries if n not in runtime)
    if extra:
        raise AssertionError(
            f"{REQUIREMENTS.name} pins {extra}, which the locked runtime closure does not "
            f"contain: the install file and the lock have drifted apart"
        )

    version_mismatch = sorted(
        (n, entries[n], runtime[n]) for n in runtime if n in entries and entries[n] != runtime[n]
    )
    if version_mismatch:
        raise AssertionError(
            f"{REQUIREMENTS.name} pins a version the lock does not: {version_mismatch}. "
            f"Regenerate with the command in this file's docstring instead of editing pins"
        )

    if not REQUIREMENTS.read_text(encoding="utf-8").startswith("# This file was autogenerated by uv"):
        raise AssertionError(
            f"{REQUIREMENTS.name} lost the uv export banner: the file is being hand-edited "
            f"again, which is how the closure stopped matching the lock in the first place"
        )

    # The platform markers, derived from the manifest rather than hardcoded: uv writes one per
    # pin line from the lock's `resolution-markers` header, and which uv writes the file decides
    # whether they appear. Measured 2026-11-27 against the committed lock: `uv 0.13.4` (the
    # version the image pins) reproduces this `requirements.txt` byte-for-byte, while `uv 0.8.11`
    # - the version on this box's PATH, and the one `_uv_export` above shells out to - emits the
    # same 197 names at the same 197 versions with ZERO platform markers. Every comparison above
    # strips everything after `;`, so all of them pass either way; this census is what pins the
    # difference down.
    environments = tomllib.loads(PYPROJECT.read_text(encoding="utf-8")).get(
        "tool", {}).get("uv", {}).get("environments", [])
    if not environments:
        raise AssertionError(
            "[tool.uv].environments is gone or empty, so nothing scopes the lock to the image's "
            "platform and this census has nothing to check the install file against - the "
            "markers on each pin line are all that stops a non-linux `pip install -r` from being "
            "handed linux-only wheels")
    control = _requirements_marker_census(
        "a-pkg==1.0 ; sys_platform == 'linux'\n"
        "b-pkg==2.0\n"
        "c-pkg==3.0 ; sys_platform == 'win32'\n"
        "    # via a-pkg\n",
        ["sys_platform == 'linux'"])
    if control != (3, ["b-pkg", "c-pkg"], []):
        raise AssertionError(
            f"the marker census miscounted its own control: {control}, expected "
            f"(3, ['b-pkg', 'c-pkg'], []). A marked pin must count as marked, a pin with no marker "
            f"and a pin scoped to an undeclared platform must both be reported, an indented `# via` "
            f"comment must not count as a pin, and with one declared platform nothing may be "
            f"reported as absent - otherwise the live check below reports a clean install file "
            f"whatever it does")
    # Two declared platforms: a line scoped to one of them is correct, not a failure. The census
    # used to demand that every line carry every declared platform, which reddens all 197 lines at
    # once the day someone adds a second environment - on an export that is entirely right.
    control_two = _requirements_marker_census(
        "a-pkg==1.0 ; sys_platform == 'linux'\n"
        "d-pkg==4.0 ; sys_platform == 'darwin'\n",
        ["sys_platform == 'linux'", "sys_platform == 'darwin'"])
    if control_two != (2, [], []):
        raise AssertionError(
            f"the marker census fails closed on a lock resolved for two platforms: {control_two}, "
            f"expected (2, [], []). Each pin line has to be checked against the declared set, not "
            f"against every platform in turn, or widening [tool.uv].environments reads as a broken "
            f"install file and the cost of that red is someone re-resolving a correct one")
    # The same platform spelled two ways: a manifest declaring double quotes, uv's export writing
    # single. A raw substring test reads that as no marker anywhere.
    control_quotes = _requirements_marker_census(
        "a-pkg==1.0 ; sys_platform == 'linux'\n", ['sys_platform == "linux"'])
    if control_quotes != (1, [], []):
        raise AssertionError(
            f"the marker census cannot see a platform declared with double quotes: {control_quotes}, "
            f"expected (1, [], []). uv writes `sys_platform == 'linux'`; a manifest is free to write "
            f"`sys_platform == \"linux\"`, and if the two do not compare, every pin line reads as "
            f"unmarked purely because of a quote character")
    # The same platform with the operators written tight, which PEP 508 allows and the manifest is
    # free to prefer: without the operator-spacing half of the fold this reads as one platform named
    # by nobody, and the live check below reddens 197 correct lines over a formatting choice.
    control_spacing = _requirements_marker_census(
        'a-pkg==1.0 ; sys_platform == "linux"\n', ['sys_platform=="linux"'])
    if control_spacing != (1, [], []):
        raise AssertionError(
            f"the marker census cannot see a platform declared with tight operators: "
            f"{control_spacing}, expected (1, [], []). `sys_platform==\"linux\"` is the same marker "
            f"as `sys_platform == \"linux\"`; if the fold leaves operator spacing alone, the file it "
            f"reddens is a correct one and the red lands on whoever regenerated the export")
    # The boundary the census does not police, pinned so that changing it is a decision: a line
    # scoped narrower than declared, and one widened by an `or` to a platform nobody declared, both
    # name a declared platform and both pass. The second line writes its operators tight as well, so
    # it pins the fold too - the old fold reported that exact line as unscoped, which is the one
    # direction in which this change widens what the census accepts. Tightening the comparison to
    # whole-marker equality - the obvious-looking fix, and the one that would police scope - reddens
    # this control rather than passing unnoticed, because neither line's marker equals the declared
    # one.
    control_scope = _requirements_marker_census(
        'a-pkg==1.0 ; sys_platform == "linux" and os_name == "posix"\n'
        'b-pkg==2.0 ; os_name == "plan9" or sys_platform=="linux"\n',
        ["sys_platform == 'linux'"])
    if control_scope != (2, [], []):
        raise AssertionError(
            f"the marker census stopped accepting a line that names a declared platform without "
            f"scoping to it exactly: {control_scope}, expected (2, [], []). It certifies that the "
            f"export still *names* the platforms [tool.uv].environments declares, not that every "
            f"line is scoped to one of them and only one; scope equivalence was never the check, and "
            f"if it becomes one, say what a narrower `and` and a widened `or` should each do")
    # A declared platform that no line mentions is the export having dropped that platform's pins -
    # a different failure from a line losing its marker, and it has to be named separately.
    control_absent = _requirements_marker_census(
        "a-pkg==1.0 ; sys_platform == 'linux'\n",
        ["sys_platform == 'linux'", "sys_platform == 'darwin'"])
    if control_absent != (1, [], ["sys_platform == 'darwin'"]):
        raise AssertionError(
            f"the census did not report a declared platform that no pin line mentions: "
            f"{control_absent}, expected (1, [], [\"sys_platform == 'darwin'\"]). If it stays quiet "
            f"here, an export that dropped a whole platform's lines passes while the install file "
            f"installs less than the lock resolved")
    pins, off_platform, absent_platforms = _requirements_marker_census(
        REQUIREMENTS.read_text(encoding="utf-8"), [str(marker) for marker in environments])
    if pins != len(entries):
        # One parser now counts both, so a disagreement here means the file pins one distribution
        # more than once: the dict reader collapses the repeats and the census counts the lines,
        # and the checks above would each pass on whichever line happened to come last.
        raise AssertionError(
            f"the marker census counts {pins} pinned lines while the lock comparison counted "
            f"{len(entries)}: the file repeats a distribution name, so one reader collapses the "
            f"repeats and the other does not, and the comparison above is checking part of the file")
    if off_platform:
        raise AssertionError(
            f"{len(off_platform)} of {pins} pinned lines in {REQUIREMENTS.name} carry no marker "
            f"naming a platform [tool.uv].environments declares ({[str(m) for m in environments]}), "
            f"so they are unscoped or scoped elsewhere: {off_platform[:12]}. The image installs from "
            f"this file with `--no-deps` and would not notice, but the markers are what stop any "
            f"other `pip install -r` from being handed linux-only wheels, and a resolver that reads "
            f"the lock's `resolution-markers` header differently writes these same pins without them "
            f"- which every name/version check above passes. Regenerate with the uv the image pins, "
            f"not the one on PATH")
    if absent_platforms:
        raise AssertionError(
            f"[tool.uv].environments declares {absent_platforms}, which no pinned line in "
            f"{REQUIREMENTS.name} mentions: the export carries no pins for a platform the manifest "
            f"resolves for, so the install file is a subset of the lock and every comparison that "
            f"walks the lock's own package list would still pass")

    # The pin reader's refusal of a name pinned at two different versions decides whether every
    # comparison in this case holds one version per distribution or whichever line came last - and
    # it had no fixture at all, so deleting the raise left the file at 8/8 (measured 2026-11-28).
    # Both shapes a real file can carry are driven here: two versions for one name, which is either a
    # hand-edited duplicate or a resolver that scoped the package per platform and resolved it
    # differently per platform; and the same version twice under two markers, which is the ordinary
    # per-platform output and collapses here, to be caught one level up by the census count above.
    duplicate_report = ""
    try:
        _pin_map("a-pkg==1.0 ; sys_platform == 'linux'\n"
                 "a-pkg==2.0 ; sys_platform == 'darwin'\n")
        duplicate_report = "it returned without raising"
    except AssertionError as exc:
        duplicate_report = str(exc)
    if ("a-pkg" not in duplicate_report or "1.0" not in duplicate_report
            or "2.0" not in duplicate_report):
        raise AssertionError(
            f"a file that pins a-pkg at two versions answered {duplicate_report!r}: the refusal has "
            "to name the distribution and both versions, because the reader that hits it is reading "
            "a generated file and has to be able to find the two lines")
    # Nothing else about the refusal's wording is pinned, and that is a decision with a precedent.
    # The message also advises reading the two lines' markers before touching the order - a repeat at
    # two versions is just as often the per-platform marker shape a resolver legitimately writes as a
    # hand edit, so a message blaming line ordering alone sends a reader whose file is
    # correct-but-scoped to the wrong cause - and that advice stays unpinned. This file's sibling
    # guard retired two sentence needles on 2026-11-27 because a needle turns every truthful edit of
    # the sentence into a red run nobody broke, and the version of this case that asserted the single
    # word "marker" was measured doing exactly that on 2026-11-28: rewording the advice to
    # "environment tag" reddened the dependency guard while the refusal itself was unchanged. What the
    # case holds is the refusal and the three identifiers a person needs in order to act on it.
    collapsed = _pin_map("a-pkg==1.0 ; sys_platform == 'linux'\n"
                         "a-pkg==1.0 ; sys_platform == 'darwin'\n")
    if collapsed != {"a-pkg": "1.0"}:
        raise AssertionError(
            f"the pin reader answered {collapsed} for one name pinned at one version under two "
            "platform markers; it has to collapse to the single entry the comparisons expect, "
            "because the per-platform repeat is uv's normal output and reddening it here would redden "
            "every correct export - the census count above is what catches the repeat instead")

    # Counted around a fresh export rather than over the temp dir as found, so a directory left
    # by another process's run cannot redden this case.
    temp_root = Path(tempfile.gettempdir())

    def cache_dirs() -> int:
        return sum(1 for _ in temp_root.glob("audiobook-uv-cache-*"))

    before = cache_dirs()
    _uv_export(include_dev=False)
    grown = cache_dirs() - before
    if grown > 0:
        raise AssertionError(
            f"one export left {grown} uv cache director{'y' if grown == 1 else 'ies'} under "
            f"{temp_root}: uv needs a writable cache dir even for a `--frozen` read, so the "
            f"guard creates one per export and must remove it again"
        )


def _bare_name(requirement: str) -> str:
    """Project name of a PEP 508 requirement string, as the manifest declares them:
    `torch==2.9.0`, `uvicorn[standard]>=0.30; sys_platform == "linux"` -> `torch`,
    `uvicorn-standard`-free `uvicorn`. Matching a whole requirement string against a
    bare package name never matches, which is what made the manifest half of the
    serving-stack check pass while the manifest named the GPU stack."""
    head = re.split(r"[<>=!~;\[\s]", requirement.strip(), 1)[0]
    return _normalized(head)


def _declared_pin(requirement: str) -> str:
    """The exact version a requirement declares, or "" when it declares none. The environment
    marker is dropped first (its `sys_platform == "linux"` is not a version) and so is the
    extras bracket, then the specifier section is read for `==`: `six<2` and
    `argcomplete>=3.5,<4` pin nothing and must read as nothing, or case 5 reports them as a
    version uv.lock is missing rather than as unpinned."""
    spec = re.split(r";", str(requirement).strip(), 1)[0]
    spec = re.sub(r"\[[^\]]*\]", "", spec, count=1)
    match = re.search(r"==\s*([A-Za-z0-9][A-Za-z0-9.!+_*-]*)", spec)
    return match.group(1) if match else ""


def _declared_requirements(manifest: dict) -> dict[str, str]:
    """Every requirement the manifest declares, in every section that ships or gets
    installed - the runtime dependencies and every extra - keyed by bare name."""
    project = manifest.get("project", {})
    rows: list[str] = list(project.get("dependencies", []))
    for group in project.get("optional-dependencies", {}).values():
        rows.extend(group)
    out: dict[str, str] = {}
    for row in rows:
        out[_bare_name(str(row))] = _declared_pin(str(row))
    return out


def _serving_stack_problems(entries: dict[str, str], declared: dict[str, str]) -> list[str]:
    """Serving-stack names present in the install file or in the manifest. Both sides are
    compared as bare names so a pinned declaration cannot hide behind its specifier."""
    return [name for name in SERVING_STACK if name in entries or name in declared]


def case_serving_stack_stays_out_of_the_app_env() -> None:
    entries = _requirements_entries()
    declared = _declared_requirements(tomllib.loads(PYPROJECT.read_text(encoding="utf-8")))

    present = _serving_stack_problems(entries, declared)
    # The check is only worth having if a pinned declaration trips it: the manifest
    # declares nothing from the serving stack today, so the real tree cannot show it.
    synthetic = _serving_stack_problems({}, {"torch": "2.9.0", "vllm-omni": "0.34.0"})
    if sorted(synthetic) != ["torch", "vllm-omni"]:
        raise AssertionError(
            f"a pinned serving-stack declaration is not detected: a manifest naming "
            f"torch==2.9.0 and vllm-omni==0.34.0 reported {synthetic}"
        )
    if present:
        raise AssertionError(
            f"the app environment carries serving-stack packages {present}: that is what "
            f"makes this lock non-portable across GPUs (plan 6 decision 2 keeps the TTS "
            f"pair in the README install block instead)"
        )


def _dockerfile_run_bodies(dockerfile: str) -> list[str]:
    """Every RUN instruction as the shell runs it: backslash continuations folded into one
    line, the trailing shell comment dropped, and instruction comments skipped. The toolchain
    check needs all three - uv can be installed on a folded line, and a `# ... uv.lock` tail
    is not an install target."""
    joined: list[str] = []
    pending: list[str] = []
    for raw in dockerfile.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.endswith("\\"):
            pending.append(line[:-1].strip())
            continue
        pending.append(line)
        joined.append(" ".join(pending))
        pending = []
    if pending:
        joined.append(" ".join(pending))
    return [re.sub(r"\s+#.*$", "", line).strip() for line in joined
            if re.match(r"^RUN\b", line)]


# Any pip spelling that runs an install: bare `pip`, `pip3`, or `-m pip` behind a python.
_PIP_INSTALL_RE = re.compile(r"\b(?:pip[0-9.]*|python[0-9.]*\s+-\s?m\s+pip)\s+install\b")
# The `uv` package sitting in a requirement position: opened by whitespace, the start of the
# requirement text, or a shell quote (this repo quotes its requirement specs - see the serve
# wrapper's own install hint), then closed by a specifier or a delimiter. So `uv` and
# `"uv==0.13.4"` count, while `uvicorn`, `uv.lock`, the `x86_64-unknown-linux-gnu` wheel tag and
# a `/uv/` path segment in an index URL do not.
_UV_POSITION = r"""(?:^|(?<=\s)|(?<=["']))uv(?=[\s"'=<>!~;]|$)"""
_UV_TARGET_RE = re.compile(_UV_POSITION)
# `uv==<version>` - the whole version token up to a delimiter, so a prerelease, a post release or
# a two-part pin of a newer release each read as themselves and not as unpinned.
_UV_PIN_RE = re.compile(_UV_POSITION + r"""==\s*(\d[^\s"',;]*)""")


def _uv_pin_state(text: str) -> str:
    """`below`, `ok` or `unreadable` for one pinned uv version against the advisory floor. A pin
    that does not parse as a version cannot be shown to meet the floor, so it is reported rather
    than passed: the failure this case exists for is a below-floor uv sitting in the image."""
    try:
        return "below" if Version(text) < MIN_IMAGE_UV_PEP440 else "ok"
    except InvalidVersion:
        return "unreadable"


def _pdfminer_floor_state(text: str) -> str:
    """`below`, `ok` or `unreadable` for one pdfminer version against its advisory floor. The
    three-shape discipline is `_uv_pin_state`'s, for the same reason in a different scheme:
    pdfminer releases are single-segment dates, so the comparison has to be PEP 440's -
    `20251230rc1` sorts BEFORE the release it precedes and so predates the patch, while a plain
    string comparison reads the same characters as after it. An unparseable version cannot be
    shown to meet the floor, so it is reported rather than passed."""
    try:
        return "below" if Version(text) < MIN_PDFMINER_PEP440 else "ok"
    except InvalidVersion:
        return "unreadable"


def _uv_install_of(run_body: str) -> tuple[bool, list[str]]:
    """Whether this RUN instruction installs the uv package, and every version it pins it to.
    The package is looked for only after an `install` keyword: the live image's
    `RUN uv pip install --system --no-cache-dir --no-deps -r requirements.txt` runs uv as the
    installer and installs something else, so a token search over the whole line reads that
    line as an unpinned uv install."""
    for match in _PIP_INSTALL_RE.finditer(run_body):
        tail = run_body[match.end():]
        if _UV_TARGET_RE.search(tail):
            return True, _UV_PIN_RE.findall(tail)
    return False, []


def _uv_install_state_of_command(command: str) -> str:
    """`not_uv`, `unpinned`, `below`, `unreadable` or `ok` for one shell command that might
    install uv, read by the same reader and the same advisory floor as the image's RUN lines.

    The guard job installs uv itself in a `run:` step before it builds the environment, and that
    step is not a Dockerfile `RUN`, so `_build_toolchain_problems` (which is fed the Dockerfile
    alone, measured 2026-11-27) never saw it: the job could have dropped to the box's 0.8.11 with
    every case here green, while that uv is the tool which fetches and validates every wheel the
    guards then run against."""
    is_uv, pins = _uv_install_of(command)
    if not is_uv:
        return "not_uv"
    if not pins:
        return "unpinned"
    states = {_uv_pin_state(pin) for pin in pins}
    if "below" in states:
        return "below"
    return "unreadable" if "unreadable" in states else "ok"


def _uv_install_steps(commands: list[str]) -> list[str]:
    """The commands that install uv, decided by the same reader the floor uses.

    Split out because the job's uv has to be *counted* as well as floored: a uv install the reader
    does not recognise (`uses: astral-sh/setup-uv@v6`, `pipx install uv`, the `curl | sh` installer)
    classifies as `not_uv`, which on its own reads as "nothing to check" rather than as "the tool is
    somewhere else" (measured 2026-11-27: a workflow whose uv step became a setup action passed the
    case that only floored what it could see)."""
    return [command for command in commands if _uv_install_of(command)[0]]


def _build_toolchain_problems(dockerfile: str) -> list[str]:
    """The image is reproducible only if the tools that build it are pinned too: an unpinned
    `pip install uv` takes whatever is newest the day the image is rebuilt, and uv is the
    package that reads the lock and wrote the export the image installs. The uv layer is
    identified by what it installs - the `uv` package in a requirement position, via any pip
    spelling, on a folded RUN line - never by one spelling of the instruction. Matching the
    literal text `pip install` ahead of a bare `uv` on a single physical line let
    `pip3 install uv==0.8.11`, an option between `install` and the package, and a folded
    continuation each put a below-floor uv in the image with every case here green, while a
    legal pin above the floor (`uv==0.14`, `uv==0.14.0rc1`) was reported as unpinned."""
    installs = [pins for body in _dockerfile_run_bodies(dockerfile)
                for is_uv, pins in [_uv_install_of(body)] if is_uv]
    if not installs:
        return [NO_UV_INSTALL_PROBLEM]
    if any(not pins for pins in installs):
        return [UV_UNPINNED_PROBLEM]
    states = {text: _uv_pin_state(text) for pins in installs for text in pins}
    behind = sorted(text for text, state in states.items() if state == "below")
    unreadable = sorted(text for text, state in states.items() if state == "unreadable")
    if behind or unreadable:
        floor = ".".join(map(str, MIN_IMAGE_UV_VERSION))
        read = f"pins {behind}, below {floor}" if behind else ""
        if unreadable:
            read += (f"; pins {unreadable}, which does not parse as a version so it cannot be "
                     f"shown to meet {floor}").lstrip("; ")
        return [
            f"`pip install uv` {read}: uv checks TLS against its own "
            f"vendored root-certs bundle rather than certifi, so that uv still trusts the "
            f"compromised emSign ECC Root CA - G3 (GHSA-hq85-5cpj-mr62, CRITICAL) while it "
            f"downloads the wheels this image runs on - the certifi bump inside the locked "
            f"set does not reach it - and the same floor clears the entry-point file-write "
            f"(0.11.15) and RECORD-traversal (0.11.6) advisories"]
    return []


def _image_install_problems(dockerfile: str) -> list[str]:
    """Ways the image can stop installing the locked closure while every lock check stays
    green. The closure check in case 1 is load-bearing only because the install runs with
    `--no-deps`: with nothing copying or installing requirements.txt, the lock is
    decorative and the image installs whatever the base layer happens to hold."""
    problems: list[str] = []
    if not re.search(r"(?m)^COPY\s+requirements\.txt(\s|$)", dockerfile):
        problems.append("no `COPY requirements.txt` line: the exported closure never reaches the image")
    installs = [line for line in dockerfile.splitlines()
                if re.match(r"^RUN\b", line) and "requirements.txt" in line]
    if not installs:
        problems.append("no RUN line installs from requirements.txt: the lock decides nothing")
    elif not any("--no-deps" in line for line in installs):
        problems.append("the install lost --no-deps: uv's checker rejects this set (textract's "
                        "caps on six/argcomplete/docx2txt), so the build fails rather than fixed itself")
    return problems


def _base_python_problems(dockerfile: str) -> list[str]:
    """The interpreter pin as a problem list, read from the stage the image SHIPS - the last
    `FROM`, the one whose filesystem is the final image - because a multi-stage build can start
    from anything and still run on a pinned interpreter. What the check exists for is the patch
    number: a floating minor tag (`3.12-slim`) means the interpreter - and with it every CPython
    security fix - changes whenever the base image is rebuilt, so the lock alone stops
    reproducing the build. Anything that pins the patch *tighter* is accepted rather than
    reported, because rejecting it would push the image back towards the floating form: that
    means a `@sha256` digest (the strongest pin available) and a variant or distro-codename
    suffix (`3.12.16-slim-bookworm`), both of which the previous version of this check turned
    away while it still let any `3.12.x` through."""
    bases = re.findall(r"(?m)^FROM\s+([^\s]+)", dockerfile)
    if not bases:
        return ["Dockerfile has no `FROM` line to read a base image from"]
    shipped = bases[-1]
    if not shipped.startswith("python:"):
        return [f"Dockerfile's shipped stage is `FROM {shipped}`: no `python:` base there to read "
                f"an interpreter pin from, so the runbook's pinned-Python claim has no source"]
    base = re.match(r"python:([^\s]+)", shipped)
    assert base is not None
    tag, sep, digest = base.group(1).partition("@")
    problems: list[str] = []
    if not re.fullmatch(r"3\.12\.\d+(?:[-._][A-Za-z0-9._-]+)*", tag):
        problems.append(
            f"Dockerfile base is `python:{base.group(1)}`: a moving minor tag (`3.12-slim`) means "
            f"the interpreter - and with it every CPython security fix - changes whenever the "
            f"base image is rebuilt, so the lock alone does not reproduce the build")
    elif sep and not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        problems.append(
            f"Dockerfile base pins `{sep}{digest}`: a digest is the strongest pin available, but "
            f"a truncated or non-hex digest is not what a registry resolves")
    return problems


def case_image_pins_its_python_patch() -> None:
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    digest = "sha256:" + "ab12" * 16
    for text, must_report in (
        ("FROM python:3.12-slim\n", True),
        (f"FROM python:3.12-slim@{digest}\n", True),
        (f"FROM python:3.12.16-slim@{digest}\n", False),
        (f"FROM python:3.12.16-slim@{digest[:20]}\n", True),
        # The rule is the patch number, not the string `-slim`: a distro-codename or variant
        # suffix pins the base tighter than a bare `-slim` does, exactly like the digest the
        # case already accepts, so rejecting it pushes the image back towards the floating form.
        ("FROM python:3.12.16-slim-bookworm\n", False),
        ("FROM python:3.12.16-alpine3.22\n", False),
        ("FROM python:3.12-slim-bookworm\n", True),
        # A multi-stage image ships the LAST stage, so that is the interpreter whose patch
        # matters: a floating builder base is not what runs, and a floating final base is.
        ("FROM python:3.11-slim AS builder\nFROM python:3.12.16-slim\n", False),
        ("FROM node:20 AS ui\nFROM python:3.12.16-slim\n", False),
        ("FROM python:3.12.16-slim\nFROM python:3.11-slim\n", True),
    ):
        reported = bool(_base_python_problems(text))
        if reported != must_report:
            raise AssertionError(
                f"the base-image check reads `{text.strip()}` as "
                f"{'a problem' if reported else 'clean'}, but the rule is: a full patch number "
                f"required of the stage the image ships (the last FROM), and anything that pins "
                f"it tighter - a variant or codename suffix, "
                f"or an exact `@sha256:<64 hex>` digest - accepted")
    problems = _base_python_problems(dockerfile)
    if problems:
        raise AssertionError("; ".join(problems))
    stripped = _image_install_problems("FROM python:3.12.16-slim\nRUN apt-get update\n")
    if len(stripped) != 2:
        raise AssertionError(
            f"an image that neither copies nor installs the closure must be reported twice, got "
            f"{stripped}: the install check has stopped looking"
        )
    # The advisory floor has to bite on every spelling of the install, and a legal pin has to
    # read as legal on every spelling too. The uv layer was previously found by matching the
    # literal text `pip install` before a bare `uv` on one physical line, which let `pip3`, an
    # option between `install` and the package, and a backslash continuation put a below-floor
    # uv in the image with this case green, while `uv==0.14` and `uv==0.14.0rc1` - both above
    # the floor - were read as unpinned. "behind" = exactly one problem naming the floor,
    # "unpinned" = the no-exact-pin problem, "missing" = nothing in the image installs uv, and
    # "unreadable" = exactly one problem saying the pin is not a version it can order.
    floor = ".".join(map(str, MIN_IMAGE_UV_VERSION))
    base = "FROM python:3.12.16-slim\n"
    uv_installs = (
        ("RUN pip install uv==0.8.11\n", "behind"),
        ("RUN pip3 install uv==0.8.11\n", "behind"),
        ("RUN pip install --upgrade uv==0.8.11\n", "behind"),
        ("RUN pip install \\\n    uv==0.8.11 \\\n    --no-cache-dir\n", "behind"),
        ("RUN .venv/bin/python -m pip install uv==0.8.11\n", "behind"),
        ("RUN pip install uv\n", "unpinned"),
        ("RUN pip install uv>=0.13\n", "unpinned"),
        (f"RUN pip install uv=={floor}\n", "clean"),
        (f"RUN pip install \"uv=={floor}\" --no-cache-dir\n", "clean"),
        ("RUN pip install uv==0.14\n", "clean"),
        ("RUN pip install uv==0.14.0rc1\n", "clean"),
        # A prerelease sorts BEFORE the release it precedes, so `uv==0.13.4rc1` does not contain
        # the fix the floor names even though its digits are the floor's: the floor has to be
        # compared as a version, not as the digits before the first suffix.
        ("RUN pip install uv==0.13.4rc1\n", "behind"),
        ("RUN pip install uv==0.13.4.dev1\n", "behind"),
        ("RUN pip install uv==0.13.4.post1\n", "clean"),
        ("RUN pip install uv==0.13..4\n", "unreadable"),
        ("RUN pip install uv==0.14.0 --no-cache-dir  # newer than the advisory floor\n", "clean"),
        ("RUN pip install -r requirements.txt  # the closure came from uv.lock\n", "missing"),
        # The live image runs uv as the installer on the closure line: uv there is the tool,
        # not the package being pinned, and must not be read as an unpinned uv install.
        (f"RUN pip install uv=={floor}\n"
         "RUN uv pip install --system --no-cache-dir --no-deps -r requirements.txt\n", "clean"),
    )
    for line, expected in uv_installs:
        got = _build_toolchain_problems(base + line)
        if expected == "clean":
            wrong = bool(got)
        elif expected == "behind":
            wrong = len(got) != 1 or "below" not in got[0]
        elif expected == "unpinned":
            wrong = got != [UV_UNPINNED_PROBLEM]
        elif expected == "unreadable":
            wrong = len(got) != 1 or "cannot be shown to meet" not in got[0]
        else:
            wrong = got != [NO_UV_INSTALL_PROBLEM]
        if wrong:
            raise AssertionError(
                f"`{line.strip()}` reads as {got}, but the uv layer has to be found by what it "
                f"installs, not by one spelling of the instruction: expected {expected} "
                f"(uv 0.8.11 predates {'.'.join(map(str, MIN_IMAGE_UV_VERSION))} and must be "
                f"reported - GHSA-hq85-5cpj-mr62, its vendored root store still trusts the "
                f"compromised emSign intermediates - while any pin above the floor must pass in "
                f"any release form, and a prerelease of the floor itself must not)")
    problems = _image_install_problems(dockerfile) + _build_toolchain_problems(dockerfile)
    if problems:
        raise AssertionError(
            f"the image no longer installs the locked closure it is guarded for: {problems}"
        )


def _lock_versions() -> dict[str, str]:
    """Locked name -> version for every distribution uv.lock resolved. The lock resolves
    linux only (`environments` in pyproject.toml), which is the platform the image runs."""
    data = tomllib.loads(LOCK.read_text(encoding="utf-8"))
    return {_normalized(str(p["name"])): str(p["version"]) for p in data.get("package", [])}


def _manifest_lock_mismatches(declared: dict[str, str], lock: dict[str, str]) -> list[str]:
    """Manifest pins the lock does not hold. Without this, the manifest is unread by any
    check here: `uv export --frozen` reports the lock as it stands and exits 0 even when
    the manifest asks for a version the lock does not contain, so a dependency edit that
    skips `uv lock` ships the lock's choice silently."""
    problems: list[str] = []
    for name, pin in sorted(declared.items()):
        if not pin:
            problems.append(f"{name}: declared without ==, so the resolver picks the version")
        elif name not in lock:
            problems.append(f"{name}=={pin}: declared, but uv.lock holds no such package")
        elif lock[name] != pin:
            problems.append(f"{name}: the manifest pins {pin}, uv.lock holds {lock[name]}")
    return problems


def case_manifest_pins_match_the_lock() -> None:
    # An environment marker and an extras bracket both contain `==`, so the pin has to be read
    # from the specifier section alone: partitioning the whole requirement on `==` read
    # `uvicorn[standard]>=0.30; sys_platform == "linux"` as pinning a version called `linux`,
    # which case 5 then reports as a version the lock does not hold rather than as the honest
    # "declared without ==". Unexercised by the live manifest - all 176 runtime pins are exact
    # `==` - which is exactly why it is checked here on the forms the manifest can grow.
    forms = _declared_requirements({"project": {
        "dependencies": [
            "textract==1.6.5",
            "docx2txt[all]==0.9",
            "six<2",
            'uvicorn[standard]>=0.30; sys_platform == "linux"',
            'websockets>=15.0; python_version == "3.12"',
        ],
        "optional-dependencies": {"dev": ["ruff==0.14.5"]},
    }})
    if forms != {"textract": "1.6.5", "docx2txt": "0.9", "six": "", "uvicorn": "",
                 "websockets": "", "ruff": "0.14.5"}:
        raise AssertionError(
            f"the manifest reader mis-reads which requirements pin a version: {forms}. The "
            f"version must come from the specifier section only - a marker (`; sys_platform == "
            f"\"linux\"`) and an extras bracket both contain `==` - and a declaration written "
            f"with any other operator must read as unpinned, not as a version uv.lock cannot "
            f"hold")
    declared = _declared_requirements(tomllib.loads(PYPROJECT.read_text(encoding="utf-8")))
    synthetic = _manifest_lock_mismatches(
        {"click": "99.0.0", "six": "1.17.0"}, {"click": "8.4.1", "six": "1.17.0"}
    )
    if synthetic != ["click: the manifest pins 99.0.0, uv.lock holds 8.4.1"]:
        raise AssertionError(
            f"the manifest-versus-lock comparison is not comparing versions: {synthetic}"
        )
    # The other half of the same comparison, which no live data can exercise: every name in the
    # manifest, the lock and the export is already in PEP 503's canonical form, so deleting the
    # folding from either reader - `_bare_name` on the manifest side, the key fold on the lock side -
    # left all eight cases green (measured 2026-11-27) while a hand-written `pdfminer.six` pin would
    # then read as a distribution uv.lock has never heard of. Each row runs the live readers and the
    # live comparison, and differs from its partner only in punctuation or case, so the reddening
    # depends on the fold and not on the fixture's spelling.
    for manifest_req, lock_name in (("pdfminer.six==20251230", "pdfminer-six"),
                                    ("pdfminer-six==20251230", "PDFminer.Six")):
        spelled = _manifest_lock_mismatches(
            {_bare_name(manifest_req): _declared_pin(manifest_req)},
            {_normalized(lock_name): "20251230"})
        split = [p for p in spelled if "holds no such package" in p]
        if split:
            raise AssertionError(
                f"a manifest declaring `{manifest_req}` against a lock naming `{lock_name}` reads as "
                f"two distributions ({split}): pip, the resolver and uv's own output call them one. "
                f"Both sides of this comparison are supposed to fold case and runs of `-`, `_` and "
                f"`.` before looking anything up, and only this control can tell that the fold is "
                f"still there - the live files never will, because every name in them is already "
                f"canonical")
    lock = _lock_versions()
    if not lock:
        raise AssertionError("uv.lock resolved no packages, so the manifest has nothing to be checked against")
    problems = _manifest_lock_mismatches(declared, lock)
    if problems:
        raise AssertionError(
            f"{len(problems)} manifest pin(s) the committed lock does not implement: {problems}. "
            f"The image is built from the lock's export, not from the manifest, so these are not "
            f"what ships - run `uv lock --python 3.12` and regenerate requirements.txt"
        )


def case_textract_overrides_are_still_declared() -> None:
    manifest = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    specifier_control = {spec: _bare_name(spec) for spec in
                         ("six<2", "argcomplete>=3.5,<4", "docx2txt[all]==0.9", 'uvicorn[standard]>=0.30; sys_platform == "linux"')}
    if specifier_control != {"six<2": "six", "argcomplete>=3.5,<4": "argcomplete",
                             "docx2txt[all]==0.9": "docx2txt",
                             'uvicorn[standard]>=0.30; sys_platform == "linux"': "uvicorn"}:
        raise AssertionError(
            f"a requirement written with a specifier other than == is not read as its package "
            f"name: {specifier_control}. Splitting on `>=` and `==` alone reads `six<2` as a "
            f"package called six<2, so a correct tighter override would be reported as missing")
    overrides = {_bare_name(str(r))
                 for r in manifest.get("tool", {}).get("uv", {}).get("override-dependencies", [])}
    # Both directions compare canonical names, and the control below is why: pip, the resolver and
    # uv's own output treat `pdfminer.six`, `pdfminer_six` and `pdfminer-six` as one distribution,
    # so a spelling difference between this list and the manifest must not read either as an
    # override nobody recorded or as a conflict nobody overrode.
    spellings = {_normalized(s) for s in ("pdfminer.six", "pdfminer_six", "pdfminer-Six")}
    if spellings != {"pdfminer-six"}:
        raise AssertionError(
            f"package names are not canonicalized the way the resolver sees them: "
            f"{sorted(spellings)} for three spellings of one distribution. PEP 503 folds case and "
            f"runs of `-`, `_` and `.` to a single `-`; a comparison that leaves a dot alone calls "
            f"the same package two names, so a hand-written `pdfminer.six` override would be "
            f"reported as missing and its deletion as unrecorded")
    # `_bare_name` rather than `_normalized` here: these are requirement strings, and the manifest's
    # own overrides are read through `_bare_name` above, so one reader decides both sides. Routing
    # this half through a second fold call left a comparison site whose fold no control could redden
    # - `case_manifest_pins_match_the_lock` now pins the fold both sites use.
    recorded = {_bare_name(str(name)) for name in TEXTRACT_OVERRIDES}
    missing = [name for name in TEXTRACT_OVERRIDES
               if _bare_name(str(name)) not in overrides]
    if missing:
        raise AssertionError(
            f"the textract pin conflicts are no longer overridden for {missing}: the "
            f"resolver now refuses the set the image has installed since 2025-11-15, so a "
            f"`uv lock` will quietly move those packages back to the versions textract "
            f"demands - older than the ones the rest of this image runs on for the first "
            f"three, and for pdfminer-six back to the release that carries the advisories "
            f"its bump landed to clear"
        )
    # The other direction, and the one that mattered when the pdfminer-six CVE override was
    # added: an override the manifest declares but this list does not name is protected by
    # nothing, because every other case reads the LOCK, and a lock keeps the overridden version
    # long after the override that produced it is gone. Deleting such an override leaves all the
    # other cases green and moves the package back on the next `uv lock` - which for pdfminer-six
    # means back to the version that carries the advisories the bump landed to clear.
    unrecorded = sorted(overrides - recorded)
    if unrecorded:
        raise AssertionError(
            f"[tool.uv] override-dependencies declares {unrecorded}, which "
            f"TEXTRACT_OVERRIDES does not name, so no case fails if that override is deleted: "
            f"the lock still pins the overridden version, every other case compares against the "
            f"lock, and the next `uv lock` silently resolves the package back to whatever its "
            f"consumer demands. Add the name to TEXTRACT_OVERRIDES with the reason the override "
            f"exists, or delete the override deliberately"
        )
    # The floor, which is what the two set checks above cannot do: they compare names, and every
    # other case here compares lock against manifest against export, so moving this override to
    # the release textract demands and re-resolving keeps all three in step and puts the
    # unpatched `pickle.loads` back in the image with the whole file green. The lock's version is
    # the one that ships - the image installs the export of that lock with `--no-deps` - and a
    # manifest pin that disagrees with it is already reddened by `case_manifest_pins_match_the_lock`.
    floor_control = {shape: _pdfminer_floor_state(shape) for shape in
                     ("20191110", "20251107", "20251230rc1", "20251230", "20251230.post1",
                      "20260107", "not-a-version")}
    if floor_control != {"20191110": "below", "20251107": "below", "20251230rc1": "below",
                         "20251230": "ok", "20251230.post1": "ok", "20260107": "ok",
                         "not-a-version": "unreadable"}:
        raise AssertionError(
            f"the pdfminer floor comparison misread its own control: {floor_control}. Both "
            f"vulnerable releases and a prerelease of the fixed one must read below, the fixed "
            f"release, its post release and any later release must read ok, and an unparseable "
            f"version must be reported rather than passed - otherwise the live check below passes "
            f"whatever the lock happens to hold, which is how a version-guarded fix regresses "
            f"quietly")
    locked_pdfminer = _lock_versions().get("pdfminer-six")
    floor_state = _pdfminer_floor_state(locked_pdfminer or "")
    if floor_state != "ok":
        reads = ("is not a version, so it cannot be shown to meet" if floor_state == "unreadable"
                 else "is below")
        raise AssertionError(
            f"uv.lock resolves pdfminer-six to {locked_pdfminer!r}, which {reads} the advisory "
            f"floor {MIN_PDFMINER_PEP440}: at that release the CMap loader hands a name taken from "
            f"the PDF itself to `pickle.loads` (GHSA-wf5f-4jwr-ppcp / CVE-2025-64512, fenced at "
            f"20251107 only along the path; GHSA-f83h-ghpp-7wcc / CVE-2025-70559 holds 20251107 "
            f"affected until {MIN_PDFMINER_PEP440}). The image installs the export of this lock "
            f"with `--no-deps`, so this is the release that ships, and the override has to carry "
            f"the fix - the name checks in this case cannot see a version move")


# --- The serving-stack pairing: one tracked home, and the README copy has to agree with it ------

# The pairing an operator installs is deliberately absent from uv.lock and requirements.txt (case 2
# keeps it out so the app lock stays portable across GPUs), so it lives in a constant the serve
# wrapper builds its own install text from, and the README install block is a hand-written copy of
# it. Copies nothing compares are how `0.28.0` survived in the README and in the wrapper's error
# text after the deploy profiles moved to a different pairing: three places naming it, each rotting
# on its own.
SERVING_NAMES = ("vllm", "vllm-omni")
# `<name>==<version>` - the shape a stranded or contradicting serving-stack pin takes in either file.
_SERVING_PIN_RE = re.compile(r"\b(vllm-omni|vllm)==['\"]?([0-9][0-9.]*)")


def _serving_pins_of(wrapper_source: str) -> dict[str, str]:
    """`SERVING_STACK_PINS` from the wrapper source as name -> pin, or {} when the file no longer
    holds that name bound to a plain dict of strings. Parsed with `ast`, not a regex, so a
    reformatted dict, a comment inside it, or a value that is not a dict cannot read as a pairing
    the wrapper does not actually hold."""
    try:
        tree = ast.parse(wrapper_source)
    except SyntaxError:
        return {}
    for node in tree.body:
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        if not any(isinstance(t, ast.Name) and t.id == "SERVING_STACK_PINS" for t in targets):
            continue
        try:
            value = ast.literal_eval(node.value)
        except (ValueError, TypeError):
            return {}
        if isinstance(value, dict) and all(
                isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
            return dict(value)
        return {}
    return {}


def _serving_pairing_problems(wrapper_source: str, readme: str) -> list[str]:
    """Ways the pairing record can come apart: no home at all, one name missing, a pin that is not
    a pin, a version hardcoded in the file that is supposed to interpolate the constant, or a
    README advertising a different pairing than the one the wrapper and the profiles are written
    for - which is the state an operator copies by hand and then boots a stack the profiles say
    cannot run."""
    pins = _serving_pins_of(wrapper_source)
    if not pins:
        return ["`scripts/serve_qwen3_tts.py` no longer binds SERVING_STACK_PINS to a dict of "
                "package -> pinned version, so the pairing an operator installs has no tracked "
                "home - it belongs there rather than in deploy-profile header comments, because "
                "six comments each rot on their own"]
    problems: list[str] = []
    malformed = set()
    for name in SERVING_NAMES:
        if name not in pins:
            problems.append(f"SERVING_STACK_PINS does not name {name}: the install command has to "
                            f"pin both, because published vllm-omni metadata declares no vllm "
                            f"Requires-Dist, so naming one floats the other")
            malformed.add(name)
        elif not re.fullmatch(r"\d+(\.\d+)*", pins[name]):
            problems.append(f"SERVING_STACK_PINS[{name!r}] is {pins[name]!r}, not an exact version: "
                            f"a floating pairing resolves differently on every box, and the deploy "
                            f"profiles are keyed to one pairing")
            malformed.add(name)
    stranded = sorted({f"{n}=={v}" for n, v in _SERVING_PIN_RE.findall(wrapper_source)})
    if stranded:
        problems.append(f"the serve wrapper hardcodes a serving-stack version {stranded}: only "
                        f"SERVING_STACK_PINS may hold a number, so the usage text and the install "
                        f"hint cannot drift from the record")
    readme_pins: dict[str, set[str]] = {}
    for name, version in _SERVING_PIN_RE.findall(readme):
        readme_pins.setdefault(name, set()).add(version)
    for name, pin in sorted(pins.items()):
        if name in malformed:
            continue  # the home is the actionable problem; comparing a malformed pin helps nobody
        found = readme_pins.get(name, set())
        if not found:
            problems.append(f"README.md names no {name} pin: its install block is the only copy an "
                            f"operator reads, and installing nothing takes whatever is newest")
        elif found != {pin}:
            problems.append(f"README.md advertises {sorted(found)} for {name} while the tracked "
                            f"pairing pins {name}=={pin}: the profiles and the wrapper are written "
                            f"for the latter, and the README is what gets copied")
    return problems


def case_serving_pairing_has_one_home() -> None:
    good_wrapper = 'SERVING_STACK_PINS = {"vllm": "0.34.0", "vllm-omni": "0.34.0"}\n'
    good_readme = ('```bash\npip install "vllm==0.34.0"\n'
                   'pip install "vllm-omni==0.34.0"\n```\n')
    # The live tree can show only one of these states at a time, so each failure mode is exercised
    # on text it does not currently hold: a shipped README that agrees cannot prove the check works.
    for wrapper_text, readme_text, expected in (
        (good_wrapper, good_readme, 0),
        ("SERVING_STACK_PINS = []\n", good_readme, 1),
        ('SERVING_STACK_PINS = {"vllm": "0.34.0"}\n', good_readme, 1),
        ('SERVING_STACK_PINS = {"vllm": ">=0.34", "vllm-omni": "0.34.0"}\n', good_readme, 1),
        (good_wrapper + '_HINT = "pip install \\"vllm-omni==0.28.0\\""\n', good_readme, 1),
        (good_wrapper, 'pip install "vllm==0.28.0"\npip install "vllm-omni==0.28.0"\n', 2),
        (good_wrapper, "no pins here\n", 2),
    ):
        got = _serving_pairing_problems(wrapper_text, readme_text)
        if len(got) != expected:
            raise AssertionError(
                f"the pairing check read wrapper={wrapper_text.strip()!r} and "
                f"README={readme_text.strip()!r} as {got}, but it has to report exactly "
                f"{expected} problem(s): a missing or non-dict home, a missing name, a pin that is "
                f"not an exact version, a version hardcoded in the wrapper, and a README that "
                f"disagrees or names nothing are each exactly one problem")
    problems = _serving_pairing_problems(SERVE_WRAPPER.read_text(encoding="utf-8"),
                                         README.read_text(encoding="utf-8"))
    if problems:
        raise AssertionError("; ".join(problems))


def _flat_target_names(target, into: set[str]) -> None:
    """Names bound by an assignment or loop target, tuples and lists unpacked."""
    stack = [target]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Name):
            into.add(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            stack.extend(node.elts)


def _module_level_bindings(source: str) -> set[str] | None:
    """The names importing this module gains - module level only, or None if it does not parse.

    Only module level counts, because only module level is importable: a name created inside a
    function body is invisible to `from <module> import <name>`, which is the difference this
    check exists to see. A name created by a top-level if / try / while / for / with block DOES
    count, because that block runs when the module is first imported - so function and class
    bodies are not descended into, and the other compound statements are.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    names: set[str] = set()

    def walk(stmts) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.Import):
                names.update(a.asname or a.name.split(".")[0] for a in stmt.names)
            elif isinstance(stmt, ast.ImportFrom):
                names.update(a.asname or a.name for a in stmt.names)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(stmt.name)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    _flat_target_names(target, names)
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                names.add(stmt.target.id)
            elif isinstance(stmt, (ast.For, ast.AsyncFor)):
                _flat_target_names(stmt.target, names)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    if item.optional_vars is not None:
                        _flat_target_names(item.optional_vars, names)
            elif isinstance(stmt, (ast.If, ast.Try, ast.While)):
                walk(getattr(stmt, "body", []))
                walk(getattr(stmt, "orelse", []))
                walk(getattr(stmt, "finalbody", []))
                for handler in getattr(stmt, "handlers", []):
                    walk(handler.body)

    walk(tree.body)
    return names


def _tracked_python_sources() -> dict[str, tuple[str, str]]:
    """module name -> (repo-relative path, source) for every .py this repo tracks.

    Tracked, not every .py under the root, because the set that matters is the set the release
    ships and not the set one machine happens to hold: this tree can carry untracked macOS
    AppleDouble `._*.py` sidecars, at least one of which does not parse, and a filesystem walk
    would then redden this guard over a file git has never seen (that is also what scopes any
    compileall or lint pass; re-read 2026-11-27 - no such sidecar is present right now, so the
    scoping is not there for a file that happens to be sitting here today).
    """
    git = shutil.which("git")
    if git is None:
        raise AssertionError(
            "git is not on PATH, so the tracked .py set cannot be listed and the import graph "
            "would be checked against nothing"
        )
    proc = _subprocess_run([git, "ls-files", "-z", "--", "*.py"], "the tracked .py listing")
    if proc.returncode != 0:
        raise AssertionError(
            f"`git ls-files '*.py'` failed ({proc.returncode}): {proc.stderr.strip()[:400]}"
        )
    sources: dict[str, tuple[str, str]] = {}
    for rel in proc.stdout.split("\0"):
        if not rel:
            continue
        try:
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise AssertionError(f"tracked file {rel} cannot be read: {exc}") from exc
        sources[rel[:-3].replace("/", ".")] = (rel, text)
    if not sources:
        raise AssertionError("git tracked no .py file at all, so the import graph checked nothing")
    return sources


def _import_resolution_problems(sources: dict[str, tuple[str, str]]) -> list[str]:
    """Every `from <repo module> import <name>` where that module never binds <name> at module level.

    The search order is the interpreter's, not a convenience: this repo's Python is script-style,
    and `python path/to/x.py` puts that file's own directory at `sys.path[0]`. The two `scripts/qa`
    probes insert directories explicitly as well - `sys.path.insert(0, REPO_ROOT)` followed by
    `sys.path.insert(0, <the qa directory>)`, which leaves the qa directory ahead of the repo root
    and both ahead of any installed module - which is how their bare
    `from voice_design_ab_test import ...` resolves to a sibling file. So a name with no dots is
    looked for first among the importing file's siblings, then at the repo root, then as a
    submodule of the package it names; anything still unresolved is stdlib or site-packages, and
    this guard reads the repo, not the venv. A name that exists in both places is therefore
    attributed to the sibling - the file that would actually be loaded.

    Measured 2026-11-27 over the 34 tracked `.py`: the bare from-imports of a repo module are
    `app.py`'s five imports of root-level modules (`book_to_txt`,
    `identify_characters_and_output_book_to_jsonl`, `generate_audiobook`, `add_emotion_tags`,
    `generate_voice_designs`) and the two probes' five names out of
    `voice_design_ab_test.py`, and no tracked file's name shadows an installed or stdlib module
    that this repo imports by bare name - so nothing is attributed to the wrong file today, and
    the collision that would matter is already attributed the way run time resolves it.

    Three things this still does not see, by design: an `import a.b` read as attribute access
    (`a.b.NAME`); a provider module deleted outright, whose consumer's then-dotted name falls into
    the same skip as a third-party import because a deleted file is not in the repo to read; and a
    bare sibling name in a module that is only ever imported rather than run - nothing under
    `utils/` has a `__main__` block, so nothing puts that directory on `sys.path`, yet a bare
    `from llm_settings import X` written there reads as the sibling reference it would be if that
    file were run as a script.
    """
    bindings: dict[str, set[str]] = {}
    problems: list[str] = []
    for mod, (rel, text) in sources.items():
        parsed = _module_level_bindings(text)
        if parsed is None:
            problems.append(f"{rel} does not parse, so the names it imports cannot be checked")
            parsed = set()
        bindings[mod] = parsed
    # The repo has no __init__.py anywhere, so a package here is a bare directory and the only
    # names `from <package> import <x>` can legitimately name are its submodules.
    package_children: dict[str, set[str]] = {}
    for mod in sources:
        parts = mod.split(".")
        for i in range(1, len(parts)):
            package_children.setdefault(".".join(parts[:i]), set()).add(parts[i])
    for mod, (rel, text) in sorted(sources.items()):
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue  # already reported above
        for node in ast.walk(tree):  # bodies included: the bug this guards sat in a function body
            if not isinstance(node, ast.ImportFrom) or node.level or not node.module:
                continue
            provider = node.module
            allowed = None
            if "." not in node.module:
                here = mod.rpartition(".")[0]
                if here:
                    sibling = f"{here}.{node.module}"
                    allowed = bindings.get(sibling)
                    if allowed is not None:
                        provider = sibling
            if allowed is None:
                allowed = bindings.get(node.module)
            if allowed is None:
                allowed = package_children.get(node.module)
                if allowed is None:
                    continue  # a stdlib or site-packages module: this guard reads the repo, not the venv
            for alias in node.names:
                if alias.name == "*" or alias.name in allowed:
                    continue
                problems.append(
                    f"{rel}:{node.lineno}: `from {node.module} import {alias.name}` - "
                    f"{provider} binds no {alias.name} at module level, so that import raises "
                    f"ImportError every time the line runs"
                )
    return problems


def case_repo_imports_resolve() -> None:
    sources = _tracked_python_sources()
    provider = ("CONST = 3\n"
                "def helper(): pass\n"
                "if True:\n"
                "    import os\n"
                "def outer():\n"
                "    only_inside = 1\n")
    cases = (
        ("an import of a module-level constant, def and top-level-if binding",
         {"pkg.mod": provider, "pkg.user": "from pkg.mod import CONST, helper, os\n"}, 0),
        ("an import of a name bound only inside a function body",
         {"pkg.mod": provider, "pkg.user": "from pkg.mod import only_inside\n"}, 1),
        ("an import of a name the target never mentions",
         {"pkg.mod": provider, "pkg.user": "from pkg.mod import never_bound\n"}, 1),
        ("an import from a package directory, which names a submodule",
         {"pkg.mod": provider, "pkg.user": "from pkg import mod\n"}, 0),
        ("an import from a module outside the repo, which this guard does not read",
         {"pkg.user": "from httpx import AsyncClient\n"}, 0),
        ("a bare import of a sibling file, which the harnesses' own `sys.path` insert resolves",
         {"harness.mod": provider, "harness.user": "from mod import never_bound\n"}, 1),
        ("a bare import of a sibling file naming what it binds, while the repo root holds a "
         "same-named module that does not",
         {"mod": "OTHER = 1\n", "harness.mod": provider,
          "harness.user": "from mod import CONST\n"}, 0),
        ("a bare import of a sibling file that shadows a same-named repo-root module which would "
         "have answered",
         {"mod": provider, "harness.mod": "OTHER = 1\n",
          "harness.user": "from mod import CONST\n"}, 1),
        ("an import inside a function body, naming what the target binds",
         {"pkg.mod": provider, "pkg.user": "def go():\n    from pkg.mod import CONST\n"}, 0),
        ("an import inside a function body, naming what it does not bind",
         {"pkg.mod": provider, "pkg.user": "def go():\n    from pkg.mod import never_bound\n"}, 1),
        ("an import from a package directory naming no submodule of it",
         {"pkg.mod": provider, "pkg.user": "from pkg import no_such_sub\n"}, 1),
        ("a re-export: the carrier's own import binds the name for its readers, at any depth",
         {"pkg.mod": provider, "pkg.carrier": "from pkg.mod import CONST\n",
          "pkg.chain": "from pkg.carrier import CONST\n",
          "pkg.user": "from pkg.chain import CONST\n"}, 0),
        ("a consumer that does not parse, reported once rather than skipped",
         {"pkg.user": "from pkg.mod import (\n"}, 1),
    )
    for label, synthetic, expected in cases:
        with_paths = {mod: (mod.replace(".", "/") + ".py", text)
                      for mod, text in synthetic.items()}
        got = _import_resolution_problems(with_paths)
        if len(got) != expected:
            raise AssertionError(
                f"the import check read {label} as {got}; it has to report exactly {expected} "
                f"problem(s). These controls are the check's own contract: a name counts as bound "
                f"at module level, when a top-level if/try block creates it, and when a carrier "
                f"re-exports it however many hops away; a bare name is answered by the importing "
                f"file's own directory before the repo root is, in `sys.path` order, so a sibling "
                f"file both satisfies and shadows a same-named module higher up the path; a "
                f"function-local name, an unbound name and a package with no such submodule are "
                f"one problem each; a third-party import is none; an unparseable file is reported "
                f"rather than skipped. Imports inside a function body are in the contract because "
                f"the break this case exists for sat in one.")
    problems = _import_resolution_problems(sources)
    if problems:
        raise AssertionError("; ".join(problems))


def _workflow_run_commands(text: str) -> list[str]:
    """Every command a workflow runs, in file order, with a block scalar (`run: |`) folded to
    one line so a flag is still visible in the command it belongs to."""
    commands: list[str] = []
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        step = re.match(r"^\s*(?:-\s+)?run:\s*(.*)$", line)
        if step:
            scalar = step.group(1).strip()
            indent = len(line) - len(line.lstrip())
            if scalar[:1] in "|>":
                index += 1
                body: list[str] = []
                while index < len(lines):
                    following = lines[index]
                    if following.strip() and (len(following) - len(following.lstrip())) <= indent:
                        break
                    # A `#` line inside a `run:` block is a comment the shell never sees, so it is
                    # not part of any command. Folding it in lets a step disabled by a comment read
                    # as a step that still runs.
                    if following.lstrip().startswith("#"):
                        index += 1
                        continue
                    body.append(following.strip())
                    index += 1
                commands.append(" ".join(part for part in body if part))
                continue
            commands.append(scalar.strip("'\""))
        index += 1
    return commands


def _unwired_guards(guards: list[str], commands: list[str]) -> list[str]:
    """Which guards no command in the job runs.

    Only a line the shell executes counts as a command: a guard whose step someone commented out
    still names its path, and a check that accepted that would report a guard as verified while
    the job runs nothing for it.
    """
    return [g for g in guards if not any(g in c for c in commands)]


def _is_dunder_main_compare(node: ast.AST) -> bool:
    """One `__name__ == "__main__"` comparison, in either operand order."""
    if not isinstance(node, ast.Compare) or not isinstance(node.ops[0], ast.Eq):
        return False
    operands = [node.left, *node.comparators]
    names = {o.id for o in operands if isinstance(o, ast.Name)}
    strings = {o.value for o in operands if isinstance(o, ast.Constant) and isinstance(o.value, str)}
    return "__name__" in names and "__main__" in strings


def _has_dunder_main_driver(node: ast.stmt) -> bool:
    """True for a module-level `if` whose test holds a `__name__ == "__main__"` comparison, in either
    operand order and at any depth within that test.

    This is the marker that separates a guard from a module the guards share: the driver is what
    runs the cases, so it is the only thing a workflow step could point at. Depth is part of the
    rule, not a refinement of it: a driver written as a compound condition -
    `if __name__ == "__main__" and len(sys.argv) > 1:` - has a `BoolOp` test rather than a
    `Compare`, and reading only the bare comparison classifies that guard as a helper module, so
    the file silently loses its step and the job still reports green. That is the exact failure
    this classifier exists to prevent. Which statements count as module level is decided by
    `_driver_candidate_statements`, not here.
    """
    return isinstance(node, ast.If) and any(
        _is_dunder_main_compare(child) for child in ast.walk(node.test))


def _module_level_nodes(tree: ast.Module) -> list[ast.AST]:
    """Every node `ast.walk` reaches, minus everything inside a function or class body.

    The exclusion is about what `_tracked_guard_paths` asks — is this file a script a workflow step
    can point at — not about whether a marker buried inside one would execute. A
    `__name__ == \"__main__\"` test inside a `def` runs only if something calls that function, so such
    a file runs no cases of its own and is a helper module by that helper's own definition. One
    written directly in a `class` body is NOT dead code, and the old sentence called it that: a class
    body executes both when the module is imported and when the file is run, so run, the marker's
    condition holds and its block fires; imported, the body still executes, only the condition is
    false (measured 2026-11-28 with a two-line file). What makes the exclusion right is not that the
    block is unreachable but that the file offers no driver at the level a step can name.

    Until 2026-11-30 that reasoning was the only thing holding the exclusion up. This function has one
    caller, the fail-open existence check in case 8, and every source that check reads writes its
    driver where both walks agree, so deleting the exclusion — returning the whole `ast.walk` — left
    this file at 8/8 (measured on the committed tree). What this docstring claimed then, that a driver
    buried in a `def` or a `class` "is the mutation this fixture exists for", described a fixture that
    did not exist. `buried_placements` in case 8 now writes a marker inside a `def` and inside a
    `class` and demands this function decline both, so that mutation reddens it.

    The fail-open fixture needs a driver that the module could actually run: nested in `try`/`else`,
    `try`/`finally`, `with`, `for`, `match`, an `elif` body or a plain nested `if` — the seven
    placements `fail_open_placements` holds — is the point of that fixture, so the existence check has
    to allow those placements and refuse a buried one, or the fixture can stop demonstrating a
    declined placement while the case still reports ok."""
    inside = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            inside.update(id(child) for child in ast.walk(node) if child is not node)
    return [node for node in ast.walk(tree) if id(node) not in inside]


def _parse_fixture(source: str, name: str) -> ast.Module:
    """Parse a fixture's own source for the two existence checks in case 8, by name.

    `ast.parse` names an unparseable string `<unknown>`, and both call sites sit outside any handler,
    so a fixture that stopped parsing reported itself as `expected ':' (<unknown>, line 1)` - measured
    2026-11-30 with one fixture's `for` line broken, with this helper reverted. The case label and the
    tally still printed, because `main()` catches every exception per case; what the message could not
    say was which fixture had stopped parsing, and that a fixture which does not parse no longer
    demonstrates the placement it stands for. Corrected 2026-11-30 against the runner: this docstring
    first claimed the file died naming no case and printing no tally, which `main()`'s per-case
    `except Exception` contradicts, so the defect is a message that points nowhere rather than a run
    that reports nothing.

    The filename goes into `ast.parse` and the failure is raised as an `AssertionError` naming the
    fixture, so the same broken source reads "the tests/test_for_driver.py fixture source no longer
    parses (expected ':' at line 1)" - the channel the per-case runner reports and the job's
    step-coverage reader parses. Fail-closed either way; this only decides what the one message
    says."""
    try:
        return ast.parse(source, filename=name)
    except SyntaxError as exc:
        raise AssertionError(
            f"the {name} fixture source no longer parses ({exc.msg} at line {exc.lineno}), so the "
            "placement it stands for is no longer demonstrated, and the existence checks below would "
            "answer about a tree they never read") from exc


def _driver_candidate_statements(body: list[ast.stmt]) -> list[ast.stmt]:
    """The statements that can hold this module's driver: the module-level ones, plus the two
    containers a driver legitimately sits inside.

    An `elif` arm is stored as a nested `If` in the previous arm's `orelse`, and a driver wrapped
    in a module-level `try:` (the ordinary way to make a guard's imports optional) is one level
    below `tree.body`. Reading only `tree.body` calls both spellings helper modules, so the guard
    loses its step and the job still reports green. A nested `if` inside a plain `if` or loop body
    is deliberately not opened: a driver that only runs under an outer condition is not the
    module's entry point.
    """
    out: list[ast.stmt] = []
    for stmt in body:
        out.append(stmt)
        if isinstance(stmt, ast.If):
            out.extend(_driver_candidate_statements(stmt.orelse))
        elif isinstance(stmt, ast.Try):
            for handler in stmt.handlers:
                out.extend(_driver_candidate_statements(handler.body))
            out.extend(_driver_candidate_statements(stmt.body))
    return out


def _tracked_guard_paths(paths: list[str], root: Path = REPO_ROOT) -> list[str]:
    """Which of these tracked paths under `tests/` are guards that need a step of their own.

    A guard is a standalone script with its own `if __name__ == "__main__"` driver: that driver
    is what makes it runnable at all, and it is the only thing the job can name as a step. A
    helper module shared by the guards has no driver, runs no cases of its own, and asking for a
    step for it would redden the job over a file that has nothing to run.
    """
    guards = []
    for path in paths:
        if not path.endswith(".py"):
            continue
        try:
            tree = ast.parse((root / path).read_text(encoding="utf-8"))
        except (OSError, SyntaxError, ValueError) as exc:
            raise AssertionError(
                f"{path} is tracked under tests/ but could not be parsed to decide whether it is "
                f"a guard ({exc}): a file the check cannot read is a file whose coverage is "
                f"unknown, so it fails here rather than being silently skipped")
        if any(_has_dunder_main_driver(node)
               for node in _driver_candidate_statements(tree.body)):
            guards.append(path)
    return sorted(guards)


def case_ci_builds_from_the_lock_and_asserts_it_is_current() -> None:
    # Both halves were measured, not assumed, on 2026-11-27 in a throwaway `git archive HEAD`
    # checkout driven by the image's pinned resolver (`uv run --with uv==0.13.4`): on the tree as
    # committed, `uv sync --locked --extra dev` exits 0; bump the manifest's `version` and leave
    # uv.lock alone and `uv sync --frozen --extra dev` still exits 0 and installs, while the same
    # command with `--locked` exits 1 with "The lockfile at `uv.lock` needs to be updated".
    # `--frozen` reads the lock and never asks whether it still answers the manifest, so the
    # environment the guards ran against is one nothing chose. Case 5 compares the pins the
    # manifest DECLARES against the lock, which is most of the graph but not the markers, the
    # `environments` list or anything the resolver adds - the freshness assertion is what covers
    # the rest, and it costs one flag.
    synthetic = (
        "jobs:\n  g:\n    steps:\n      - name: build\n        run: uv sync --frozen --extra dev\n"
        "      - name: guard\n        run: |\n          .venv/bin/python tests/x.py\n"
        "          echo done\n")
    folded = _workflow_run_commands(synthetic)
    if folded != ["uv sync --frozen --extra dev",
                  ".venv/bin/python tests/x.py echo done"]:
        raise AssertionError(
            f"the workflow reader mis-reads the steps it is checking: {folded}. A `- name:` step's "
            f"`run:` scalar and a block scalar (`run: |`) both have to come out as one command, or "
            f"a flag sitting in a multi-line step reads as absent and a passing job is a fiction")
    if not GUARDS_WORKFLOW.exists():
        raise AssertionError(
            f"{GUARDS_WORKFLOW.relative_to(REPO_ROOT)} is missing, so nothing runs the guards: "
            f"the files under tests/ are standalone scripts and a bare `pytest` collects zero "
            f"cases from them (measured 2026-11-27: `collected 0 items`, exit 5)")
    commands = _workflow_run_commands(GUARDS_WORKFLOW.read_text(encoding="utf-8"))
    if not commands:
        raise AssertionError(
            f"{GUARDS_WORKFLOW.relative_to(REPO_ROOT)} runs no command, so the job is a no-op")
    syncs = [c for c in commands if re.search(r"\buv\s+sync\b", c)]
    if len(syncs) != 1:
        raise AssertionError(
            f"expected exactly one `uv sync` step to build the environment from the lock, found "
            f"{len(syncs)}: {syncs}")
    checks_lock = bool(re.search(r"--locked\b", syncs[0])) or any(
        re.search(r"\buv\s+lock\s+--check\b", c) for c in commands)
    if not checks_lock:
        raise AssertionError(
            f"the job builds from the committed lock without asserting the lock is current: "
            f"`{syncs[0]}`. `--frozen` installs whatever the lock says even after the manifest "
            f"moves past it (measured: a manifest `version` bump with uv.lock untouched passes "
            f"`--frozen` at exit 0 and fails `--locked` at exit 1), so the set the guards ran "
            f"against is one nothing chose; add `--locked` to that step, or a `uv lock --check` "
            f"step before it")
    # The job installs uv itself before that sync, and the floor which holds the image's uv has to
    # hold this step too: uv is what fetches the locked set and validates the TLS of every wheel it
    # downloads, and uv before the floor verifies that TLS against a vendored copy of the root
    # certificates which still trusts the compromised emSign intermediate (GHSA-hq85-5cpj-mr62).
    # The reader is controlled on synthetic commands first, because the shipped workflow holds only
    # the one legal spelling and nothing else in this case would notice a reader that missed the
    # step entirely.
    for fixture, expected in (
        ("python -m pip install --no-cache-dir uv==0.8.11", "below"),
        ("python -m pip install uv==0.13.4rc1", "below"),
        ("pip install uv", "unpinned"),
        ("python -m pip install --no-cache-dir uv==0.13.4", "ok"),
        ("pip install uv==0.14.0rc1", "ok"),
        ("uv sync --locked --extra dev", "not_uv"),
        ("python -m pip install --no-cache-dir ruff", "not_uv"),
    ):
        seen = _uv_install_state_of_command(fixture)
        if seen != expected:
            raise AssertionError(
                f"the job's uv-install reader classified {fixture!r} as {seen!r}, expected "
                f"{expected!r}. A uv install the reader misses is a floor nothing enforces: the job "
                f"then resolves the lock with a uv the image's own pin exists to exclude")
    # The install step has to exist in a form this case can read, not merely be pinned when present:
    # the floor is worth nothing if the job moved its uv somewhere the reader does not look, and the
    # count is what turns that silent move into a red. Controlled on synthetic command lists first,
    # because the shipped workflow holds only the one legal spelling.
    for fixture_commands, expected in (
        (["uses: astral-sh/setup-uv@v6", "uv sync --locked --extra dev",
          "python -m pip install --no-cache-dir ruff"], 0),
        (["python -m pip install --no-cache-dir uv==0.13.4", "uv sync --locked --extra dev"], 1),
        (["pipx install uv", "curl -LsSf https://astral.sh/uv/install.sh | sh",
          "uv sync --locked --extra dev"], 0),
    ):
        seen = len(_uv_install_steps(fixture_commands))
        if seen != expected:
            raise AssertionError(
                f"the uv-install reader counted {seen} installs in {fixture_commands}, expected "
                f"{expected}. A uv install it cannot see is a uv no floor holds, so the count that "
                "enforces the step's presence is only as good as the reader's spelling list")
    installs = _uv_install_steps(commands)
    if len(installs) != 1:
        raise AssertionError(
            f"{GUARDS_WORKFLOW.relative_to(REPO_ROOT)} must install uv itself, in exactly one step "
            f"this case can read: found {len(installs)} ({installs}) among {commands}. uv is what "
            "fetches the locked set and validates the TLS of every wheel it downloads, so a job that "
            "gets uv from a setup action, a script or the runner image instead resolves the lock and "
            "trusts the web with a tool no case here has ever read - the situation the image's own "
            "pin exists to escape, reported green (measured 2026-11-27: both a setup-action form and "
            "no install step at all passed the case that only pinned what it could see)")
    bad = {c: _uv_install_state_of_command(c) for c in installs
           if _uv_install_state_of_command(c) in ("below", "unpinned", "unreadable")}
    if bad:
        floor = ".".join(map(str, MIN_IMAGE_UV_VERSION))
        raise AssertionError(
            f"{GUARDS_WORKFLOW.relative_to(REPO_ROOT)} installs uv as {bad}, while the image is held "
            f"at a uv at or above {floor} because every uv before it validates TLS against vendored "
            "roots that include the compromised emSign intermediate (GHSA-hq85-5cpj-mr62). The job "
            "downloads the whole locked set with that tool, so the advisory the image pin escapes "
            f"runs in the job anyway; pin the step to uv=={floor} or above, as the Dockerfile does")
    # A guard step disabled by a comment must not count as wired, and the reader that decides that
    # has to be controlled on a synthetic job before it is trusted on the real one: the shipped
    # workflow holds no commented-out guard, so nothing else in this case would notice a reader
    # that folded comments into commands.
    commented = ("jobs:\n  g:\n    steps:\n      - name: guards\n        run: |\n"
                 "          # .venv/bin/python tests/test_disabled.py\n"
                 "          .venv/bin/python tests/test_enabled.py\n")
    commented_commands = _workflow_run_commands(commented)
    silent = _unwired_guards(["tests/test_enabled.py", "tests/test_disabled.py"],
                             commented_commands)
    if silent != ["tests/test_disabled.py"]:
        raise AssertionError(
            f"a job whose only mention of tests/test_disabled.py is a comment inside the step "
            f"reported {silent} as unrun. The reader folds a block scalar into one command, so "
            f"unless the `#` lines come out with it, commenting a guard step out leaves the job "
            f"green while that guard runs nowhere")
    # The classifier's own control, run before it is pointed at the real tree: the check below
    # demands a step for everything this function calls a guard, so a file that has no driver and
    # runs no cases must not come back from it, or the day a shared helper lands under `tests/`
    # the job reddens on a module nobody can give a step.
    with tempfile.TemporaryDirectory(prefix="audiobook-guard-shape-") as shape_dir:
        shape_root = Path(shape_dir)
        (shape_root / "tests").mkdir()
        (shape_root / "tests" / "test_driver.py").write_text(
            'CASES = []\n\n\nif __name__ == "__main__":\n    main()\n', encoding="utf-8")
        # A driver the classifier used to miss: the compound form is ordinary Python, and reading
        # only a bare comparison calls it a helper, so the guard loses its step and the job stays
        # green with a file nobody runs.
        (shape_root / "tests" / "test_compound_driver.py").write_text(
            'import sys\n\n\nif __name__ == "__main__" and len(sys.argv) > 1:\n    main()\n',
            encoding="utf-8")
        # Two more driver spellings that are ordinary Python and that a walk of the top-level
        # statements alone misses: `elif` lands in the enclosing `If`'s `orelse`, and a driver
        # wrapped in a module-level `try:` sits one level down. Both classify as helpers under
        # that walk, so the guard loses its step and the job still reports green.
        (shape_root / "tests" / "test_elif_driver.py").write_text(
            "import sys\n\nif len(sys.argv) > 99:\n    print('unused')\nelif __name__ == "
            '"__main__":\n    main()\n', encoding="utf-8")
        (shape_root / "tests" / "test_try_driver.py").write_text(
            'try:\n    if __name__ == "__main__":\n        main()\nexcept ImportError:\n'
            "    pass\n", encoding="utf-8")
        (shape_root / "tests" / "shared_helper.py").write_text(
            "def helper() -> int:\n    return 1\n", encoding="utf-8")
        # The precision half of the same control, which every fixture above leaves unpinned: each of
        # them either runs a driver or never writes the marker at all, so a classifier that only
        # searched the text for `__main__` - no parse tree, no extension rule beyond the name -
        # returns the identical four-file list and passes this control. A shared module that merely
        # names the marker in its docstring or a comment, which is how a helper explains how it is
        # meant to be used, is the file that tells the two implementations apart: it runs no cases,
        # so demanding a step for it reddens the job over a file nothing can execute.
        (shape_root / "tests" / "shared_marker_mention.py").write_text(
            '"""A shared helper. The `__main__` driver lives in the guard scripts, not here."""\n\n'
            "# `__main__` again in a comment, and still no driver in this module.\n"
            "def helper() -> int:\n    return 1\n", encoding="utf-8")
        (shape_root / "tests" / "notes.txt").write_text("prose\n", encoding="utf-8")
        sample = ["tests/test_driver.py", "tests/test_compound_driver.py",
                  "tests/test_elif_driver.py", "tests/test_try_driver.py",
                  "tests/shared_helper.py", "tests/shared_marker_mention.py",
                  "tests/notes.txt"]
        classified = _tracked_guard_paths(sample, shape_root)
        if classified != ["tests/test_compound_driver.py", "tests/test_driver.py",
                          "tests/test_elif_driver.py", "tests/test_try_driver.py"]:
            raise AssertionError(
                f"the guard classifier picked {classified} out of {sample}; it must pick every file "
                f"whose top-level statements - a module-level `if`, an `elif` arm of one, or an `if` "
                f"inside a module-level `try:` - hold a `__name__ == \"__main__\"` comparison, and "
                f"nothing else, because that driver is the only thing a workflow step could run. A "
                f"driver missed here is a guard that quietly loses its step; a helper module, a data "
                f"file, or a file that only mentions the marker in prose means the job will demand a "
                f"step for a file that runs no checks")
        # The narrowness of the walk, pinned from the helper side. `_driver_candidate_statements`
        # opens the module body, an `If`'s `orelse` (the `elif` arms) and a module-level `Try`'s body
        # and handler bodies, and deliberately stops there - so a driver written under `try`/`else`,
        # `try`/`finally`, `with`, `for`, `match`, inside an `elif`'s body, or inside a plain nested
        # `if` classifies as a helper. That direction is fail-OPEN: the file loses its step and the
        # job still reports green, which is why these seven shapes are held here rather than left to
        # the function's comment. Widening the walk is a contract decision, not a bug fix, and a
        # widening that is not decided reddens this fixture and names the shape it moved (measured
        # 2026-11-28: none of these placements had any fixture, so the whole contract was the
        # comment's promise).
        fail_open_placements = {
            "tests/test_try_else_driver.py": (
                "try:\n    main()\nexcept Exception:\n    pass\nelse:\n"
                '    if __name__ == "__main__":\n        main()\n'),
            "tests/test_try_finally_driver.py": (
                "try:\n    main()\nfinally:\n"
                '    if __name__ == "__main__":\n        main()\n'),
            "tests/test_with_driver.py": (
                'with contextlib.suppress(ImportError):\n'
                '    if __name__ == "__main__":\n        main()\n'),
            "tests/test_for_driver.py": (
                'for case in CASES:\n    if __name__ == "__main__":\n        main()\n'),
            "tests/test_match_driver.py": (
                'match mode:\n    case "run":\n        if __name__ == "__main__":\n            main()\n'),
            "tests/test_elif_body_driver.py": (
                'if mode == "a":\n    pass\nelif mode == "b":\n'
                '    if __name__ == "__main__":\n        main()\n'),
            "tests/test_nested_if_driver.py": (
                'if os.environ.get("RUN_GUARDS"):\n'
                '    if __name__ == "__main__":\n        main()\n'),
        }
        if not fail_open_placements:
            # Both loops below pass on an empty dict, so an emptied fixture would die later as
            # "could not be parsed / No such file" on the fixture that reads `missed_guard` - the
            # misleading-diagnosis shape this file elsewhere refuses.
            raise AssertionError(
                "fail_open_placements is empty, which makes this whole fixture green without "
                "comparing anything: it holds the placements the driver walk declines, and it has to "
                "be emptied deliberately (with this guard removed) rather than by dropping entries")
        for fail_path, fail_source in fail_open_placements.items():
            (shape_root / fail_path).write_text(fail_source, encoding="utf-8")
        # The first half: each source must really hold a runnable driver. Without it the comparison
        # below only records that the walk saw nothing, and a source whose driver had been deleted -
        # or which stopped parsing - saw nothing too, so the fixture would keep reporting a held
        # contract while it pinned an empty file. Since 2026-11-30 a source that stops parsing is
        # refused by name before this comparison (`_parse_fixture`), so what this half still has to
        # catch is a deleted or buried driver. This route reuses only the driver marker
        # (`_has_dunder_main_driver`) and searches every statement outside a function or class body
        # (`_module_level_nodes`), so it asks which drivers the module could actually run and not
        # which placements the shipped walk opens. Measured 2026-11-28: with only
        # the demand-side comparison below, deleting one fixture's driver left the file green, which
        # is the vacuity this half closes.
        driverless = [fail_path for fail_path, fail_source in fail_open_placements.items()
                      if not any(_has_dunder_main_driver(node)
                                 for node in _module_level_nodes(
                                     _parse_fixture(fail_source, fail_path)))]
        if driverless:
            raise AssertionError(
                f"the fail-open fixture {driverless} holds no `if` whose test compares `__name__` to "
                f"\"__main__\" outside a function or class body, so the walk's answer of `[]` for it "
                "pins a missing or buried driver rather than a placement the walk declines. Write the "
                "driver back at module level - the placements are "
                "the point of the fixture, and a file with no runnable driver is a helper module by definition")
        unseen = [fail_path for fail_path in fail_open_placements
                  if _tracked_guard_paths([fail_path], shape_root)]
        if unseen:
            raise AssertionError(
                f"the driver walk now sees a `__name__ == \"__main__\"` driver in {unseen}, placements "
                "its own docstring says it does not open. Widening the walk decides which files count "
                "as guards and so which ones the job must run - a contract change, and this fixture is "
                "where it has to be made: if the widening is intended, drop the shapes it now opens "
                "from `fail_open_placements` above and keep the ones it still misses")
        # The exclusion in `_module_level_nodes` — everything inside a function or class body is
        # dropped — is the other half of that contract, and it was pinned by nothing: measured
        # 2026-11-30 on the committed tree, making the helper `return list(ast.walk(tree))` left this
        # file at 8/8, because every fixture above writes its driver where the narrow walk and the
        # full walk give the same answer. Two sources close that, one per body kind, and each is held
        # from both sides so the comparison cannot go empty: the full walk really does find a driver
        # in the file (otherwise "the narrow walk finds none" would compare two nothings), the narrow
        # walk must not, and the job-facing consequence is stated beside it — a marker buried in a
        # body is a file `_tracked_guard_paths` calls a helper, so no step is demanded for it. A
        # class body is not dead code: it executes on import and on run, with the condition false on
        # import (measured 2026-11-28), which is why the exclusion is argued from "no driver at the
        # level a workflow step can name" and held here rather than from unreachability.
        buried_placements = {
            "tests/test_driver_in_def.py": (
                'def main_loop() -> None:\n'
                '    if __name__ == "__main__":\n        main()\n'),
            "tests/test_driver_in_class.py": (
                'class Runner:\n'
                '    if __name__ == "__main__":\n        main()\n'),
        }
        if len(buried_placements) != 2:
            # Every loop below passes on an empty dict, so a fixture that lost a source would report a
            # held pin while pinning nothing - the same vacuity the guard above refuses.
            raise AssertionError(
                "buried_placements must hold one source per body kind (a `def` and a `class`); it "
                f"holds {sorted(buried_placements)}")
        for buried_path, buried_source in buried_placements.items():
            buried_tree = _parse_fixture(buried_source, buried_path)
            if not any(_has_dunder_main_driver(node) for node in ast.walk(buried_tree)):
                raise AssertionError(
                    f"the buried-driver fixture {buried_path} holds no `__main__` test at all, so "
                    "demanding that the narrow walk find none compares two walks that both answer "
                    "nothing and the exclusion stays unpinned while the case reports ok")
            if any(_has_dunder_main_driver(node)
                   for node in _module_level_nodes(buried_tree)):
                raise AssertionError(
                    f"`_module_level_nodes` returned the `__main__` driver buried in {buried_path}'s "
                    "body, so the function-or-class-body exclusion is no longer in effect (returning "
                    "the whole `ast.walk` does exactly that). The exclusion is what keeps a driver "
                    "nobody can name as a step out of the module-level answer this oracle reads")
            (shape_root / buried_path).write_text(buried_source, encoding="utf-8")
            if _tracked_guard_paths([buried_path], shape_root):
                raise AssertionError(
                    f"the classifier calls {buried_path} a guard although its only `__main__` test "
                    "sits inside a body, so the job would demand a step for a driver no step can "
                    "name. The exclusion is about naming, not about running: a marker in a `def` "
                    "fires only if something calls the function, while one in a `class` body does "
                    "fire when the file is run (the body executes during module execution, where "
                    "`__name__` is the module's) and stays silent when it is imported")
        # The consequence the classification has, stated from the demand side: a file the walk
        # declines is a file the case demands no step for, so a guard written in one of those
        # placements runs nowhere and the job passes. Measured 2026-11-28 the two clauses are not
        # equally redundant: `demanded` re-runs the call the comparison above already made, so the
        # walk answering `[]` and `_unwired_guards([])` being `[]` for any implementation leave it
        # unable to redden on its own, while `seen_report` is the only place a `_unwired_guards`
        # that stopped reporting guards shows up once the commented-step control further up is
        # removed - with that control deleted and the helper made to return `[]`, this pair is the
        # sole failure. So "kept as the consequence, not claimed as a detector" is the rule for
        # `demanded` only, and the seen driver is the contrast that makes the statement mean
        # something: the same one-step job does report a file the walk classifies as a guard. Both
        # widenings were measured the same day: widening the walk to every statement body reddens the
        # check above naming six of the seven shapes, and widening it to `match`-case bodies alone
        # reddens it naming the seventh - a generic widening misses a `match` because a `case` clause
        # is not an `ast.stmt`, which is why the `match` fixture is held even though the broad
        # mutation did not trip it.
        missed_guard = "tests/test_try_finally_driver.py"
        one_step_job = _workflow_run_commands(
            "jobs:\n  g:\n    steps:\n      - name: other guards\n        run: |\n"
            "          .venv/bin/python tests/test_something_else.py\n")
        demanded = _tracked_guard_paths([missed_guard], shape_root)
        seen_report = _unwired_guards(_tracked_guard_paths(["tests/test_driver.py"], shape_root),
                                      one_step_job)
        if demanded or seen_report != ["tests/test_driver.py"]:
            raise AssertionError(
                f"the case answered {demanded} as the guards needing a step for {missed_guard}, whose "
                "driver the walk declines (expected nothing - that is the silent half), and "
                f"{seen_report!r} as the unrun guards for the equivalent module-level driver (expected "
                "that file, which is the only reason the pair says anything). A missed driver that "
                "demanded a step, or a seen driver that did not, means the classification no longer "
                "decides what the job runs")
        # The other branch the classifier promises - a tracked `.py` it cannot read fails loudly
        # rather than being skipped. A macOS `._*.py` sidecar committed by accident is the realistic
        # case: it is a binary resource fork, so parsing it raises, and the file is `.py`-named and
        # would otherwise be skipped as a non-guard with no step demanded for it.
        (shape_root / "tests" / "._test_driver.py").write_bytes(
            b"\x00\x05\x16\x07MacOS RESOURCE FORK\x00\x00\x00\x01")
        sidecar_report = ""
        try:
            _tracked_guard_paths(["tests/._test_driver.py"], shape_root)
            sidecar_report = "it returned without raising"
        except AssertionError as exc:
            sidecar_report = str(exc)
        if "._test_driver.py" not in sidecar_report:
            raise AssertionError(
                f"the classifier did not name the file it could not parse ({sidecar_report}). A "
                f"tracked file this check cannot read is a file whose coverage is unknown, so it has "
                f"to fail here and say which file: skipping it is how a guard disappears from the job "
                f"without anyone being told")
        # The same failure message reached through an ordinary filename. Both fixtures land in the
        # one `except (OSError, SyntaxError, ValueError)` clause of `_tracked_guard_paths`: the
        # sidecar above is UTF-8-decodable, so its null bytes stop `ast.parse` exactly as this
        # half-committed `def (` does, and neither fixture tests the decoder. What this fixture adds
        # is the name. A classifier that special-cased the dotted `._` shape to raise while skipping
        # an unreadable `test_*.py` - the hack this clause exists to refuse - passes the sidecar
        # control and reddens here. The clause's `OSError` arm, a file that cannot be read at all,
        # is still exercised by neither fixture.
        (shape_root / "tests" / "test_half_committed.py").write_text("def (\n", encoding="utf-8")
        broken_report = ""
        try:
            _tracked_guard_paths(["tests/test_half_committed.py"], shape_root)
            broken_report = "it returned without raising"
        except AssertionError as exc:
            broken_report = str(exc)
        if "test_half_committed.py" not in broken_report:
            raise AssertionError(
                f"the classifier did not name the decodable file whose source does not parse "
                f"({broken_report}). `def (` is the shape of a guard saved mid-edit: it is `.py`-"
                f"named, readable, and unclassifiable, so skipping it - or letting a name-prefix "
                f"exception decide what gets read - is how a guard disappears from the job while "
                f"the check still reports green")
    git = shutil.which("git")
    if git is None:
        raise AssertionError("git is not on PATH, so the tracked guard list cannot be read")
    listing = _subprocess_run([git, "ls-files", "-z", "--", "tests"], "the tracked guard listing")
    if listing.returncode != 0:
        raise AssertionError(
            f"`git ls-files -- tests` failed ({listing.returncode}): {listing.stderr.strip()[:400]}")
    guards = _tracked_guard_paths(sorted(p for p in listing.stdout.split("\0") if p))
    if len(guards) < 2:
        raise AssertionError(
            f"only {len(guards)} tracked guard(s) under tests/ ({guards}); the repo's verification "
            f"is these scripts, so a listing this short means the check has nothing to verify")
    unwired = _unwired_guards(guards, commands)
    if unwired:
        raise AssertionError(
            f"{len(unwired)} tracked guard(s) the job never runs: {unwired}. Each is a standalone "
            f"script with its own tally and a filename `pytest` collects nothing from, so an "
            f"unwired guard is verification nobody runs - give each its own step "
            f"(`docs/decisions.md`, decision 7)")


def case_uv_export_child_names_its_own_uv_inputs() -> None:
    """The `uv export` child is the parent environment minus the `UV_*` namespace plus this run's
    cache dir, and that subtraction is the property - not an accident of what happened to be set.

    `utils.llm_settings` runs `load_dotenv()` at import, so a name in the developer's untracked `.env`
    or in the shell that started this guard is in `os.environ` before the first case runs, and uv reads
    its whole configuration out of that namespace. One such name is enough to change what this file
    compares: measured 2026-12-01 at uv 0.8.11, `UV_PROJECT` pointing elsewhere makes
    `uv export --frozen` fail with "Unable to find lockfile", so the guard reports a resolution problem
    in this repo that the ambient name caused. The fixture carries a live name, a mechanical one and a
    stale cache dir, so an implementation that copies everything, or that filters and forgets to set the
    cache dir, reddens here rather than quietly exporting a different closure."""
    parent = {
        "PATH": "/usr/bin",
        "HOME": "/home/operator",
        "SSL_CERT_FILE": "/etc/ssl/certs/ca-certificates.crt",
        "UV_PROJECT": "/home/operator/another-book",
        "UV_NO_DEV": "1",
        "UV_CACHE_DIR": "/stale/cache",
    }
    with tempfile.TemporaryDirectory() as tmp:
        env = _uv_child_env(tmp, parent)
        expected = {
            "PATH": "/usr/bin",
            "HOME": "/home/operator",
            "SSL_CERT_FILE": "/etc/ssl/certs/ca-certificates.crt",
            "UV_CACHE_DIR": tmp,
        }
        if env != expected:
            raise AssertionError(
                f"the export child is not the parent minus `UV_*` plus this run's cache dir: {env}. A "
                "name kept from the parent decides what uv writes out, and a name dropped by mistake "
                "(PATH, HOME, the SSL certificate file) fails the child for a reason that has nothing "
                "to do with the lock")

        live = _uv_child_env(tmp)
        stray = sorted(k for k in live if k.startswith("UV_"))
        if stray != ["UV_CACHE_DIR"]:
            raise AssertionError(
                f"the shipped call path leaves {stray} for uv to read from the environment this guard "
                "started in. `utils.llm_settings` loads `.env` at import, so any of those names is an "
                "input to the closure being compared against requirements.txt")
        if live.get("PATH") != os.environ.get("PATH") or live.get("HOME") != os.environ.get("HOME"):
            raise AssertionError(
                "the shipped call dropped a name uv still needs (PATH for its helpers, HOME for its "
                "system config) on the way to filtering `UV_*`: the fix is a subtraction, not a "
                "replacement")


CASES = [
    ("uv.lock and requirements.txt describe the same runtime set at the same versions", case_lock_and_install_file_agree),
    ("no torch / vllm / vllm-omni in the app environment", case_serving_stack_stays_out_of_the_app_env),
    ("Dockerfile pins its Python patch and its uv, and installs the exported file", case_image_pins_its_python_patch),
    ("the textract conflicts are declared, not hidden", case_textract_overrides_are_still_declared),
    ("the manifest's pins are the versions the lock holds", case_manifest_pins_match_the_lock),
    ("the serving pairing has one home and the README copy matches it", case_serving_pairing_has_one_home),
    ("every import of a repo module names something that module binds", case_repo_imports_resolve),
    ("the job that runs the guards builds from the lock and asserts the lock is current",
     case_ci_builds_from_the_lock_and_asserts_it_is_current),
    ("the uv export child names its own uv inputs",
     case_uv_export_child_names_its_own_uv_inputs),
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
        raise SystemExit(1)
    print("All app dependency lock cases passed.")


if __name__ == "__main__":
    main()
