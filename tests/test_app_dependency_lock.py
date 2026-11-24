"""
Offline guard for the shipped app environment: the lock, its export, and the image that
installs them. No GPU, no LLM call, no network, no installer - it reads the four tracked
files the build is made of (pyproject.toml, uv.lock, requirements.txt, Dockerfile) and
asserts they still describe the same environment.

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
     closure check `--no-deps` skipped.
  2. The serving stack stays out           - no torch, vllm or vllm-omni in the app
     environment, named either in the manifest or in the install file, which is what
     keeps the lock portable across GPUs (decision 2).
  3. The image pins what it builds with    - FROM carries a full X.Y.Z and the uv layer
     carries a full version, so neither the interpreter nor the tool that reads the lock
     moves under the lock, and the image really installs the exported file with
     `--no-deps`.
  4. The unsatisfiable pair stays declared - the three overrides that let the image
     install newer libraries than textract allows are still in the manifest, so a
     future resolver run cannot quietly move six, argcomplete or docx2txt under it.
  5. The manifest still describes the lock - every pin the manifest declares is the
     version the lock holds, because `uv export --frozen` reads the lock as it is and
     never notices a manifest that drifted from it (measured: declaring click==99.0.0
     over a lock holding 8.4.1 exports 8.4.1 and exits 0). Cases 1-4 check the lock
     against the file built from it; this is the only one that reads the manifest.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import subprocess
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = REPO_ROOT / "pyproject.toml"
LOCK = REPO_ROOT / "uv.lock"
REQUIREMENTS = REPO_ROOT / "requirements.txt"
DOCKERFILE = REPO_ROOT / "Dockerfile"

PROJECT_NAME = "audiobook-creator"
DEV_EXTRA = "dev"
SERVING_STACK = ("torch", "torchvision", "torchaudio", "vllm", "vllm-omni")
# The pair the shipped image has installed against textract's narrower caps since
# 0b0b558 (2025-11-15); the override is what records that reality in the lock.
TEXTRACT_OVERRIDES = ("six", "argcomplete", "docx2txt")


def _normalized(name: str) -> str:
    return name.lower().replace("_", "-")


def _requirements_entries() -> dict[str, str]:
    """Pinned name -> version from the file the image installs from."""
    entries: dict[str, str] = {}
    for raw in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if "==" not in line:
            continue
        name, version = line.split("==", 1)
        version = version.split(";", 1)[0].strip()
        entries[_normalized(name)] = version
    return entries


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
    args += [f"--extra", DEV_EXTRA] if include_dev else ["--no-dev"]
    # uv insists on touching its cache dir even for a --frozen read of the lock, and a
    # read-only or shared cache (a sandbox, CI with a mounted cache) must not decide
    # whether the closure can be checked.
    env = {**os.environ, "UV_CACHE_DIR": tempfile.mkdtemp(prefix="audiobook-uv-cache-")}
    proc = subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True,
                          timeout=300, env=env)
    if proc.returncode != 0:
        raise AssertionError(
            f"`{' '.join(args)}` failed ({proc.returncode}): {proc.stderr.strip()[:400] or 'no stderr'}"
        )
    entries: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" not in line:
            continue
        name, version = line.split("==", 1)
        entries[_normalized(name)] = version.split(";", 1)[0].strip()
    return entries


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


def _bare_name(requirement: str) -> str:
    """Project name of a PEP 508 requirement string, as the manifest declares them:
    `torch==2.9.0`, `uvicorn[standard]>=0.30; sys_platform == "linux"` -> `torch`,
    `uvicorn-standard`-free `uvicorn`. Matching a whole requirement string against a
    bare package name never matches, which is what made the manifest half of the
    serving-stack check pass while the manifest named the GPU stack."""
    head = re.split(r"[<>=!~;\[\s]", requirement.strip(), 1)[0]
    return _normalized(head)


def _declared_requirements(manifest: dict) -> dict[str, str]:
    """Every requirement the manifest declares, in every section that ships or gets
    installed - the runtime dependencies and every extra - keyed by bare name."""
    project = manifest.get("project", {})
    rows: list[str] = list(project.get("dependencies", []))
    for group in project.get("optional-dependencies", {}).values():
        rows.extend(group)
    out: dict[str, str] = {}
    for row in rows:
        text = str(row)
        out[_bare_name(text)] = text.partition("==")[2].split(";", 1)[0].strip()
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


def _build_toolchain_problems(dockerfile: str) -> list[str]:
    """The image is reproducible only if the tools that build it are pinned too: an unpinned
    `pip install uv` takes whatever is newest the day the image is rebuilt, and uv is the
    package that reads the lock and wrote the export the image installs."""
    problems: list[str] = []
    uv_lines = [line for line in dockerfile.splitlines()
                if re.match(r"^RUN\b", line) and re.search(r"\bpip install\b[^\n]*\buv\b", line)]
    if not uv_lines:
        problems.append("no RUN line installs uv, so the pinned lock is installed by nothing")
    elif not any(re.search(r"\buv==\d+\.\d+\.\d+\b", line) for line in uv_lines):
        problems.append("`pip install uv` is unpinned: the image's uv moves whenever the base "
                        "layer is rebuilt, and uv is what reads the lock and wrote requirements.txt")
    return problems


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


def case_image_pins_its_python_patch() -> None:
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    base = re.search(r"(?m)^FROM\s+python:([^\s]+)", dockerfile)
    if base is None:
        raise AssertionError("Dockerfile has no `FROM python:...` line to read a pin from")
    tag = base.group(1)
    if not re.fullmatch(r"3\.12\.\d+(-slim)?", tag):
        raise AssertionError(
            f"Dockerfile base is `python:{tag}`: a moving minor tag (`3.12-slim`) means the "
            f"interpreter - and with it every CPython security fix - changes whenever the "
            f"base image is rebuilt, so the lock alone does not reproduce the build"
        )
    stripped = _image_install_problems("FROM python:3.12.16-slim\nRUN apt-get update\n")
    if len(stripped) != 2:
        raise AssertionError(
            f"an image that neither copies nor installs the closure must be reported twice, got "
            f"{stripped}: the install check has stopped looking"
        )
    unpinned = _build_toolchain_problems("FROM python:3.12.16-slim\nRUN pip install uv\n")
    if unpinned != ["`pip install uv` is unpinned: the image's uv moves whenever the base "
                    "layer is rebuilt, and uv is what reads the lock and wrote requirements.txt"]:
        raise AssertionError(
            f"`RUN pip install uv` without a version must be reported, got {unpinned}: the "
            f"toolchain check has stopped looking"
        )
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
    declared = _declared_requirements(tomllib.loads(PYPROJECT.read_text(encoding="utf-8")))
    synthetic = _manifest_lock_mismatches(
        {"click": "99.0.0", "six": "1.17.0"}, {"click": "8.4.1", "six": "1.17.0"}
    )
    if synthetic != ["click: the manifest pins 99.0.0, uv.lock holds 8.4.1"]:
        raise AssertionError(
            f"the manifest-versus-lock comparison is not comparing versions: {synthetic}"
        )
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
    overrides = {_normalized(str(r).split("[", 1)[0].split(">=", 1)[0].split("==", 1)[0])
                 for r in manifest.get("tool", {}).get("uv", {}).get("override-dependencies", [])}
    missing = [name for name in TEXTRACT_OVERRIDES if name not in overrides]
    if missing:
        raise AssertionError(
            f"the textract pin conflicts are no longer overridden for {missing}: the "
            f"resolver now refuses the set the image has installed since 2025-11-15, so a "
            f"`uv lock` will quietly move six / argcomplete / docx2txt to versions older "
            f"than the ones every other package in this image already runs on"
        )


CASES = [
    ("uv.lock and requirements.txt describe the same runtime set at the same versions", case_lock_and_install_file_agree),
    ("no torch / vllm / vllm-omni in the app environment", case_serving_stack_stays_out_of_the_app_env),
    ("Dockerfile pins its Python patch and its uv, and installs the exported file", case_image_pins_its_python_patch),
    ("the textract conflicts are declared, not hidden", case_textract_overrides_are_still_declared),
    ("the manifest's pins are the versions the lock holds", case_manifest_pins_match_the_lock),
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
