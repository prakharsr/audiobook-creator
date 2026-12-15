"""
Audiobook Creator - Qwen3-TTS vLLM-omni serve wrapper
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

Launch a Qwen3-TTS vLLM-omni server for one pipeline role, with the deploy
config tuned from .env.

Usage:
    python scripts/serve_qwen3_tts.py voicedesign   # reference-clip generation (Step 3.6)
    python scripts/serve_qwen3_tts.py base          # audiobook generation with voice cloning (Step 4)

The pipeline runs one Qwen3-TTS model at a time, so each role's server owns the
whole GPU while it runs. This wrapper takes a readable base profile YAML from
tts_configs/, overlays the per-deployment knobs you set in .env (GPU memory
utilization, talker concurrency, device), writes the effective config to
tts_configs/.generated/<role>.yaml, and execs `vllm serve ... --omni`.

The YAML is edited via a PyYAML round-trip (not text substitution) so
indentation, quoting, and value types cannot be silently corrupted. Any knob
left unset in .env keeps the base profile's value.

The vllm / vllm-omni pairing to install on the serving box is recorded once, in
SERVING_STACK_PINS below, and quoted by the README install block; the offline
guard tests/test_app_dependency_lock.py keeps the three in step.
"""

import os
import sys
from pathlib import Path
from urllib.parse import urlparse

import yaml
from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parent.parent
GENERATED_DIR = REPO_ROOT / "tts_configs" / ".generated"
# Single-GPU is the default (owner decision 2026-12-15, from Reddit release feedback:
# most users have one consumer GPU, and the dual-GPU profile fails to start on a
# one-GPU machine). Two-GPU users select qwen3_tts_dual_gpu.yaml with
# QWEN3_TTS_DEPLOY_PROFILE for the higher concurrency.
DEFAULT_PROFILE = "tts_configs/qwen3_tts_single_gpu.yaml"

# The serving-stack pairing this repo tells an operator to install, and its one tracked home.
# Neither name is a dependency of the app: the image installs neither of them, which is what keeps
# the app lock portable across GPUs (case 2 of tests/test_app_dependency_lock.py). This is the
# install matrix for the box that SERVES the TTS, and the two names have to be moved together
# because nothing downstream holds them together: vllm-omni declares no vllm requirement of its own
# (read 2026-11-27 from the upstream clone at 224152566, the commit this box source-builds - its
# setup.py loads dynamic dependencies from requirements/<device>.txt and no such file names vllm;
# the published 0.34.0 wheel's METADATA was not fetched here), so installing one alone pulls
# whatever core is newest, and upstream's own install pages at that clone name two different cores.
# Equal numbers are this repo's convention to follow, not a constraint an installer enforces, and a
# half-bump boots the two stages on runners that disagree. That guard reads this constant, requires
# it to hold an exact pin for both names, forbids a hardcoded serving version anywhere else in this
# file, and requires the README install block to name exactly these pins; the usage text and the
# install hint below are built from it so neither can go stale on its own. What a box actually has
# installed is that environment's own package metadata, never this constant.
SERVING_STACK_PINS = {"vllm": "0.34.0", "vllm-omni": "0.34.0"}
SERVING_STACK_INSTALL = "pip install " + " ".join(
    f'"{name}=={pin}"' for name, pin in SERVING_STACK_PINS.items())

# Per-role defaults, derived from the same .env keys the app already uses to
# call these servers (utils/check_if_audio_generator_api_is_up.py) so the server
# and the client agree on model name and port without duplicating config.
ROLES = {
    "voicedesign": {
        "model_env": "QWEN3_TTS_VOICE_DESIGN_MODEL_NAME",
        "model_default": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "url_env": "QWEN3_TTS_VOICE_DESIGN_BASE_URL",
        "port_default": 8091,
    },
    "base": {
        "model_env": "QWEN3_TTS_CLONE_MODEL_NAME",
        "model_default": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "url_env": "QWEN3_TTS_CLONE_BASE_URL",
        "port_default": 8092,
    },
}


def _fail(message):
    print(f"[serve_qwen3_tts] ERROR: {message}", file=sys.stderr)
    sys.exit(1)


def _env_float(name):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        _fail(f"{name} must be a number, got {raw!r}")


def _env_int(name):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        _fail(f"{name} must be an integer, got {raw!r}")


def _resolve_port(role):
    raw_url = os.environ.get(ROLES[role]["url_env"], "").strip()
    if not raw_url:
        return ROLES[role]["port_default"]
    port = urlparse(raw_url).port
    return port if port is not None else ROLES[role]["port_default"]


def _resolve_profile_path():
    profile = os.environ.get("QWEN3_TTS_DEPLOY_PROFILE", "").strip() or DEFAULT_PROFILE
    path = Path(profile)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.is_file():
        _fail(f"deploy profile not found: {path} (set QWEN3_TTS_DEPLOY_PROFILE)")
    return path


def _stage(config, stage_id):
    for stage in config.get("stages", []):
        if stage.get("stage_id") == stage_id:
            return stage
    return None


def _apply_overrides(config):
    """Overlay .env knobs onto the loaded profile in place. Unset knobs are no-ops."""
    util_stage0 = _env_float("QWEN3_TTS_GPU_MEMORY_UTIL_STAGE0")
    util_stage1 = _env_float("QWEN3_TTS_GPU_MEMORY_UTIL_STAGE1")
    # Per-stage concurrency. Stage 0 (Talker) MUST stay at or below its KV
    # concurrency -- vLLM's "Maximum concurrency for <max_model_len> tokens" line
    # at boot -- or the engine preempts, which is wasted scheduler churn; upstream
    # fixed the talker's preempt-resume crash in v0.28, so from there on preemption
    # is harmless rather than fatal -- but that was observed on an earlier pairing
    # and never at the one recorded above, so at this pairing it is upstream's
    # history, not something this repo has booted. Stage 1 (Code2Wav) is tuned
    # independently. The deprecated combined
    # QWEN3_TTS_MAX_NUM_SEQS still sets both stages for older .env files, but a
    # per-stage knob takes precedence over it for its stage.
    seqs_stage0 = _env_int("QWEN3_TTS_MAX_NUM_SEQS_STAGE0")
    seqs_stage1 = _env_int("QWEN3_TTS_MAX_NUM_SEQS_STAGE1")
    seqs_combined = _env_int("QWEN3_TTS_MAX_NUM_SEQS")
    if seqs_combined is not None:
        print(
            "[serve_qwen3_tts] WARNING: QWEN3_TTS_MAX_NUM_SEQS is deprecated and sets "
            "both stages. Prefer QWEN3_TTS_MAX_NUM_SEQS_STAGE0 / _STAGE1 (each takes "
            "precedence over the combined value for its stage).",
            file=sys.stderr,
        )
    if seqs_stage0 is None:
        seqs_stage0 = seqs_combined
    if seqs_stage1 is None:
        seqs_stage1 = seqs_combined
    device = os.environ.get("QWEN3_TTS_DEVICE", "").strip()

    stage0 = _stage(config, 0)
    stage1 = _stage(config, 1)
    if stage0 is None or stage1 is None:
        _fail("profile must define stages with stage_id 0 and 1")

    if util_stage0 is not None:
        stage0["gpu_memory_utilization"] = util_stage0
    if util_stage1 is not None:
        stage1["gpu_memory_utilization"] = util_stage1
    if seqs_stage0 is not None:
        stage0["max_num_seqs"] = seqs_stage0
    if seqs_stage1 is not None:
        stage1["max_num_seqs"] = seqs_stage1
    if device:
        # Applies to all stages -- only meaningful for single-GPU profiles.
        for stage in config["stages"]:
            stage["devices"] = device

    return config


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ROLES:
        _fail(f"usage: serve_qwen3_tts.py <{'|'.join(ROLES)}> "
              f"(serving environment: {SERVING_STACK_INSTALL})")

    role = sys.argv[1]
    role_cfg = ROLES[role]

    model = os.environ.get(role_cfg["model_env"], "").strip() or role_cfg["model_default"]
    port = _resolve_port(role)
    profile_path = _resolve_profile_path()

    with open(profile_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config = _apply_overrides(config)

    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    effective_path = GENERATED_DIR / f"{role}.yaml"
    with open(effective_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    stage0 = _stage(config, 0)
    stage1 = _stage(config, 1)
    print(f"[serve_qwen3_tts] role={role} model={model} port={port}", file=sys.stderr)
    print(f"[serve_qwen3_tts] base profile: {profile_path}", file=sys.stderr)
    print(f"[serve_qwen3_tts] effective config: {effective_path}", file=sys.stderr)
    print(
        f"[serve_qwen3_tts] stage0 gpu_mem={stage0['gpu_memory_utilization']} "
        f"max_num_seqs={stage0['max_num_seqs']} devices={stage0['devices']} | "
        f"stage1 gpu_mem={stage1['gpu_memory_utilization']} "
        f"max_num_seqs={stage1['max_num_seqs']} devices={stage1['devices']}",
        file=sys.stderr,
    )

    # VoiceDesign/CustomVoice instructions are hard-rejected by the server above this
    # length (vLLM-omni default 500). We raise it to give the voice-design LLM headroom
    # over its ~400-char typical output; the same env var bounds the prompt and the
    # client-side guard in utils/voice_design_generation.py and reference_clip_generation.py
    # so all three agree.
    max_instruction_chars = _env_int("QWEN3_TTS_MAX_INSTRUCTION_CHARS") or 1000
    argv = ["vllm", "serve", model, "--omni", "--port", str(port),
            "--deploy-config", str(effective_path),
            "--tts-max-instructions-length", str(max_instruction_chars)]
    print(f"[serve_qwen3_tts] exec: {' '.join(argv)}", file=sys.stderr)

    try:
        os.execvp("vllm", argv)
    except FileNotFoundError:
        _fail(f"`vllm` executable not found on PATH. Install the serving stack: "
              f"{SERVING_STACK_INSTALL}")


if __name__ == "__main__":
    main()
