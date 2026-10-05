#!/usr/bin/env bash
#
# Audiobook Creator - Qwen3-TTS vLLM-omni serve wrapper (entrypoint)
# Copyright (C) 2025 Prakhar Sharma
# Licensed under the GNU General Public License v3.0 or later.
#
# Thin entrypoint around scripts/serve_qwen3_tts.py. The Python helper reads
# your .env, overlays the GPU/concurrency knobs onto the chosen deploy profile
# in tts_configs/, and execs `vllm serve ... --omni`.
#
# The pipeline runs one Qwen3-TTS model at a time, so start the server for the
# step you are on, then stop it before starting the next:
#
#   ./scripts/serve_qwen3_tts.sh voicedesign   # Step 3.6: reference clip generation
#   ./scripts/serve_qwen3_tts.sh base          # Step 4: audiobook generation (voice cloning)
#
set -euo pipefail

ROLE="${1:-}"

if [[ "$ROLE" != "voicedesign" && "$ROLE" != "base" ]]; then
    echo "Usage: $0 <voicedesign|base>" >&2
    echo "  voicedesign  Qwen3-TTS VoiceDesign server (reference clips, Step 3.6)" >&2
    echo "  base         Qwen3-TTS Base server (voice cloning, Step 4)" >&2
    exit 1
fi

# Resolve repo root from this script's location so it works from any cwd.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-python}"

cd "$REPO_ROOT"
exec "$PYTHON_BIN" scripts/serve_qwen3_tts.py "$ROLE"
