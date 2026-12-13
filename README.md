# Audiobook Creator

## Overview

Audiobook Creator is an open-source project that converts books in various text formats (EPUB, PDF, TXT, etc.) into fully voiced audiobooks with per-character voice attribution. It uses LLMs for character identification, emotion tagging, and voice design, and supports three TTS engines: [Kokoro TTS](https://huggingface.co/hexgrad/Kokoro-82M), [Orpheus-TTS](https://github.com/canopyai/Orpheus-TTS), and [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (with voice cloning and voice design). Async parallel processing is used throughout for faster generation. The project is licensed under the GNU General Public License v3.0 (GPL-3.0).

Sample multi voice audio for a short story generated using *Orpheus TTS* (with added emotions and better sounding audio) : https://audio.com/prakhar-sharma/audio/sample-orpheus-multi-voice-audiobook-orpheus

Sample multi voice audio for a short story generated using *Kokoro TTS* : https://audio.com/prakhar-sharma/audio/generated-sample-multi-voice-audiobook-kokoro

Sample multi voice audio for a short story generated using *Qwen3 TTS* : https://audio.com/prakhar-sharma/audio/generated-sample-multi-voice-audiobook-qwen3-tts

Watch the demo video:

[![Watch the demo video](https://img.youtube.com/vi/E5lUQoBjquo/maxresdefault.jpg)](https://www.youtube.com/watch?v=E5lUQoBjquo)

<details>
<summary>The project consists of the following components:</summary>

1. **Text Cleaning and Formatting (`book_to_txt.py`)**:
   - Extracts and cleans text from a book file (e.g., `book.epub`).
   - Normalizes special characters, fixes line breaks, and corrects formatting issues such as unterminated quotes or incomplete lines.
   - Outputs the cleaned text to `converted_book.txt`.

2. **Character Identification and Metadata Generation (`identify_characters_and_output_book_to_jsonl.py`)**:
   - Step 1: Identifies unique characters and their age, gender, personality traits, speaking style, and a sample dialogue line in the text using an LLM via an OpenAI-compatible API.
   - Step 2: Attributes the speakers identified in each line of text using the characters identified in step 1 using an LLM via an OpenAI-compatible API.
   - Outputs two files:
     - `speaker_attributed_book.jsonl`: Each line of text annotated with the identified speaker.
     - `character_gender_map.json`: Metadata about characters, including name, age, gender, gender score, and (when generated in step 3) a voice design instruction for Qwen3-TTS.

3. **Emotion Tags Enhancement (`add_emotion_tags.py`)** *(optional, Orpheus-only)*:
   - Adds emotion tags (e.g., `<laugh>`, `<sigh>`, `<gasp>` etc.) to enhance narration expressiveness.
   - Processes `converted_book.txt` and outputs enhanced text to `tag_added_lines_chunks.txt`.
   - Requires Orpheus TTS engine for emotion tag support.

4. **Voice Design Generation (`generate_voice_designs.py`)** *(optional, Qwen3-TTS only)*:
   - Uses an LLM to analyze each character's metadata and generate a detailed voice design instruction describing physical vocal properties (pitch, breathiness, resonance, texture, etc.).
   - Designs are generated sequentially so each new voice is differentiated from previously generated voices of the same gender.
   - Writes a `voice_design_instruction` field into `character_gender_map.json` for each character.

5. **Reference Clip Generation (`generate_reference_clips.py`)** *(optional, Qwen3-TTS voice cloning)*:
   - Uses the Qwen3-TTS VoiceDesign model to synthesize a short reference audio clip per character from their voice design instruction and a sample dialogue line.
   - Calls the VoiceDesign HTTP server (started via `./scripts/serve_qwen3_tts.sh voicedesign`) to synthesize clips.
   - Writes WAV files to `reference_clips/` plus a `reference_clips/mapping.json` linking each character to their clip path and transcript. When this step has run, audiobook generation automatically switches from VoiceDesign to the Qwen3-TTS Base model and clones each character's voice.

6. **Audiobook Generation (`generate_audiobook.py`)**:
   - Converts the cleaned text (`converted_book.txt`) or speaker-attributed text (`speaker_attributed_book.jsonl`) into an audiobook using advanced TTS models.
   - **Multi-Engine Support**: Compatible with Kokoro TTS ([Hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)), Orpheus TTS ([Orpheus-TTS](https://github.com/canopyai/Orpheus-TTS)), and Qwen3-TTS ([Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)) with engine-specific voice mapping. Qwen3-TTS runs via the vllm-omni HTTP server using the new `vllm serve ... --omni` API.
   - Offers two narration modes:
     - **Single-Voice**: Uses a single voice for narration and another voice for dialogues for the entire book.
     - **Multi-Voice**: Assigns different voices to characters based on their gender scores (Kokoro/Orpheus) or by cloning their reference clips / applying their voice design instructions (Qwen3-TTS).
   - **Audio Quality Check**: Optional post-generation validation detects garbled/corrupted audio (silence, clipping, repetition, stretching, monotonic pitch, duration outliers) and automatically regenerates failing lines.
   - Saves the audiobook in the selected output format to `generated_audiobooks/audiobook.{output_format}`.
</details>

## Key Features

- **Advanced TTS Engine Support**: Seamlessly switch between Kokoro, Orpheus, and Qwen3-TTS engines via environment configuration. Qwen3-TTS supports both VoiceDesign (natural language voice descriptions) and voice cloning (Base model with reference audio clips).
- **Qwen3-TTS Voice Cloning Pipeline**: LLM-generated voice design instructions per character, automatic reference clip generation, and voice cloning during audiobook synthesis for consistent per-character voices.
- **Qwen3-TTS Inference**: Runs via the vllm-omni `vllm serve ... --omni` HTTP server with batch concurrency support. The app calls the server over HTTP, so no GPU is needed inside the app container.
- **Async Parallel Processing**: Optimized for concurrent request handling with significant performance improvements and faster audiobook generation.
- **Gradio UI App**: Create audiobooks easily with an easy to use, intuitive UI made with Gradio.
- **M4B Audiobook Creation**: Creates compatible audiobooks with covers, metadata, chapter timestamps etc. in M4B format.
- **Multi-Format Input Support**: Converts books from various formats (EPUB, PDF, etc.) into plain text.
- **Multi-Format Output Support**: Supports various output formats: AAC, M4A, MP3, WAV, OPUS, FLAC, PCM, M4B.
- **Docker Support**: Use pre-built docker images/ build using docker compose to save time and for a smooth user experience. 
- **Emotion Tags Addition**: Emotion tags which are supported in Orpheus TTS can be added to the book's text intelligently using an LLM to enhance character voice expression.
- **Character Identification**: Identifies characters and infers their attributes (gender, age) then attributes speakers to each line of text using LLMs.
- **Customizable Audiobook Narration**: Supports single-voice or multi-voice narration with narrator gender preference for enhanced listening experiences.
- **Progress Tracking**: Includes progress bars and execution time measurements for efficient monitoring.
- **Open Source**: Licensed under GPL v3.

## Sample Text and Audio

<details>
<summary>Expand</summary>

- `sample_book_and_audio/The Adventure of the Lost Treasure - Prakhar Sharma.epub`: A sample short story in epub format as a starting point.
- `sample_book_and_audio/The Adventure of the Lost Treasure - Prakhar Sharma.pdf`: A sample short story in pdf format as a starting point.
- `sample_book_and_audio/The Adventure of the Lost Treasure - Prakhar Sharma.txt`: A sample short story in txt format as a starting point.
- `sample_book_and_audio/converted_book.txt`: The cleaned output after text processing.
- `sample_book_and_audio/speaker_attributed_book.jsonl`: The generated speaker-attributed JSONL file.
- `sample_book_and_audio/character_gender_map.json`: The generated character metadata.
- `sample_book_and_audio/sample_orpheus_multi_voice_audiobook.m4b`: The generated sample multi-voice audiobook in M4B format with cover and chapters from the story and with added emotion tags, generated using Orpheus TTS.
- `sample_book_and_audio/sample_orpheus_multi_voice_audiobook.mp3`: The generated sample multi-voice MP3 audio file from the story, with added emotion tags, generated using Orpheus TTS.
- `sample_book_and_audio/sample_kokoro_multi_voice_audiobook.m4b`: The generated sample multi-voice audiobook in M4B format with cover and chapters from the story, generated using Kokoro TTS.
- `sample_book_and_audio/sample_kokoro_multi_voice_audio.mp3`: The generated sample multi-voice MP3 audio file from the story, generated using Kokoro TTS.
- `sample_book_and_audio/sample_kokoro_single_voice_audio.mp3`: The generated sample single-voice MP3 audio file from the story, generated using Kokoro TTS.
</details>

## Get Started

### Initial Setup
- Install [Docker](https://www.docker.com/products/docker-desktop/)
- Make sure host networking is enabled in your docker setup : https://docs.docker.com/engine/network/drivers/host/. Host networking is currently supported in Linux and in docker desktop. To use with [docker desktop, follow these steps](https://docs.docker.com/engine/network/drivers/host/#docker-desktop)
- Set up your LLM and expose an OpenAI-compatible endpoint (e.g., the recommended `Qwen4-35B-A3B` served by Strata, Basalt or llama.cpp — [LLM Model Recommendations](#llm-model-recommendations) routes by GPU). The shipped defaults (`NO_THINK_MODE=false`) send `enable_thinking` and a per-request reasoning level with every call, so pick a model that thinks; the levels and what each step runs at are in [LLM Model Recommendations](#llm-model-recommendations).
- **Set up TTS Engine**: Choose between Kokoro, Orpheus, or Qwen3-TTS models:

   ### Option 1: Kokoro TTS (Recommended for most users)

   <details>
   <summary>
   Expand to view
   </summary>

   Set up the Kokoro TTS model via [Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI). To get started, run the docker image using the following command:

   For CUDA based GPU inference (Apple Silicon GPUs currently not supported, use CPU based inference instead). `--workers` bounds the Kokoro server; `TTS_MAX_PARALLEL_REQUESTS_BATCH_SIZE` bounds how many requests this app sends at it — a client-side semaphore, default 1 in `utils/llm_settings.py:148`, taken at `generate_audiobook.py:450` and `generate_audiobook.py:778` — so raise the two together or the extra workers sit idle. Size that value with [this guide](#parallel-batch-inferencing-of-audio-for-faster-audio-generation) and `export` it before the `docker run` below, which substitutes it as `${TTS_MAX_PARALLEL_REQUESTS_BATCH_SIZE}`.

   ```bash
  docker run \
    --name kokoro_service \
    --restart always \
    --network host \
    --gpus all \
    ghcr.io/remsky/kokoro-fastapi-gpu:v0.2.1 \
    uvicorn api.src.main:app --host 0.0.0.0 --port 8880 --log-level debug \
    --workers ${TTS_MAX_PARALLEL_REQUESTS_BATCH_SIZE}
   ```

   For CPU based inference. In this case you can keep number of workers as 1 as only mostly GPU based inferencing benefits from parallel workers and batch requests.

   ```bash
  docker run \
    --name kokoro_service \
    --restart always \
    --network host \
    ghcr.io/remsky/kokoro-fastapi-cpu:v0.2.1 \
    uvicorn api.src.main:app --host 0.0.0.0 --port 8880 --log-level debug \
    --workers 1
   ```

   The tag is a deliberate pin, not the newest image: the registry still serves `v0.2.1` for both images, and both repositories now go up to `v0.10.0` (read from `ghcr.io` on 2026-11-27; an earlier reading of the same repository gave `v0.9.2` for the GPU image, which was a truncated registry read and not a newer release). Nothing in this repository reads or pins the Kokoro server's version, so those newer tags are untested with this app.

   </details>

   ### Option 2: Orpheus TTS (High-Quality and More Expressive Audio and Support for Emotion Tags)

   <details>
   <summary>
   Expand to view
   </summary>

   Experience premium audio quality with the Orpheus TTS FastAPI server featuring vLLM backend and bfloat16/ float16/ float32 precision. Set up Orpheus TTS using my dedicated [Orpheus TTS FastAPI](https://github.com/prakharsr/Orpheus-TTS-FastAPI) repository.

   **IMPORTANT:** Choose only highest possible precision (bf16/ fp16/ fp32) and this vLLM based FastAPI server as I noticed that using quantized versions of Orpheus or even using float16 GGUF with llama.cpp gave me audio quality issues and artifacts (repeated lines in audio/ extended audio with no spoken text but weird noises/ audio hallucinations/ infinite audio looping/ some other issues). The linked repository for FastAPI server also has some additional improvements to fix such issues by detecting decoding errors, infinite audio loops and having a retry mechanism which tries to fix these audio issues automatically. 

   **Setup Instructions:**
   Please follow the complete setup instructions from the [Orpheus TTS FastAPI repository](https://github.com/prakharsr/Orpheus-TTS-FastAPI) as it contains all the necessary configuration details, installation steps, and optimization guides.

   </details>

   ### Option 3: Qwen3-TTS (Voice Cloning & Voice Design)

   <details>
   <summary>
   Expand to view
   </summary>

   [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) is a multilingual TTS model (Chinese, English, Japanese, Korean, German, French, Russian, Portuguese, Spanish, Italian) that supports voice cloning (reproduce a voice from a reference audio clip) and voice design (generate a voice from a natural language description). It runs via [vllm-omni](https://github.com/vllm-project/vllm-omni). Internally it uses a two-stage pipeline: a Talker (AR model producing codec tokens) followed by Code2Wav (decodes codec tokens to audio).

   #### Setup: Install vllm-omni

   Install the exact pinned versions below. They are the pairing this repo's deploy profiles and `scripts/serve_qwen3_tts.py` are written for, and both names have to be pinned together: published vllm-omni metadata declares no vllm core requirement, so installing one alone floats the other. **[boot-verified 2026-12-02]** — I booted this pairing, ran a full book end-to-end through the standard pipeline, listened to the result, and verified the character voices by ear; the stack's behavioural description beyond that run is upstream's history, not a verification I performed. Do not float the pins to latest without re-testing: v0.28 fixed the talker preempt-resume crash (f11b32a42) and rebased the talker sampling (dropped the default seed, added min_tokens):

   ```bash
   pip install "vllm==0.34.0"
   pip install "vllm-omni==0.34.0"
   ```

   #### Start the TTS Server(s)

   Use the bundled wrapper `scripts/serve_qwen3_tts.sh`, which reads your `.env`, overlays the GPU/concurrency tuning knobs onto a deploy profile in [`tts_configs/`](tts_configs/), writes the effective config to `tts_configs/.generated/`, and runs `vllm serve ... --omni` for you:

   ```bash
   # Reference-clip generation (Step 3.6)
   ./scripts/serve_qwen3_tts.sh voicedesign   # serves the VoiceDesign model, on 8091 unless .env says otherwise

   # Audiobook generation with voice cloning (Step 4)
   ./scripts/serve_qwen3_tts.sh base          # serves the Base model, on 8092 unless .env says otherwise
   ```

   Run it from the environment where vllm-omni is installed: the wrapper ends by replacing itself with `vllm serve`, so activate that virtualenv (or put its `bin/` on `PATH`) first. If you don't, it stops with `vllm executable not found on PATH` and a hint about reinstalling, which is not the cause.

   The server exposes the standard OpenAI-compatible `/v1/audio/speech` endpoint. The audiobook app calls it via HTTP and does not need to be on the same machine. The model name and port for each role come from the same `.env` keys the app uses to call them (`QWEN3_TTS_VOICE_DESIGN_*` / `QWEN3_TTS_CLONE_*`), so the server and client stay in sync.

   **Run one server at a time.** The pipeline is designed so only one model occupies the GPU at any moment — the text LLM is unloaded before the VoiceDesign server starts, and the VoiceDesign server is stopped before the Base server starts (the app's Step 3.5 / 3.6 / 4 instructions walk you through this). Because each server owns the whole GPU while it runs, the default profile pushes GPU utilization and concurrency higher than the conservative upstream defaults.

   **Deploy profiles** — six profiles ship in [`tts_configs/`](tts_configs/), one per machine shape. `QWEN3_TTS_DEPLOY_PROFILE` selects one by path; with that variable unset the wrapper takes `tts_configs/qwen3_tts_dual_gpu.yaml` (its `DEFAULT_PROFILE`), which assumes **two** GPUs — select `single_gpu` on purpose if you have one:

   | Profile | When to use | As shipped (stage 0 / stage 1) |
   |---|---|---|
   | `tts_configs/qwen3_tts_dual_gpu.yaml` *(the wrapper's default)* | Two GPUs: Talker on GPU 0, Code2Wav on GPU 1, high concurrency. | `devices` 0 / 1, `max_num_seqs` 64 / 10, `gpu_memory_utilization` 0.3 / 0.3 |
   | `tts_configs/qwen3_tts_single_gpu.yaml` | One consumer GPU (developed on a 16 GB RTX 5070 Ti). Both stages share GPU 0, so their memory fractions are additive. | `devices` 0 / 0, `max_num_seqs` 6 / 10, `gpu_memory_utilization` 0.4 / 0.45 |
   | `tts_configs/qwen3_tts_stock.yaml` | Conservative fallback; its header records a 1× H100 verification, and both stages sit on one device. | `devices` 0 / 0, `max_num_seqs` 64 / 64, `gpu_memory_utilization` 0.3 / 0.3 |
   | `tts_configs/qwen3_tts_dual_gpu_nostream.yaml` | Probe-only: it differs from `dual_gpu` in one key, `codec_streaming`, and the recorded audit (`docs/prerelease_productionize_implementation_handoff.md`, read at 0.34.0) is that no code reads that key out of deploy config — so it isolates nothing. | as `dual_gpu` |
   | `tts_configs/qwen3_tts_dual_gpu_piecewise.yaml` | Probe-only: stage 0 with `cudagraph_mode: PIECEWISE`, kept for the per-request-seed question. Slower stage-0 decode; not for a production clip run. | as `dual_gpu`, stage 0 PIECEWISE |
   | `tts_configs/qwen3_tts_dual_gpu_piecewise_nogpg.yaml` | Probe-only: the above with `code_predictor_prefix_graphs: false`, the single-variable cross-request test. | as `dual_gpu_piecewise` |

   The numbers in the last column are the values in those files today — every one of them is overridable from `.env` (below), which is the intended way to fit them to your card.

   **Tuning for your card** — override these in `.env` (all optional; blank keeps the profile value), then watch `nvidia-smi` and raise them until just before OOM:

   - `QWEN3_TTS_GPU_MEMORY_UTIL_STAGE0` / `QWEN3_TTS_GPU_MEMORY_UTIL_STAGE1` — per-stage GPU memory fraction. On a single GPU the two stages share the card, so keep their sum below ~0.85.
   - `QWEN3_TTS_MAX_NUM_SEQS_STAGE0` / `QWEN3_TTS_MAX_NUM_SEQS_STAGE1` — per-stage concurrency. Keep STAGE0 at or below the stage-0 KV concurrency vLLM prints at boot (`Maximum concurrency for 4096 tokens per request`); exceeding it makes the engine preempt, which is wasted scheduler churn (upstream fixed the talker's preempt-resume crash in v0.28, so preemption is harmless from there on — **[not-yet-booted]**: observed on an earlier pairing, never at the pins above). Higher means more request batching but more KV memory. (The old single `QWEN3_TTS_MAX_NUM_SEQS`, which set both stages, is deprecated but still honored.)
   - `QWEN3_TTS_DEVICE` — CUDA device index (single-GPU profiles only).

   </details>
<br/>

- Create a .env file from .env_sample and configure it with the correct values. Make sure you follow the instructions mentioned at the top of .env_sample to avoid errors.
   ```bash
   cp .env_sample .env
   ```
- After this, choose between the below options for the next step to run the audiobook creator app.

   **Pre-built Docker image.** A single universal image is published, multi-arch (linux/amd64 + linux/arm64) the way v2.0 was:

   | Image | Supports | Use when |
   |---|---|---|
   | `ghcr.io/prakharsr/audiobook_creator:v2.1` (universal, multi-arch) | Kokoro, Orpheus, Qwen3-TTS | You call TTS servers (Kokoro-FastAPI, Orpheus-TTS-FastAPI, or a vllm-omni HTTP server) over the network. No GPU needed inside this container. |

   **Quickest Start (docker run)**

   - Make sure your .env is configured correctly and your LLM and TTS engine (Kokoro/Orpheus/Qwen3-TTS) are running. In the same folder where .env is present, run:

      ```bash
      docker run \
         --name audiobook_creator \
         --restart always \
         --network host \
         --env-file .env \
         ghcr.io/prakharsr/audiobook_creator:v2.1
      ```

   - Navigate to http://localhost:7860 for the Gradio UI.

   <details>
   <summary>Quick Start (docker compose)</summary>

   - Clone the repository
      ```bash 
      git clone https://github.com/prakharsr/audiobook-creator.git

      cd audiobook-creator
      ```
   - Make sure your .env is configured correctly and your LLM is running
   - For Kokoro TTS, please refer to the instructions mentioned before in Option 1
   - For Orpheus TTS, please refer to the [Orpheus TTS FastAPI repository](https://github.com/prakharsr/Orpheus-TTS-FastAPI) for setup instructions as it provides the optimal implementation.
   - Copy the .env file into the audiobook-creator folder
   - Run using
      ```bash
      docker compose --env-file .env up --build
      ```
   - Navigate to http://localhost:7860 for the Gradio UI.

   This uses [`docker-compose.yaml`](docker-compose.yaml) + [`Dockerfile`](Dockerfile), which build the universal image (Kokoro, Orpheus, Qwen3-TTS). No GPU needed.
   </details>

   <details>
   <summary>Direct run (via uv)</summary>

   1. Clone the repository
      ```bash 
      git clone https://github.com/prakharsr/audiobook-creator.git

      cd audiobook-creator
      ```
   2. Make sure your .env is configured correctly and your LLM and TTS engine (Kokoro/Orpheus/Qwen3-TTS) are running
   3. Copy the .env file into the audiobook-creator folder
   4. Install uv 
      ```bash
      curl -LsSf https://astral.sh/uv/install.sh | sh
      ```
   5. Create a virtual environment with Python 3.12:
      ```bash
      uv venv --python 3.12
      ```
   5. Activate the virtual environment:
      ```bash
      source .venv/bin/activate
      ```
      On Windows: `.venv\Scripts\activate` instead.
   6. Install dependencies:
      ```bash
      uv pip install -r requirements.txt --no-deps
      ```
   7. Install [calibre](https://calibre-ebook.com/download) (Optional dependency, needed if you need better text decoding capabilities, wider compatibility and want to create M4B audiobook). Also make sure that calibre is present in your PATH. The Windows installer puts `ebook-convert` on the PATH automatically. For MacOS, do the following to add it to the PATH:
      ```bash
      deactivate
      echo 'export PATH="/Applications/calibre.app/Contents/MacOS:$PATH"' >> .venv/bin/activate
      source .venv/bin/activate
      ```
   8. Install [ffmpeg](https://www.ffmpeg.org/download.html) (Needed for audio output format conversion and if you want to create M4B audiobook). On Windows: `winget install --id Gyan.FFmpeg` or `choco install ffmpeg`.
   9. In the activated virtual environment, run `uvicorn app:app --host 0.0.0.0 --port 7860` to run the Gradio app. After the app has started, navigate to `http://127.0.0.1:7860` in the browser.
   </details>


### Qwen3-TTS Voice Cloning Pipeline

<details>
<summary>
Expand to view
</summary>

Qwen3-TTS supports a multi-step voice cloning pipeline that generates consistent, unique voices for each character in your audiobook. This is optional — without it, Qwen3-TTS falls back to VoiceDesign mode where voices are described via text instructions but may vary slightly between lines.

The pipeline has three steps that run **after** character identification:

#### Step 1: Generate Voice Design Instructions

Uses an LLM to analyze each character's metadata (gender, age, personality traits, speaking style, sample dialogue) and generate detailed voice design instructions that describe the character's voice using physical vocal properties (pitch, breathiness, resonance, texture, etc.).

```bash
python generate_voice_designs.py
```

This writes `voice_design_instruction` fields into `character_gender_map.json` for each character. Voice designs are generated sequentially so that each new design can differentiate from previously generated voices of the same gender.

**Requires:** `CHARACTER_IDENTIFICATION_LLM_*` or `VOICE_DESIGN_LLM_*` env vars configured and a running LLM server.

#### Step 2: Generate Reference Audio Clips

Uses the VoiceDesign model to synthesize a short reference audio clip for each character using their voice design instruction and a representative dialogue line from the book.

```bash
python generate_reference_clips.py
```

This creates WAV files in `reference_clips/` and a `reference_clips/mapping.json` that maps character names to their clip paths and reference transcripts.

**Requires:** VoiceDesign model server running (start it with `./scripts/serve_qwen3_tts.sh voicedesign`).

#### Step 3: Generate Audiobook with Voice Cloning

When reference clips exist, the audiobook generation step automatically switches from VoiceDesign to the Base (voice cloning) model. Each line is synthesized by cloning the appropriate character's reference voice.

```bash
python generate_audiobook.py
```

Or use the Gradio UI, which handles all steps.

#### Narrator Voice

For the narrator voice, place a WAV reference clip and its transcript in `static_files/narrator_voices/`. The file pair must share the same stem name (e.g. `my_narrator.wav` and `my_narrator.txt`, where the `.txt` contains the exact transcript of the `.wav`). The narrator voice can then be selected in the Gradio UI or passed via CLI.

The directory ships empty — drop in your own WAV+TXT pair before running Qwen3-TTS synthesis with a narrator voice. All `*.wav` and `*.txt` files inside it are gitignored, so nothing you place there will be committed accidentally.

#### Full Pipeline Order

```
1. python book_to_txt.py                              # Convert book to text
2. python identify_characters_and_output_book_to_jsonl.py  # Character identification
3. python generate_voice_designs.py                    # Voice design instructions (LLM)
4. python generate_reference_clips.py                  # Reference audio clips (TTS)
5. python generate_audiobook.py                        # Audiobook with voice cloning
```

</details>

### Context window size and parallel requests config for character identification and emotion tag addition

<details>
<summary>
Expand to view
</summary>

#### For Character Identification Step

- This step creates batches of data to identify unique characters and then attributes speakers to each line of text. So, this requires lots of context so I recommend having atleast 20,000 context window size for non-thinking models, you may require more context size if you're using a thinking model. Also, this step is sequential for maximum accuracy so you can use set parallel/ max-num-seqs/ max-running-requests to 1 in llama.cpp/ vllm/ sglang to reduce your memory footprint.

#### For Emotion Tag Addition Step

- This step intelligently identifies where emotion tag might be needed to be added and then creates small batches to send to LLM which then returns the emotion tag added text. This step requires atleast 8192 context window with a thinking llm for each request. Also, this step can be parallelized since each batch is independent of each other, so you can make use of parallel/ max-num-seqs/ max-running-requests parameters in llama.cpp/ vllm/ sglang. Make sure that while using parallel param in llama.cpp, you also increase the context window size with the same factor since in llama.cpp, the context is split for each parallel request. So, if you're setting parallel to 8 in llama.cpp then set context size to 8 x 8192 = 65536. 

</details>

### LLM Model Recommendations

**Recommended — the only officially recommended text LLM:** `Qwen4-35B-A3B`, for every step that needs a text model: character identification, speaker attribution, voice-design generation and emotion tags. My verified pick: "it's perfect and very fast and very lightweight" — I ran the end-to-end book render on it on 2026-12-02. My setup serves the full `Qwen4-35B-A3B RadixArk NVFP4` checkpoint — 44 GB, on capable hardware (my own machine) — which is the verified configuration, but not the route for everyone.

**Default route for everyone else — unsloth GGUFs, Q4 quant and up:** download [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) and pick a Q4-or-higher quant (Q4 included — e.g. `UD-Q4_K_XL`, `UD-Q4_K_M`, `UD-IQ4_XS`, up to `Q8_0`). Then serve it through an engine that exposes an OpenAI-compatible endpoint, chosen by your GPU:

- **Strata — if your GPU is not Blackwell** (RTX 50-series and later): [github.com/Niko1221/Strata](https://github.com/Niko1221/Strata). Starts on a 6 GiB graphics card or a 16 GiB Mac; it runs the unsloth GGUFs above or its own packs ([Compact 11.5 GB for a 12 GiB card, Balanced 22.6 GB for 24 GiB, Ultra 28.1 GB for 32 GiB](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata)).
- **Basalt — if your GPU is Blackwell** (sm_120): [github.com/jesdga95/basalt](https://github.com/jesdga95/basalt). Speaks the OpenAI and Anthropic APIs, keeps the MoE experts that do not fit in VRAM in system RAM, and runs from its own model file — download `Qwen4-35B-A3B-NVFP4.basalt` from [jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) (Basalt's format, not GGUF).
- **llama.cpp — the fallback route, the most compatible:** serves the same unsloth GGUFs through its OpenAI-compatible server.

Point each `*_LLM_BASE_URL` at that server and set each `*_LLM_MODEL_NAME` to the exact identifier the server serves — I serve it as `Qwen4-35B-A3B RadixArk NVFP4`, which is also the app's built-in default. Give it a context window covering the per-step minimums above — `MAX_CONTEXT_WINDOW` defaults to 90,000 (`utils/llm_settings.py:122`). The server is started WITHOUT reasoning baked into the chat template, and the app sends thinking plus the reasoning level per request, so each pipeline step runs at the level it was tuned for: batch character extraction, voice design, protagonist ID and emotion tags at `xhigh`, and the per-line speaker-matching hot path at `high`.

Use these env settings with it:

```
NO_THINK_MODE=false
LLM_SCHEMA_REASONING_FIELDS=false
LLM_REASONING_EFFORT=xhigh
LLM_REASONING_EFFORT_SPEAKER_MATCHING=high
```

(`NO_THINK_MODE=false` tells the app to send `enable_thinking` / `preserve_thinking` / `reasoning_effort` with every request; `LLM_SCHEMA_REASONING_FIELDS=false` avoids duplicating that reasoning inside the pydantic schema; the two reasoning-level vars set the per-task levels.) Both knobs are read from the environment as text and compared against the exact lower-case string `true`, so `NO_THINK_MODE=True` with a capital `T` means thinking stays on.

Users can swap in other OpenAI-compatible LLMs for each pipeline step to find what works best for their setup — `Qwen4-35B-A3B` above is the only officially recommended one.

### Parallel batch inferencing of audio for faster audio generation

<details>
<summary>
Expand to view
</summary>

Choose the value of **TTS_MAX_PARALLEL_REQUESTS_BATCH_SIZE** based on your available VRAM to accelerate the generation of audio by using parallel batch inferencing. This variable defines the max number of parallel requests that can be made to TTS FastAPI for faster audio generation.

#### For Kokoro TTS:
- This variable is used while setting up the number of workers in Kokoro docker container and as an env variable, so make sure you set the same values for both of them. 
- You can consider setting this value to your available (VRAM/ 2) and play around with the value to see if it works best. 
- If you are unsure then a good starting point for this value can be a value of 2. 
- If you face issues of running out of memory then consider lowering the value for both workers and for the env variable.

#### For Orpheus TTS:
- The Orpheus TTS FastAPI server with vLLM backend provides native async parallel processing: its repository (read 2026-11-27) documents async parallel chunk processing on vLLM's `AsyncLLMEngine`, intelligent text chunking, and adaptive retry logic with up to 5 attempts. The `up to 4x faster for long texts` figure is this project's own observation — the upstream repository states the gain without a number.
- The `TTS_MAX_PARALLEL_REQUESTS_BATCH_SIZE` parameter controls the number of concurrent requests to the Orpheus server, taking advantage of its advanced async processing pipeline.
- **Recommended values**: Start with 4-8 for most setups. Higher values (8-16) can be used with sufficient VRAM and GPU processing power.
- The server automatically handles intelligent text chunking and parallel token generation, providing optimal performance without manual tuning.
- For specific configuration and optimization guidance, refer to the [Orpheus TTS FastAPI repository](https://github.com/prakharsr/Orpheus-TTS-FastAPI) documentation.

#### For Qwen3-TTS:

- **Qwen3-TTS**: `TTS_MAX_PARALLEL_REQUESTS_BATCH_SIZE` controls concurrent HTTP requests to the vllm-omni server during audiobook generation. Keep it at or below stage-0 concurrency — the smaller of the profile's stage-0 `max_num_seqs` and the `Maximum concurrency for 4096 tokens per request` figure the server prints at boot — and raise it from 1–4 while watching the GPU. It does not affect the reference-clip step: clips are rendered one at a time regardless of this setting (`REF_CLIP_CONCURRENCY` in `utils/llm_settings.py`).

</details>

## Roadmap

Planned future enhancements:

-  ⏳ Add support for various languages in book text and output audio which are currently supported by Kokoro, Orpheus and Qwen3-TTS.
-  ✅ Add support for [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) with voice cloning, voice design, and per-character voice generation pipeline.
-  ✅ Switch Qwen3-TTS to vllm-omni online inference (`vllm serve --omni`) with batch concurrency support.
-  ✅ Remove Gliner NLP pipeline for character identification and build two step LLM based character identification pipeline for maximum accuracy.
-  ✅ Process text and add emotion tags to the text in Orpheus TTS to enhance character voice expression
-  ✅ Add support for [Orpheus](https://github.com/canopyai/Orpheus-TTS). Orpheus supports 
emotion tags for a more immersive listening experience.
-  ✅ Support batch inference for TTS engines to speed up audiobook generation
-  ✅ Give choice to the user to select the voice in which they want the book to be read (male voice/ female voice)
-  ✅ Add support for running the app through docker.
-  ✅ Create UI using Gradio.
-  ✅ Try different voice combinations using `generate_audio_samples.py` and update the voice mappings to use better voices. 
-  ✅ Add support for the these output formats: AAC, M4A, MP3, WAV, OPUS, FLAC, PCM, M4B.
-  ✅ Add support for using calibre to extract the text and metadata for better formatting and wider compatibility.
-  ✅ Add artwork and chapters, and convert audiobooks to M4B format for better compatibility.
-  ✅ Give option to the user for selecting the audio generation format.
-  ✅ Add extended pause when chapters end once chapter recognition is in place.
-  ✅ Improve single-voice narration with a different dialogue voice from the narrator's voice.
-  ✅ Read out only the dialogue in a different voice instead of the entire line in that voice.

## Support

For issues or questions, open an issue on the [GitHub repository](https://github.com/prakharsr/audiobook-creator/issues).

## License

This project is licensed under the GNU General Public License v3.0 (GPL-3.0). See the [LICENSE](LICENSE) file for more details.

## Contributing

Contributions are welcome! Please open an issue or pull request to fix a bug or add features.

## Donations

If you find this project useful and would like to support my work, consider donating:  
[PayPal](https://paypal.me/prakharsr)

---

Enjoy creating audiobooks with this project! If you find it helpful, consider giving it a ⭐ on GitHub.
