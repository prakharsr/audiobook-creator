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
"""

import gradio as gr
import os
import shutil
import traceback
from datetime import datetime
from fastapi import FastAPI
from book_to_txt import process_book_and_extract_text, save_book
from identify_characters_and_output_book_to_jsonl import process_book_and_identify_characters, model_name
from utils.character_extraction_llm import flush_pass2_checkpoint, get_char_id_checkpoint_summary
from generate_audiobook import process_audiobook_generation, validate_book_for_m4b_generation, sanitize_filename, scan_narrator_voices, save_narrator_voice
from add_emotion_tags import process_emotion_tags
from generate_voice_designs import process_voice_designs
from utils.reference_clip_generation import generate_reference_clips
from dotenv import load_dotenv
from utils.background_task_runner import PipelineTaskRunner
from utils.llm_settings import TTS_MODEL, TTS_BASE_URL

load_dotenv()

runner = PipelineTaskRunner()

css = """
.step-heading {font-size: 1.2rem; font-weight: bold; margin-bottom: 0.5rem}
"""

app = FastAPI()

UPLOADED_BOOKS_DIR = "uploaded_books"


def load_persisted_book():
    """On page load, restore the previously uploaded book file and title."""
    book_info = runner.get_metadata("book_info")
    path = book_info.get("path")
    title = book_info.get("title", "")
    if path and os.path.exists(path):
        return path, title
    return None, ""


def validate_book_upload(book_file, book_title):
    """Validate book upload and return a notification"""
    if book_file is None:
        return gr.Warning("Please upload a book file first.")

    book_path = book_file if isinstance(book_file, str) else str(book_file)

    if not book_title:
        book_title = os.path.splitext(os.path.basename(book_path))[0]

    book_title = sanitize_filename(book_title)

    os.makedirs(UPLOADED_BOOKS_DIR, exist_ok=True)
    dest = os.path.join(UPLOADED_BOOKS_DIR, os.path.basename(book_path))
    if os.path.abspath(book_path) != os.path.abspath(dest):
        shutil.copy2(book_path, dest)
    runner.store_metadata("book_info", {
        "path": dest,
        "title": book_title,
        "filename": os.path.basename(book_path),
    })

    yield book_title
    return gr.Info(f"Book '{book_title}' ready for processing.", duration=5)

def text_extraction_wrapper(book_file, text_decoding_option):
    """Wrapper for text extraction with validation and progress updates"""
    if book_file is None:
        book_info = runner.get_metadata("book_info")
        if book_info.get("path") and os.path.exists(book_info["path"]):
            book_file = book_info["path"]
        else:
            yield None
            return gr.Warning("Please upload a book file and enter a title first.")
    
    try:
        last_output = None
        # Pass through all yield values from the original function
        for output in process_book_and_extract_text(book_file, text_decoding_option):
            last_output = output
            yield output  # Yield each progress update
        
        # Final yield with success notification
        yield last_output
        return gr.Info("Text extracted successfully! You can now edit the content.", duration=5)
    except ValueError as e:
        # Handle validation errors specifically
        print(e)
        traceback.print_exc()
        yield None
        return gr.Warning(f"Book validation error: {str(e)}")
    except Exception as e:
        print(e)
        traceback.print_exc()
        yield None
        return gr.Warning(f"Error extracting text: {str(e)}")

def save_book_wrapper(text_content):
    """Wrapper for saving book with validation"""
    if not text_content:
        return gr.Warning("No text content to save.")
    
    try:
        save_book(text_content)
        return gr.Info("Book saved successfully as 'converted_book.txt'!", duration=10)
    except Exception as e:
        print(e)
        traceback.print_exc()
        return gr.Warning(f"Error saving book: {str(e)}")

async def start_character_identification(mode: str = "fresh"):
    """Start character identification as a background task.

    mode: "fresh" clears any existing checkpoint and runs from scratch;
          "resume" continues from the last verified checkpoint, re-verified
          here at click time so a stale or corrupt checkpoint fails with a
          clear error instead of starting a bogus run.
    """
    if runner.has_live_task("character_identification"):
        raise gr.Error("Character identification is already in progress.")

    if mode == "resume":
        summary = get_char_id_checkpoint_summary(model_name)
        if not summary or not summary["resumable"]:
            reason = (summary or {}).get("reason") or "no resumable checkpoint exists"
            raise gr.Error(f"Nothing to resume: {reason}")

    runner.mark_step_starting("character_identification")
    yield "[Running] Starting..."

    try:
        async_gen = process_book_and_identify_characters(force_fresh=(mode != "resume"))
        runner.start_async_generator_task("character_identification", async_gen)
        yield "[Running] Task started in background."
    except Exception as e:
        traceback.print_exc()
        runner.mark_step_failed("character_identification", str(e))
        raise gr.Error(f"Failed to start character identification: {e}")

# Gradio binds the callable directly and only streams an async generator it can
# see. A `lambda: start_character_identification(...)` hides the generator inside
# the lambda, so Gradio displays the generator object instead of draining it.
# These thin wrappers ARE the generators Gradio binds, with the mode fixed.
async def start_character_identification_fresh():
    async for update in start_character_identification("fresh"):
        yield update

async def start_character_identification_resume():
    async for update in start_character_identification("resume"):
        yield update

async def start_emotion_tags():
    """Start emotion tag processing as a background task (Orpheus only)."""
    current_tts_engine = TTS_MODEL.lower()
    if current_tts_engine != "orpheus":
        raise gr.Error(f"Emotion tags are only supported with Orpheus TTS engine. Current engine: {current_tts_engine}")

    if not runner.is_step_completed("character_identification"):
        raise gr.Error("Please complete character identification first (Step 3).")

    if runner.has_live_task("emotion_tags"):
        raise gr.Error("Emotion tag processing is already in progress.")

    runner.mark_step_starting("emotion_tags")
    yield "[Running] Starting..."

    try:
        async_gen = process_emotion_tags(True)
        runner.start_async_generator_task("emotion_tags", async_gen)
        yield "[Running] Task started in background."
    except Exception as e:
        traceback.print_exc()
        runner.mark_step_failed("emotion_tags", str(e))
        raise gr.Error(f"Failed to start emotion tag processing: {e}")

async def start_voice_designs():
    """Start voice design generation as a background task (Qwen3-TTS only)."""
    current_tts_engine = TTS_MODEL.lower()
    if current_tts_engine != "qwen3-tts":
        raise gr.Error(f"Voice design is only needed for Qwen3-TTS engine. Current engine: {current_tts_engine}")

    if not runner.is_step_completed("character_identification"):
        raise gr.Error("Please complete character identification first (Step 3).")

    if runner.has_live_task("voice_design"):
        raise gr.Error("Voice design generation is already in progress.")

    runner.mark_step_starting("voice_design")
    yield "[Running] Starting..."

    try:
        async_gen = process_voice_designs()
        runner.start_async_generator_task("voice_design", async_gen)
        yield "[Running] Task started in background."
    except Exception as e:
        traceback.print_exc()
        runner.mark_step_failed("voice_design", str(e))
        raise gr.Error(f"Failed to start voice design generation: {e}")

async def start_reference_clips():
    """Start reference clip generation as a background task (Qwen3-TTS only)."""
    current_tts_engine = TTS_MODEL.lower()
    if current_tts_engine != "qwen3-tts":
        raise gr.Error(f"Reference clips are only needed for Qwen3-TTS engine. Current engine: {current_tts_engine}")

    if not runner.is_step_completed("voice_design"):
        raise gr.Error("Please complete voice design generation first (Step 3.5).")

    if runner.has_live_task("reference_clips"):
        raise gr.Error("Reference clip generation is already in progress.")

    runner.mark_step_starting("reference_clips")
    yield "[Running] Starting..."

    try:
        async_gen = generate_reference_clips()
        runner.start_async_generator_task("reference_clips", async_gen)
        yield "[Running] Task started in background."
    except Exception as e:
        traceback.print_exc()
        runner.mark_step_failed("reference_clips", str(e))
        raise gr.Error(f"Failed to start reference clip generation: {e}")


def save_narrator_voice_wrapper(voice_name, audio_file, ref_text):
    """Save an uploaded narrator voice and refresh the dropdown choices."""
    if not voice_name or not voice_name.strip():
        gr.Warning("Please enter a voice/speaker name.")
        return gr.update()
    if audio_file is None:
        gr.Warning("Please upload a WAV audio file.")
        return gr.update()
    if not ref_text or not ref_text.strip():
        gr.Warning("Please enter the reference text (transcription of the audio).")
        return gr.update()

    try:
        saved_name = save_narrator_voice(voice_name.strip(), audio_file, ref_text.strip())
        updated_choices = scan_narrator_voices()
        gr.Info(f"Narrator voice '{saved_name}' saved successfully!", duration=5)
        return gr.update(choices=updated_choices, value=saved_name)
    except Exception as e:
        gr.Warning(f"Error saving narrator voice: {e}")
        return gr.update()


def refresh_narrator_voices_wrapper():
    """Rescan narrator_voices/ directory and update dropdown choices."""
    choices = scan_narrator_voices()
    return gr.update(choices=choices)


async def start_audiobook_generation(voice_type, narrator_gender, output_format, book_file, book_title, narrator_voice_name):
    """Start audiobook generation as a background task."""
    book_info = runner.get_metadata("book_info")
    if book_file is None:
        if book_info.get("path") and os.path.exists(book_info["path"]):
            book_file = book_info["path"]
        else:
            raise gr.Error("Please upload a book file first.")

    if not book_title or not book_title.strip():
        book_title = book_info.get("title", "")
    if not book_title or not book_title.strip():
        book_path = book_file if isinstance(book_file, str) else str(book_file)
        book_title = sanitize_filename(os.path.splitext(os.path.basename(book_path))[0])
    if not book_title or not book_title.strip():
        book_title = "audiobook"

    if not voice_type or not output_format:
        raise gr.Error("Please select voice type and output format.")

    if runner.has_live_task("audiobook_generation"):
        raise gr.Error("Audiobook generation is already in progress.")

    if output_format == "M4B (Chapters & Cover)":
        is_valid, error_message, metadata = validate_book_for_m4b_generation(book_file)
        if not is_valid:
            raise gr.Error(f"Book validation failed: {error_message}")

    runner.mark_step_starting("audiobook_generation")
    yield "[Running] Starting..."

    add_emotion_tags = runner.is_step_completed("emotion_tags")
    effective_voice = narrator_voice_name if narrator_voice_name else None

    async def _pipeline_with_rename():
        async for output in process_audiobook_generation(
            voice_type, narrator_gender, output_format, book_file,
            add_emotion_tags, narrator_voice_name=effective_voice,
        ):
            yield output

        generate_m4b = output_format == "M4B (Chapters & Cover)"
        file_extension = "m4b" if generate_m4b else output_format.lower()
        src = os.path.join("generated_audiobooks", f"audiobook.{file_extension}")
        dst = os.path.join("generated_audiobooks", f"{book_title}.{file_extension}")
        if os.path.exists(src):
            os.rename(src, dst)
            runner.set_result_data("audiobook_generation", {"audiobook_path": dst})
        yield f"Audiobook saved as {book_title}.{file_extension}"

    try:
        runner.start_async_generator_task("audiobook_generation", _pipeline_with_rename())
        yield "[Running] Task started in background."
    except Exception as e:
        traceback.print_exc()
        runner.mark_step_failed("audiobook_generation", str(e))
        raise gr.Error(f"Failed to start audiobook generation: {e}")

def _fmt_timestamp(ts):
    """Format a unix timestamp into a human-readable string."""
    if ts is None:
        return ""
    return datetime.fromtimestamp(ts).strftime("%b %d, %I:%M:%S %p")


def _format_step(state: dict, step_id: str) -> str:
    """Render one step's status/progress text for the progress textboxes."""
    s = state.get(step_id, {})
    status = s.get("status", "pending")
    progress = s.get("progress", "")
    error = s.get("error")
    started_at = s.get("started_at")
    completed_at = s.get("completed_at")
    if status == "pending":
        return ""
    elif status == "running":
        ts = f"\n(Started: {_fmt_timestamp(started_at)})" if started_at else ""
        return f"[Running] {progress}{ts}"
    elif status == "completed":
        ts = f"\n(Completed: {_fmt_timestamp(completed_at)})" if completed_at else ""
        return f"[Completed] {progress}{ts}"
    elif status == "failed":
        ts = f"\n(Failed at: {_fmt_timestamp(completed_at)})" if completed_at else ""
        return f"[Failed] {error}{ts}"
    elif status == "interrupted":
        return "[Interrupted] Server restarted while this step was running. Please re-run."
    return progress


DEFAULT_RESUME_LABEL = "Resume Character Identification"


def compute_character_ui_state(state: dict, base_char_text: str):
    """Derive the Step 3 button state from the step status and any checkpoint.

    Returns (identify_visible, row_visible, resume_label, char_text):
    - running:  plain Identify hidden, resume row hidden (a run is live)
    - interrupted/failed: a resumable checkpoint hides the plain Identify
      button and shows the Resume / Start Fresh row, with the resume label
      carrying the checkpoint progress; no usable checkpoint falls back to
      the plain Identify button (with the checkpoint-invalid reason shown)
    - completed: the plain Identify button, UNLESS the checkpoint still
      records failed Pass 1 batches (a degrade-and-continue run) - then the
      Resume / Start Fresh row shows so those batches can be retried from
      the app (resume re-asks exactly the recorded batches)
    - otherwise: plain Identify button
    """
    status = state.get("character_identification", {}).get("status", "pending")
    if status == "running":
        return False, False, DEFAULT_RESUME_LABEL, base_char_text

    if status in ("interrupted", "failed"):
        summary = get_char_id_checkpoint_summary(model_name)
        if summary is None:
            return True, False, DEFAULT_RESUME_LABEL, base_char_text
        if summary["resumable"]:
            label = (
                f"{DEFAULT_RESUME_LABEL} — {summary['detail']} ({summary['pct']:.0f}%)"
            )
            char_text = base_char_text + (
                f"\nResumable checkpoint: {summary['detail']} ({summary['pct']:.0f}%). "
                "Resume or Start Fresh."
            )
            return False, True, label, char_text
        return True, False, DEFAULT_RESUME_LABEL, base_char_text + "\n" + summary["reason"]

    if status == "completed":
        # A run that COMPLETED with recorded failed Pass 1 batches (issue #41's
        # degrade-and-continue) still owes its user the retry: the completion
        # message names the failed batches, and this row is the app-side action -
        # resume re-asks exactly the recorded batches (and redoes downstream if
        # a retry recovers characters); Start Fresh re-runs. A completed run
        # with nothing recorded keeps the plain next-step UI.
        summary = get_char_id_checkpoint_summary(model_name)
        if (
            summary is not None
            and summary.get("resumable")
            and summary.get("pass1_failed_count", 0)
        ):
            label = (
                f"{DEFAULT_RESUME_LABEL} — {summary['detail']} ({summary['pct']:.0f}%)"
            )
            char_text = base_char_text + (
                f"\nResumable checkpoint: {summary['detail']} ({summary['pct']:.0f}%). "
                "Resume retries the recorded failed batches; Start Fresh re-runs."
            )
            return False, True, label, char_text

    return True, False, DEFAULT_RESUME_LABEL, base_char_text


def initial_character_ui_state():
    """Page-load state for the Step 3 buttons (before the first timer tick)."""
    state = runner.get_all_statuses()
    identify_visible, row_visible, resume_label, char_text = compute_character_ui_state(
        state, _format_step(state, "character_identification")
    )
    return (
        gr.update(visible=identify_visible),
        gr.update(visible=row_visible),
        gr.update(value=resume_label),
        char_text,
    )


def poll_pipeline_status():
    """Timer callback: reads pipeline_state.json and returns updates for all progress displays."""
    state = runner.get_all_statuses()

    identify_visible, row_visible, resume_label, char_text = compute_character_ui_state(
        state, _format_step(state, "character_identification")
    )
    vd_text = _format_step(state, "voice_design")
    rc_text = _format_step(state, "reference_clips")
    et_text = _format_step(state, "emotion_tags")
    ag_text = _format_step(state, "audiobook_generation")

    emotion_done = state.get("emotion_tags", {}).get("status") == "completed"
    emotion_display_value = (
        "Emotion tags processed - will be used in audiobook"
        if emotion_done
        else "No emotion tags - standard narration will be used"
    )

    audiobook_path = None
    download_visible = False
    ag_data = state.get("audiobook_generation", {})
    if ag_data.get("status") == "completed":
        result_data = ag_data.get("result_data") or {}
        path = result_data.get("audiobook_path")
        if path and os.path.exists(path):
            audiobook_path = path
            download_visible = True

    return (
        char_text,
        vd_text,
        rc_text,
        et_text,
        ag_text,
        gr.update(value=emotion_display_value),
        audiobook_path,
        gr.update(visible=download_visible),
        gr.update(visible=identify_visible),
        gr.update(visible=row_visible),
        gr.update(value=resume_label),
    )

with gr.Blocks() as gradio_app:
    gr.Markdown("# Audiobook Creator")
    gr.Markdown("Create professional audiobooks from your ebooks in just a few steps.")
    
    # Get TTS configuration from environment variables
    current_tts_engine = TTS_MODEL.lower()
    tts_base_url = TTS_BASE_URL
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown('<div class="step-heading">Step 1: Book Details</div>')
            
            book_title = gr.Textbox(
                label="Book Title", 
                placeholder="Enter the title of your book",
                info="This will be used for naming the audiobook file"
            )
            
            book_input = gr.File(
                label="Upload Book"
            )
            
            text_decoding_option = gr.Radio(
                ["textract", "calibre"], 
                label="Text Extraction Method", 
                value="textract",
                info="Use calibre for better formatted results, wider compatibility for ebook formats. You can try both methods and choose based on the output result."
            )
            
            validate_btn = gr.Button("Validate Book", variant="primary")

    with gr.Row():
        with gr.Column():
            gr.Markdown('<div class="step-heading">Step 2: Extract & Edit Content</div>')
            
            convert_btn = gr.Button("Extract Text", variant="primary")
            
            with gr.Accordion("Editing Tips", open=True):
                gr.Markdown("""
                * Remove unwanted sections: Table of Contents, About the Author, Acknowledgements
                * Fix formatting issues or OCR errors
                * Check for chapter breaks and paragraph formatting
                """)
            
            # Navigation buttons for the textbox
            with gr.Row():
                top_btn = gr.Button("Go to Top", size="sm", variant="secondary")
                bottom_btn = gr.Button("Go to Bottom", size="sm", variant="secondary")
            
            text_output = gr.Textbox(
                label="Edit Book Content", 
                placeholder="Extracted text will appear here for editing",
                interactive=True, 
                lines=15,
                elem_id="text_editor"
            )
            
            save_btn = gr.Button("Save Edited Text", variant="primary")

    with gr.Row():
        with gr.Column():
            gr.Markdown('<div class="step-heading">Step 3: Character Identification (Optional - Requires LLM)</div>')
            
            identify_btn = gr.Button("Identify Characters", variant="primary")

            # Shown by the polling timer while a resumable checkpoint exists and
            # offers something to resume: step interrupted or failed, or a
            # completed run whose checkpoint still records failed Pass 1
            # batches; then the plain Identify button hides.
            with gr.Row(visible=False) as char_resume_row:
                resume_btn = gr.Button("Resume Character Identification", variant="primary")
                fresh_start_btn = gr.Button("Start Fresh", variant="secondary")

            with gr.Accordion("Why Identify Characters?", open=True):
                gr.Markdown("""
                * Improves multi-voice narration by assigning different voices to characters
                * Creates more engaging audiobooks with distinct character voices
                * Skip this step if you prefer single-voice narration
                """)
                
            character_output = gr.Textbox(
                label="Character Identification Progress", 
                placeholder="Character identification progress will be shown here",
                interactive=False,
                lines=3
            )

    # Voice design steps (only visible if Qwen3-TTS engine is configured)
    # Split into two separate stages for VRAM optimization:
    # Step 3.5 uses text LLM (same as character identification)
    # Step 3.6 uses VoiceDesign TTS model (separate VRAM load)
    voice_design_visible = current_tts_engine == "qwen3-tts"
    with gr.Row(visible=voice_design_visible):
        with gr.Column():
            gr.Markdown('<div class="step-heading">Step 3.5: Voice Design Generation (Qwen3-TTS) -- Text LLM Stage</div>')
            
            voice_design_btn = gr.Button("Generate Voice Designs", variant="primary")
            
            with gr.Accordion("What does this step do?", open=True):
                gr.Markdown("""
                **Requires: Text LLM loaded** (same model used in Step 3 for character identification).
                Run this step while the text LLM is still loaded, before switching to the TTS model.
                
                * Generates a unique voice design instruction for each identified character using the text LLM
                * These instructions describe each character's voice qualities (gender, age, pitch, pace, tone)
                * After this step completes, you can **unload the text LLM** to free VRAM
                
                **Prerequisites:** Character identification (Step 3) must be completed first.
                """)
                
            voice_design_output = gr.Textbox(
                label="Voice Design Progress", 
                placeholder="Voice design generation progress will be shown here",
                interactive=False,
                lines=3
            )

    with gr.Row(visible=voice_design_visible):
        with gr.Column():
            gr.Markdown('<div class="step-heading">Step 3.6: Reference Clip Generation (Qwen3-TTS) -- VoiceDesign TTS Stage</div>')
            
            ref_clip_btn = gr.Button("Generate Reference Clips", variant="primary")
            
            with gr.Accordion("What does this step do?", open=True):
                gr.Markdown("""
                **Requires: VoiceDesign TTS server running.** First unload the text LLM to free VRAM, then start the
                VoiceDesign server in a terminal from the project root:

                ```
                ./scripts/serve_qwen3_tts.sh voicedesign
                ```

                Wait for `Application startup complete` before clicking the button above.

                * Creates a short reference audio clip for each character using their voice design instructions
                * These clips are used for consistent voice cloning during audiobook generation
                * Narrator voice clips are loaded from pre-made static files (configured separately)
                * When this step finishes, **stop the VoiceDesign server (Ctrl+C)** before starting the Base/Clone
                  server for Step 4 -- the pipeline runs one Qwen3-TTS model at a time so the GPU is never shared.

                **Prerequisites:** Voice design generation (Step 3.5) must be completed first.
                """)
                
            ref_clip_output = gr.Textbox(
                label="Reference Clip Generation Progress", 
                placeholder="Reference clip generation progress will be shown here",
                interactive=False,
                lines=3
            )

    # Add emotion tags step (only visible if Orpheus TTS engine is configured)
    emotion_tags_visible = current_tts_engine == "orpheus"
    with gr.Row(visible=emotion_tags_visible):
        with gr.Column():
            gr.Markdown('<div class="step-heading">Step 3.5: Add Emotion Tags (Optional - Requires LLM)</div>')
            
            emotion_tags_btn = gr.Button("Add Emotion Tags", variant="primary")
            
            with gr.Accordion("What are Emotion Tags?", open=True):
                gr.Markdown("""
                **Emotion Tags enhance your audiobook by adding natural expressions:**

                * **`<laugh>`** - For laughter or when text indicates laughing
                * **`<chuckle>`** - For light laughter or chuckling sounds
                * **`<sigh>`** - For sighing or expressions of resignation/relief
                * **`<cough>`** - For coughing sounds or throat clearing
                * **`<sniffle>`** - For sniffling or nasal sounds (emotion, cold, etc.)
                * **`<groan>`** - For groaning sounds expressing discomfort/frustration
                * **`<yawn>`** - For yawning or expressions of tiredness
                * **`<gasp>`** - For gasping sounds of surprise/shock
                
                These tags are automatically placed based on the text context and work only with **Orpheus TTS**.
                """)
                
            emotion_tags_output = gr.Textbox(
                label="Emotion Tags Processing Progress", 
                placeholder="Emotion tags processing progress will be shown here",
                interactive=False,
                lines=3
            )

    with gr.Row():
        with gr.Column():
            gr.Markdown('<div class="step-heading">Step 4: Generate Audiobook</div>')

            with gr.Accordion("Qwen3-TTS: start the Base/Clone server first", open=True, visible=(current_tts_engine == "qwen3-tts")):
                gr.Markdown("""
                **Requires: Base/Clone TTS server running.** Make sure the VoiceDesign server from Step 3.6 is
                **stopped** (one Qwen3-TTS model on the GPU at a time), then start the Base server in a terminal from
                the project root:

                ```
                ./scripts/serve_qwen3_tts.sh base
                ```

                Wait for `Application startup complete` before clicking Generate Audiobook below. This server clones
                each character's voice from the reference clips produced in Step 3.6.
                """)

            with gr.Row():
                voice_type = gr.Radio(
                    ["Single Voice", "Multi-Voice"], 
                    label="Narration Type",
                    value="Single Voice",
                    info="Multi-Voice requires character identification"
                )

                narrator_gender = gr.Radio(
                    ["male", "female"], 
                    label="Choose whether you want the book to be read in a male or female voice",
                    value="female",
                    visible=(current_tts_engine != "qwen3-tts"),
                )
                
                tts_engine_display = gr.Radio(
                    ["kokoro", "orpheus", "qwen3-tts"], 
                    label="TTS Engine",
                    value=current_tts_engine,
                    interactive=False,
                    info="Configure TTS engine in .env file. Orpheus supports emotion tags. Qwen3-TTS supports voice design and cloning."
                )
                
                output_format = gr.Dropdown(
                    ["M4B (Chapters & Cover)", "AAC", "M4A", "MP3", "WAV", "OPUS", "FLAC", "PCM"], 
                    label="Output Format",
                    value="M4B (Chapters & Cover)",
                    info="M4B supports chapters and cover art"
                )
            
            # Emotion tags status display (conditional visibility based on TTS engine in .env)
            emotion_tags_visible = current_tts_engine == "orpheus"
            
            with gr.Group(visible=emotion_tags_visible) as emotion_tags_group:
                emotion_tags_status_display = gr.Radio(
                    choices=["Emotion tags processed - will be used in audiobook", "No emotion tags - standard narration will be used"],
                    value="No emotion tags - standard narration will be used",  # Always start with default
                    label="Emotion Tags Status",
                    interactive=False,
                    info="This will update automatically when you process emotion tags in Step 3.5"
                )

            # Narrator voice selection and upload (qwen3-tts voice cloning only)
            narrator_voice_visible = current_tts_engine == "qwen3-tts"
            initial_narrator_voices = scan_narrator_voices() if narrator_voice_visible else []

            with gr.Group(visible=narrator_voice_visible) as narrator_voice_group:
                gr.Markdown("**Narrator Voice (Voice Cloning)**")
                with gr.Row():
                    narrator_voice_dropdown = gr.Dropdown(
                        choices=initial_narrator_voices,
                        value=initial_narrator_voices[0] if initial_narrator_voices else None,
                        label="Select Narrator Voice",
                        info="Pick a saved narrator voice for voice cloning. Upload a new one below.",
                        interactive=True,
                    )
                    narrator_refresh_btn = gr.Button("Refresh", size="sm", variant="secondary")

                with gr.Accordion("Upload New Narrator Voice", open=False):
                    gr.Markdown(
                        "**Keep reference audio between 6-10 seconds.** "
                        "Clips longer than 10 seconds cause voice bleed-over artifacts "
                        "(the model repeats words from the end of the reference into the generated audio). "
                        "The reference text must be the **exact transcription** of the uploaded clip."
                    )
                    narrator_upload_name = gr.Textbox(
                        label="Voice / Speaker Name",
                        placeholder="e.g. Deep Male, Warm Female, David Attenborough",
                    )
                    narrator_upload_audio = gr.Audio(
                        label="Reference Audio (WAV, 6-10 seconds recommended)",
                        type="filepath",
                        sources=["upload"],
                    )
                    narrator_upload_ref_text = gr.Textbox(
                        label="Reference Text",
                        placeholder="Exact transcription of the uploaded audio clip",
                        lines=3,
                    )
                    narrator_save_btn = gr.Button("Save Narrator Voice", variant="primary")

            generate_btn = gr.Button("Generate Audiobook", variant="primary")
            
            audio_output = gr.Textbox(
                label="Generation Progress", 
                placeholder="Generation progress will be shown here",
                interactive=False,
                lines=3
            )
            
            # Add a new File component for downloading the audiobook
            with gr.Group(visible=False) as download_box:
                gr.Markdown("### Download Your Audiobook")
                audiobook_file = gr.File(
                    label="Download Generated Audiobook",
                    interactive=False,
                    type="filepath"
                )
    
    # Background task polling: updates all progress displays every 5 seconds.
    # Defined before button wiring so click handlers can cancel in-flight ticks.
    timer = gr.Timer(value=5)
    timer_event = timer.tick(
        poll_pipeline_status,
        outputs=[
            character_output,
            voice_design_output,
            ref_clip_output,
            emotion_tags_output,
            audio_output,
            emotion_tags_status_display,
            audiobook_file,
            download_box,
            identify_btn,
            char_resume_row,
            resume_btn,
        ],
    )

    # Connections with proper handling of Gradio notifications
    validate_btn.click(
        validate_book_upload, 
        inputs=[book_input, book_title], 
        outputs=[book_title]
    )
    
    convert_btn.click(
        text_extraction_wrapper, 
        inputs=[book_input, text_decoding_option], 
        outputs=[text_output],
        queue=True
    )
    
    save_btn.click(
        save_book_wrapper, 
        inputs=[text_output], 
        outputs=[],
        queue=True
    )
    
    identify_btn.click(
        start_character_identification_fresh,
        inputs=[],
        outputs=[character_output],
        queue=True,
        cancels=[timer_event],
    )

    resume_btn.click(
        start_character_identification_resume,
        inputs=[],
        outputs=[character_output],
        queue=True,
        cancels=[timer_event],
    )

    fresh_start_btn.click(
        start_character_identification_fresh,
        inputs=[],
        outputs=[character_output],
        queue=True,
        cancels=[timer_event],
    )

    voice_design_btn.click(
        start_voice_designs,
        inputs=[],
        outputs=[voice_design_output],
        queue=True,
        cancels=[timer_event],
    )

    ref_clip_btn.click(
        start_reference_clips,
        inputs=[],
        outputs=[ref_clip_output],
        queue=True,
        cancels=[timer_event],
    )

    emotion_tags_btn.click(
        start_emotion_tags,
        inputs=[],
        outputs=[emotion_tags_output],
        queue=True,
        cancels=[timer_event],
    )

    # Narrator voice management event handlers (qwen3-tts only)
    narrator_save_btn.click(
        save_narrator_voice_wrapper,
        inputs=[narrator_upload_name, narrator_upload_audio, narrator_upload_ref_text],
        outputs=[narrator_voice_dropdown],
        queue=True,
    )

    narrator_refresh_btn.click(
        refresh_narrator_voices_wrapper,
        inputs=[],
        outputs=[narrator_voice_dropdown],
    )

    generate_btn.click(
        start_audiobook_generation,
        inputs=[voice_type, narrator_gender, output_format, book_input, book_title, narrator_voice_dropdown],
        outputs=[audio_output],
        queue=True,
        cancels=[timer_event],
    )
    
    # Navigation button functionality for textbox scrolling
    top_btn.click(
        None,
        inputs=[],
        outputs=[],
        js="""
        function() {
            const textbox = document.querySelector('#text_editor textarea');
            if (textbox) {
                textbox.scrollTop = 0;
            }
        }
        """
    )
    
    bottom_btn.click(
        None,
        inputs=[],
        outputs=[],
        js="""
        function() {
            const textbox = document.querySelector('#text_editor textarea');
            if (textbox) {
                textbox.scrollTop = textbox.scrollHeight;
            }
        }
        """
    )

    gradio_app.load(
        load_persisted_book,
        outputs=[book_input, book_title],
    )

    # Second load handler: sets the Step 3 buttons to the correct initial state
    # immediately on page load (before the first 5s timer tick does the same).
    gradio_app.load(
        initial_character_ui_state,
        outputs=[identify_btn, char_resume_row, resume_btn, character_output],
    )

app = gr.mount_gradio_app(
    app, gradio_app, path="/", css=css, theme=gr.themes.Default()
)  # Mount Gradio at root; css/theme live here in Gradio 6.x, not on Blocks()


@app.on_event("shutdown")
def shutdown_hook():
    """On Ctrl+C / SIGTERM: flush pending Pass 2 checkpoint writes and mark
    live 'running' steps interrupted in pipeline_state.json so the next start
    (or a browser reload) never sees a step stuck at 'running'. Checkpoint
    files stay valid, so the Resume button can pick up where the run stopped.
    Power cuts are covered the same way by the periodic fsyncs."""
    try:
        flush_pass2_checkpoint()
        runner.mark_running_as_interrupted()
    except Exception:
        traceback.print_exc()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)