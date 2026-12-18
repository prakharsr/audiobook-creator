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

import re
import time
import asyncio
from openai import AsyncOpenAI
from utils.llm_utils import check_if_llm_is_up
from utils.character_extraction_llm import (
    clear_char_id_checkpoint,
    get_recorded_pass1_failures,
    load_char_id_checkpoint,
    llm_identify_characters_and_output_to_jsonl,
    preprocess_text_into_lines,
)
from dotenv import load_dotenv

load_dotenv()

from utils.llm_settings import (
    CHARACTER_IDENTIFICATION_LLM_BASE_URL,
    CHARACTER_IDENTIFICATION_LLM_API_KEY,
    CHARACTER_IDENTIFICATION_LLM_MODEL_NAME,
)

# No `timeout=` here on purpose: every request that leaves through this client already names
# its own - the four character-ID runs pass model_settings (utils/llm_utils.build_model_settings,
# whose value char_id_fingerprint hashes), and the health check below goes through
# check_if_llm_is_up, which passes its own request-level timeout read through the module. So a
# client-level timeout would be a second, import-time copy of LLM_TIMEOUT, live only for a request
# that carries neither. Such a request now runs at the openai SDK's own default (600 s read, 2
# retries) rather than at LLM_TIMEOUT - shorter than the knob the operator sets, and named by no
# fingerprint and by no run's provenance.
# tests/test_character_name_resolution.py case 25 holds this shape.
async_openai_client = AsyncOpenAI(base_url=CHARACTER_IDENTIFICATION_LLM_BASE_URL, api_key=CHARACTER_IDENTIFICATION_LLM_API_KEY)
model_name = CHARACTER_IDENTIFICATION_LLM_MODEL_NAME

def extract_dialogues(text):
    """Extract dialogue lines enclosed in quotes."""
    return re.findall(r'("[^"]+")', text)

async def identify_characters_and_output_book_to_jsonl(text: str, force_fresh: bool = False):
    """
    TWO-PASS APPROACH: Extract all characters first, then attribute dialogue.

    Pass 1: Extract ALL characters from entire text (including dialogue)
    Pass 2: Attribute speakers to dialogue (pure matching, no character creation)

    Resumable: unless force_fresh is set, an existing verified checkpoint
    (see load_char_id_checkpoint) is loaded and the run resumes after the
    already-completed work; otherwise all checkpoint state is cleared for a
    fresh run.

    Args:
        text (str): The input text to be processed, typically a book or script.
        force_fresh (bool): When True, ignore any existing checkpoint and run
            from scratch (also used when no resumable checkpoint exists).

    Outputs:
        - speaker_attributed_book.jsonl: A JSONL file where each line contains a speaker and their corresponding dialogue or narration.
        - character_gender_map.json: A JSON file containing gender and age scores for each character.
    """
    checkpoint = None if force_fresh else load_char_id_checkpoint(text, model_name)
    if checkpoint is None:
        clear_char_id_checkpoint()

    failed = checkpoint.get("pass1_failed_batches", []) if checkpoint else []
    if checkpoint is None:
        yield "Starting fresh character identification."
    elif failed:
        # Recorded failures take precedence in the resume message: what the
        # resume does with them (retry, and redo downstream if they recover)
        # matters more than where the batch counters sit.
        yield (
            f"Resuming: {len(failed)} failed Pass 1 batch(es) will be retried; if they "
            "succeed, description consolidation and speaker attribution are redone."
        )
    elif checkpoint["pass1_complete"]:
        if not checkpoint["consolidation_complete"]:
            done = len(checkpoint["consolidation_done"])
            total_chars = sum(1 for k in checkpoint["character_map"] if k not in ("narrator", "unknown"))
            yield f"Resuming description consolidation from character {done}/{total_chars} (Pass 1 character map restored from checkpoint)."
        else:
            n = len(checkpoint["line_map_prefix"])
            total_items = len(preprocess_text_into_lines(text))
            yield f"Resuming Pass 2 from line {n}/{total_items} (Pass 1 character map restored from checkpoint)."
    else:
        done = checkpoint["pass1_done_batches"]
        total = checkpoint["pass1_total_batches"]
        yield f"Resuming Pass 1 from batch {done}/{total}."

    async for update in llm_identify_characters_and_output_to_jsonl(
        text, async_openai_client, model_name, checkpoint=checkpoint
    ):
        yield update

    # The completion message is the last progress string the runner keeps, so a
    # run that finished with recorded failures says so here - the pipeline's
    # own end-of-run summary would be overwritten by this string in the UI.
    failed_after = get_recorded_pass1_failures()
    if failed_after:
        listing = ", ".join(str(i + 1) for i in sorted(failed_after))  # 1-based for the human
        yield (
            f"Character Identification Completed with {len(failed_after)} failed Pass 1 "
            f"batch(es) recorded (batch {listing}): characters from those batches may be "
            "missing, and a resume retries them. You can now move onto the next step "
            "(Audiobook generation)."
        )
    else:
        yield "Character Identification Completed. You can now move onto the next step (Audiobook generation)."

async def process_book_and_identify_characters(force_fresh: bool = False):
    is_llm_up, message = await check_if_llm_is_up(async_openai_client, model_name)

    if not is_llm_up:
        raise Exception(message)

    f = open("converted_book.txt", "r", encoding='utf-8')
    book_text = f.read()

    async for update in identify_characters_and_output_book_to_jsonl(book_text, force_fresh=force_fresh):
        yield update

async def main():
    f = open("converted_book.txt", "r", encoding='utf-8')
    book_text = f.read()

    # Start processing
    start_time = time.time()
    print("\nIdentifying characters and processing the book...")
    async for update in identify_characters_and_output_book_to_jsonl(book_text):
        print(update)
    end_time = time.time()

    # Calculate execution time
    execution_time = end_time - start_time
    print(f"\n**Execution Time:** {execution_time:.6f} seconds")

    # Completion message
    print("\n**Character identification complete!**")
    print("Next, run the following script to generate the audiobook:")
    print("   `python generate_audiobook.py`")
    print("\nHappy audiobook creation!\n")

if __name__ == "__main__":
    asyncio.run(main())
