"""
Audiobook Creator - Voice Design Generation Entry Point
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

import time
import asyncio
from openai import AsyncOpenAI
from utils.llm_utils import check_if_llm_is_up
from utils.voice_design_generation import generate_voice_designs
from dotenv import load_dotenv

load_dotenv()

from utils.llm_settings import (
    VOICE_DESIGN_LLM_BASE_URL,
    VOICE_DESIGN_LLM_API_KEY,
    VOICE_DESIGN_LLM_MODEL_NAME,
)

# No client-level timeout: it would be a second, import-time copy of LLM_TIMEOUT, live only for a
# request that carries neither. Both requests through this client name their own - the agent run
# through `build_model_settings`'s `model_settings` in utils/voice_design_generation.py, the health
# check through `check_if_llm_is_up` - each read through the settings module, so one declaration
# decides. tests/test_character_name_resolution.py case 26 holds this shape for every shipped client.
async_openai_client = AsyncOpenAI(base_url=VOICE_DESIGN_LLM_BASE_URL, api_key=VOICE_DESIGN_LLM_API_KEY)
model_name = VOICE_DESIGN_LLM_MODEL_NAME


async def process_voice_designs():
    """Process voice design generation with LLM health check."""
    is_llm_up, message = await check_if_llm_is_up(async_openai_client, model_name)
    if not is_llm_up:
        raise Exception(message)

    async for update in generate_voice_designs(async_openai_client, model_name):
        yield update


async def main():
    start_time = time.time()
    print("\nGenerating voice design instructions for characters...")

    async for update in process_voice_designs():
        print(update)

    execution_time = time.time() - start_time
    print(f"\nExecution Time: {execution_time:.2f} seconds")
    print("\nVoice design generation complete!")
    print("Next steps:")
    print("  1. Generate reference clips: python generate_reference_clips.py")
    print("  2. Generate audiobook: python generate_audiobook.py")


if __name__ == "__main__":
    asyncio.run(main())
