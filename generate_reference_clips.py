"""
Audiobook Creator - Reference Clip Generation Entry Point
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
from utils.reference_clip_generation import generate_reference_clips


async def main():
    start_time = time.time()
    print("\nGenerating reference audio clips for characters...")

    async for update in generate_reference_clips():
        print(update)

    execution_time = time.time() - start_time
    print(f"\nExecution Time: {execution_time:.2f} seconds")
    print("\nReference clip generation complete!")
    print("Next step: Generate audiobook with voice cloning:")
    print("  python generate_audiobook.py")


if __name__ == "__main__":
    asyncio.run(main())
