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

import asyncio
import json
import os
import time
import traceback

PIPELINE_STATE_FILE = "pipeline_state.json"


class PipelineTaskRunner:
    """Singleton that manages background pipeline tasks with file-persisted state."""

    _instance = None
    _tasks: dict[str, asyncio.Task] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._tasks = {}
            cls._instance._recover_stale_tasks()
        return cls._instance

    # ── State persistence ──────────────────────────────────────────

    @staticmethod
    def _load_state() -> dict:
        if os.path.exists(PIPELINE_STATE_FILE):
            try:
                with open(PIPELINE_STATE_FILE, "r") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                return {}
        return {}

    @staticmethod
    def _save_state(state: dict):
        tmp_path = PIPELINE_STATE_FILE + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(state, f, indent=2)
        os.replace(tmp_path, PIPELINE_STATE_FILE)

    def _update_step(self, step_id: str, **kwargs):
        state = self._load_state()
        if step_id not in state:
            state[step_id] = {
                "status": "pending",
                "progress": "",
                "error": None,
                "result_data": None,
                "started_at": None,
                "completed_at": None,
            }
        state[step_id].update(kwargs)
        self._save_state(state)

    @staticmethod
    def _mark_running_interrupted(state: dict, error_message: str) -> bool:
        """Mark every 'running' step in state as interrupted (status, error,
        completed_at=now). Returns True if anything changed."""
        changed = False
        for info in state.values():
            if info.get("status") == "running":
                info["status"] = "interrupted"
                info["error"] = error_message
                info["completed_at"] = time.time()
                changed = True
        return changed

    def _recover_stale_tasks(self):
        """On server start, mark any 'running' tasks as interrupted (no live asyncio.Task backing them)."""
        state = self._load_state()
        if self._mark_running_interrupted(state, "Server restarted while this step was running."):
            self._save_state(state)

    # ── Queries ────────────────────────────────────────────────────

    def get_step_status(self, step_id: str) -> dict:
        return self._load_state().get(step_id, {
            "status": "pending",
            "progress": "",
            "error": None,
            "result_data": None,
        })

    def get_all_statuses(self) -> dict:
        return self._load_state()

    def is_step_running(self, step_id: str) -> bool:
        return self.get_step_status(step_id).get("status") == "running"

    def is_step_completed(self, step_id: str) -> bool:
        return self.get_step_status(step_id).get("status") == "completed"

    def has_live_task(self, step_id: str) -> bool:
        """Check whether a real asyncio.Task is currently running for this step."""
        task = self._tasks.get(step_id)
        return task is not None and not task.done()

    # ── Task lifecycle ─────────────────────────────────────────────

    def mark_step_starting(self, step_id: str):
        """Immediately persist 'running' status so the polling timer never shows stale data."""
        self._update_step(
            step_id,
            status="running",
            progress="Starting...",
            error=None,
            result_data=None,
            started_at=time.time(),
            completed_at=None,
        )

    def mark_step_failed(self, step_id: str, error_msg: str):
        """Mark a step as failed (e.g. when task creation itself throws)."""
        self._update_step(
            step_id,
            status="failed",
            error=error_msg,
            completed_at=time.time(),
        )

    def mark_running_as_interrupted(self):
        """On graceful shutdown, mark every 'running' step as interrupted in
        pipeline_state.json so the next start never sees a step stuck 'running'
        (same transition as _recover_stale_tasks, which still backstops the
        next start if this hook never ran). Does not cancel the asyncio tasks
        themselves - a draining run can still complete its work."""
        state = self._load_state()
        if self._mark_running_interrupted(state, "Server stopped while this step was running."):
            self._save_state(state)

    def start_async_generator_task(self, step_id: str, async_gen) -> tuple[bool, str]:
        """Fire-and-forget an async generator as a background asyncio.Task.

        The generator is drained to completion regardless of browser state.
        Returns (started, user_message).
        """
        if self.has_live_task(step_id):
            return False, f"'{step_id}' is already running."

        if not self.is_step_running(step_id):
            self._update_step(
                step_id,
                status="running",
                progress="Starting...",
                error=None,
                result_data=None,
                started_at=time.time(),
                completed_at=None,
            )

        task = asyncio.create_task(self._consume_async_gen(step_id, async_gen))
        self._tasks[step_id] = task
        return True, "Task started in background. You can close the browser and come back later."

    async def _consume_async_gen(self, step_id: str, async_gen):
        """Drain an async generator, persisting each yielded string as progress."""
        try:
            last_output = None
            async for output in async_gen:
                if isinstance(output, str):
                    last_output = output
                    self._update_step(step_id, progress=output)
            self._update_step(
                step_id,
                status="completed",
                progress=last_output or "Completed",
                completed_at=time.time(),
            )
        except Exception as e:
            traceback.print_exc()
            self._update_step(
                step_id,
                status="failed",
                error=str(e),
                completed_at=time.time(),
            )
        finally:
            self._tasks.pop(step_id, None)

    def set_result_data(self, step_id: str, data: dict):
        """Attach result metadata (e.g. output file path) to a step."""
        state = self._load_state()
        if step_id in state:
            state[step_id]["result_data"] = data
            self._save_state(state)

    def reset_step(self, step_id: str):
        self._update_step(
            step_id,
            status="pending",
            progress="",
            error=None,
            result_data=None,
            started_at=None,
            completed_at=None,
        )

    def store_metadata(self, key: str, data: dict):
        """Store arbitrary metadata (e.g. book info) in the pipeline state file."""
        state = self._load_state()
        state[key] = data
        self._save_state(state)

    def get_metadata(self, key: str) -> dict:
        """Retrieve arbitrary metadata from the pipeline state file."""
        return self._load_state().get(key, {})

    def reset_all(self):
        self._save_state({})
        for task in self._tasks.values():
            task.cancel()
        self._tasks.clear()
