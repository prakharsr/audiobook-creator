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

Offline test for the Step 3 (character identification) button-state derivation
and the checkpoint summary's failed-batch count flag.

Drives the REAL compute_character_ui_state (app) against the REAL
get_char_id_checkpoint_summary (utils.character_extraction_llm) over crafted
checkpoint state in a scratch cwd - no pipeline run, no LLM call. app.py is
imported once with the cwd moved to a scratch dir first, containing its
import-time side effects (the runner instance, the Gradio Blocks build, the
entry module's client construction).

Run from the repo root:  .venv/bin/python tests/test_character_ui_state.py

Cases:
  1. Completed with recorded failed batches - the Resume / Start Fresh row
     shows (the run's recovery is reachable from the app), the label carries
     the failed-batch detail, and the summary reports the count flag
  2. Completed with no recorded failures - plain Identify, row hidden, flag 0
  3. Interrupted with recorded failures - the row shows with the Pass 1 detail
     and the will-retry suffix (pre-existing behaviour, pinned)
  4. Running - both buttons hidden
  5. Failed with no checkpoint - plain Identify
  6. Completed with a stale checkpoint (fingerprint mismatch) - plain Identify
"""

import os
import sys
import json
import time
import shutil

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

_TMP_BASE = os.path.join(REPO_ROOT, "_test_tmp")

# app.py builds the Gradio UI and a runner at import time; move the cwd to a
# scratch dir first so those side effects land there, then import.
os.makedirs(os.path.join(_TMP_BASE, "_import_base"), exist_ok=True)
os.chdir(os.path.join(_TMP_BASE, "_import_base"))

import app
import utils.character_extraction_llm as cel


def _book(n_lines=6):
    """A deterministic synthetic book: alternating narration and dialogue."""
    lines = []
    for i in range(n_lines):
        if i % 2 == 0:
            lines.append(f"Narration sentence number {i} describing the quiet scene.")
        else:
            lines.append(f'"Dialogue sentence number {i} spoken out loud."')
    return "\n".join(lines)


def _case_dir(name):
    d = os.path.join(_TMP_BASE, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    os.chdir(d)


def _write_book(text):
    with open("converted_book.txt", "w", encoding="utf-8") as f:
        f.write(text)


def _write_full_jsonl(text):
    """A complete Pass 2 jsonl (every item attributed), as a completed run leaves."""
    with open("speaker_attributed_book.jsonl", "w", encoding="utf-8") as f:
        for item in cel.preprocess_text_into_lines(text):
            f.write(json.dumps({"speaker": "unknown", "line": item["content"]}) + "\n")


def _write_meta(text, *, done, total, complete, failed, fingerprint_text=None,
               consolidation_complete=True):
    meta = {
        "fingerprint": cel.char_id_fingerprint(
            fingerprint_text if fingerprint_text is not None else text, app.model_name),
        "pass1_done_batches": done,
        "pass1_total_batches": total,
        "pass1_complete": complete,
        "character_map": {"narrator": {}, "unknown": {}},
        "consolidation_done": [],
        "consolidation_complete": consolidation_complete,
        "pass1_failed_batches": failed,
        "updated_at": time.time(),
    }
    with open("char_id_checkpoint.json", "w", encoding="utf-8") as f:
        json.dump(meta, f)


_COMPLETED_WITH_FAILURES_BASE = (
    "[Completed] Character Identification Completed with 1 failed Pass 1 "
    "batch(es) recorded (batch 3): characters from those batches may be "
    "missing, and a resume retries them."
)


def case_completed_with_failures_shows_resume_row():
    """Case 1: a completed run with recorded failed batches gets the row."""
    _case_dir("ui_case1")
    text = _book(6)
    _write_book(text)
    _write_full_jsonl(text)
    _write_meta(text, done=3, total=3, complete=True, failed=[2])

    state = {"character_identification": {"status": "completed"}}
    identify_visible, row_visible, label, char_text = app.compute_character_ui_state(
        state, _COMPLETED_WITH_FAILURES_BASE)

    assert identify_visible is False, \
        "[case1] plain Identify must hide while the resume row shows"
    assert row_visible is True, \
        "[case1] the Resume row must show for a completed run with recorded failures"
    assert label.startswith(app.DEFAULT_RESUME_LABEL), f"[case1] label={label!r}"
    assert "failed Pass 1 batch" in label, \
        f"[case1] label must carry the failed-batch detail: {label!r}"
    assert char_text.startswith(_COMPLETED_WITH_FAILURES_BASE), \
        f"[case1] char_text must keep the step text: {char_text!r}"
    assert "Resume retries the recorded failed batches" in char_text, \
        f"[case1] char_text={char_text!r}"

    summary = cel.get_char_id_checkpoint_summary(app.model_name)
    assert summary is not None and summary["resumable"] is True, f"[case1] summary={summary!r}"
    assert summary["pass1_failed_count"] == 1, \
        f"[case1] flag={summary.get('pass1_failed_count')!r}"


def case_completed_without_failures_plain_identify():
    """Case 2: completed, nothing recorded - the normal next-step UI."""
    _case_dir("ui_case2")
    text = _book(6)
    _write_book(text)
    _write_full_jsonl(text)
    _write_meta(text, done=3, total=3, complete=True, failed=[])

    state = {"character_identification": {"status": "completed"}}
    base = "[Completed] Character Identification Completed."
    identify_visible, row_visible, label, char_text = app.compute_character_ui_state(state, base)

    assert (identify_visible, row_visible) == (True, False), \
        f"[case2] identify={identify_visible} row={row_visible}, expected (True, False)"
    assert label == app.DEFAULT_RESUME_LABEL, f"[case2] label={label!r}"
    assert char_text == base, f"[case2] char_text={char_text!r}"

    summary = cel.get_char_id_checkpoint_summary(app.model_name)
    assert summary["pass1_failed_count"] == 0, \
        f"[case2] flag={summary.get('pass1_failed_count')!r}"


def case_interrupted_with_failures_shows_resume_row():
    """Case 3: interrupted with a recorded failure - pre-existing row behaviour."""
    _case_dir("ui_case3")
    text = _book(6)
    _write_book(text)
    # Pass 1 incomplete: the loader requires an empty jsonl, so none is written.
    _write_meta(text, done=1, total=3, complete=False, failed=[0])

    state = {"character_identification": {"status": "interrupted"}}
    base = "[Interrupted] Character identification in progress."
    identify_visible, row_visible, label, char_text = app.compute_character_ui_state(state, base)

    assert identify_visible is False and row_visible is True, \
        f"[case3] identify={identify_visible} row={row_visible}, expected (False, True)"
    assert "Pass 1: 1/3 batches" in label, f"[case3] label={label!r}"
    assert "1 failed - will retry on resume" in label, f"[case3] label={label!r}"


def case_running_hides_both():
    """Case 4: a live run hides both buttons."""
    _case_dir("ui_case4")
    state = {"character_identification": {"status": "running"}}
    base = "[Running] Character identification in progress."
    identify_visible, row_visible, label, char_text = app.compute_character_ui_state(state, base)

    assert (identify_visible, row_visible) == (False, False), \
        f"[case4] identify={identify_visible} row={row_visible}, expected (False, False)"
    assert label == app.DEFAULT_RESUME_LABEL, f"[case4] label={label!r}"
    assert char_text == base, f"[case4] char_text={char_text!r}"


def case_failed_without_checkpoint_plain_identify():
    """Case 5: a failed step with no checkpoint file falls back to Identify."""
    _case_dir("ui_case5")
    text = _book(4)
    _write_book(text)
    # No meta written.

    state = {"character_identification": {"status": "failed"}}
    base = "[Failed] Character identification failed."
    identify_visible, row_visible, label, char_text = app.compute_character_ui_state(state, base)

    assert (identify_visible, row_visible) == (True, False), \
        f"[case5] identify={identify_visible} row={row_visible}, expected (True, False)"
    assert label == app.DEFAULT_RESUME_LABEL, f"[case5] label={label!r}"
    assert char_text == base, f"[case5] char_text={char_text!r}"


def case_completed_with_stale_checkpoint_plain_identify():
    """Case 6: a completed run whose checkpoint belongs to another book."""
    _case_dir("ui_case6")
    text = _book(6)
    _write_book(text)
    _write_full_jsonl(text)
    # The meta's fingerprint is over a different text -> mismatch -> not resumable.
    _write_meta(text, done=3, total=3, complete=True, failed=[2],
                fingerprint_text="some other book text entirely")

    state = {"character_identification": {"status": "completed"}}
    identify_visible, row_visible, label, char_text = app.compute_character_ui_state(
        state, _COMPLETED_WITH_FAILURES_BASE)

    assert (identify_visible, row_visible) == (True, False), \
        f"[case6] a stale checkpoint must not offer Resume: identify={identify_visible} row={row_visible}"
    assert char_text == _COMPLETED_WITH_FAILURES_BASE, f"[case6] char_text={char_text!r}"


CASES = [
    ("1 completed with failures shows resume row", case_completed_with_failures_shows_resume_row),
    ("2 completed without failures plain identify", case_completed_without_failures_plain_identify),
    ("3 interrupted with failures shows resume row", case_interrupted_with_failures_shows_resume_row),
    ("4 running hides both", case_running_hides_both),
    ("5 failed without checkpoint plain identify", case_failed_without_checkpoint_plain_identify),
    ("6 completed with stale checkpoint plain identify", case_completed_with_stale_checkpoint_plain_identify),
]


def main():
    if not __debug__:
        raise SystemExit("run this file without -O: its cases are `assert` statements, "
                         "which an optimising interpreter strips out")
    results = []
    try:
        for label, fn in CASES:
            try:
                fn()
                results.append((label, True, None))
                print(f"PASS  {label}")
            except Exception as e:
                results.append((label, False, e))
                print(f"FAIL  {label}: {e}")
    finally:
        os.chdir(REPO_ROOT)
        for name in ("_import_base",) + tuple(f"ui_case{i}" for i in range(1, len(CASES) + 1)):
            shutil.rmtree(os.path.join(_TMP_BASE, name), ignore_errors=True)

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\n{passed}/{len(results)} cases passed")
    if passed != len(results):
        for label, ok, e in results:
            if not ok:
                print(f"  FAILED: {label}: {e}")
        sys.exit(1)
    print("All character UI-state test cases passed.")


if __name__ == "__main__":
    main()