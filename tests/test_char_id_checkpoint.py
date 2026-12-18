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

Offline test for the resumable character-identification checkpoint.

Drives the real entry point (identify_characters_and_output_book_to_jsonl) against
the real two-pass pipeline, with only the two leaf LLM functions and the tokenizer
monkeypatched (the repo has no pytest; this is a standalone assert script).

Run from the repo root:  .venv/bin/python tests/test_char_id_checkpoint.py

Cases:
  1. Full fresh run           - jsonl == total items, meta complete, exact call counts
  2. Interrupt mid-Pass 2     - resume; no dialogue LLM call re-done, no duplicates
  3. Interrupt mid-Pass 1     - resume; Pass 1 batches == total - done
  4. Torn trailing jsonl line - dropped, exactly that item re-done, clean final file
  5. Book text change         - checkpoint rejected, fresh re-run
  6. Unflushed tail (fsync N) - resume from a durable-but-shorter prefix, no duplicates
  7. Systemic LLM failure     - connection error mid-Pass 2 STOPS the run (step
                                 ends failed, not swallowed to "unknown"); a
                                 healthy resume continues from the checkpoint
                                 with no duplicates
  8. Corrupt prefix rejected  - a parseable-but-wrong jsonl line (corrupt data,
                                 not a torn write) invalidates the checkpoint ->
                                 fresh re-run, not a resume
  9. Interrupt mid-consolidation - resume skips already-consolidated characters,
                                 finishes the rest, then Pass 2 runs to completion
 10. Content failure exhausts the retry budget - the batch is recorded as
                                 FAILED (never complete), the failure reaches the
                                 step log, and the run continues to a complete jsonl
 11. Resume retries a recorded failure and redoes downstream - a mid-Pass-1
                                 crash precedes the resume; the retry re-asks
                                 exactly the failed batch, clears it, and (map
                                 changed) re-consolidates + re-runs Pass 2 from empty
 12. Retry recovers on a later attempt - one overflow error then success:
                                 exactly 2 attempts, batch not recorded
 13. Systemic failure inside Pass 1 stops the run - re-raised without retry
                                 or recording (Pass 1 side of case 7's guarantee)
 14. Recovered-but-empty retry triggers no redo - map unchanged:
                                 consolidation stays complete, Pass 2 resumes
                                 from the full prefix with zero new calls
 15. Connection error mid-consolidation - the REAL stage saves every completed
                                 character, re-raises the systemic error (never
                                 swallows it), and a resume re-asks only the rest
"""

import os
import re
import sys
import json
import shutil
import asyncio

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import utils.character_extraction_llm as cel
import identify_characters_and_output_book_to_jsonl as entry
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
import openai
import httpx


class SimulatedCrash(Exception):
    """Raised by a fake LLM function to simulate an interruption mid-run."""


# Mutable run state shared by the fake LLM functions. Reset before every run so
# each run's counters start at zero (the module objects are shared across cases).
RUN = {
    "counters": {"pass1": 0, "pass2": 0, "consolidation": 0},
    "crash_pass1_at": None,   # raise on this completed-call count (None = never)
    "crash_pass2_at": None,
    "crash_consolidation_at": None,  # raise when this many characters are already done
    "systemic_error_at": None,  # case 7: the speaker-call count at which the
                                 # stub Agent raises the systemic endpoint error
    "flush_every": 1,
    "max_batch_tokens": 50,
    # Cases 10-14 drive the REAL extract_character_info_from_batch through
    # BatchExtractionAgentStub: attempts counted per batch identity, the
    # failure script per identity, the canned characters a retry recovers, and
    # the done-frontier value whose save crashes (a mid-Pass-1 interruption).
    "attempts": {},
    "batch_behaviors": {},
    "canned_names": {},
    "crash_pass1_done_at": None,
}

# Originals to restore after monkeypatching.
_ORIG = {
    "extract_character_info_from_batch": cel.extract_character_info_from_batch,
    "identify_speaker_for_dialogue_matching_only": cel.identify_speaker_for_dialogue_matching_only,
    "consolidate_character_descriptions": cel.consolidate_character_descriptions,
    "count_tokens": cel.count_tokens,
    "Agent": cel.Agent,
    "MAX_BATCH_TOKENS": cel.MAX_BATCH_TOKENS,
    "CHAR_ID_CHECKPOINT_FLUSH_EVERY": cel.CHAR_ID_CHECKPOINT_FLUSH_EVERY,
    "CHAR_ID_BATCH_RETRY_BASE_DELAY_S": cel.CHAR_ID_BATCH_RETRY_BASE_DELAY_S,
    "CHAR_ID_BATCH_RETRY_MAX_DELAY_S": cel.CHAR_ID_BATCH_RETRY_MAX_DELAY_S,
}


def _reset_run_state():
    RUN["counters"] = {"pass1": 0, "pass2": 0, "consolidation": 0}
    RUN["crash_pass1_at"] = None
    RUN["crash_pass2_at"] = None
    RUN["crash_consolidation_at"] = None
    RUN["systemic_error_at"] = None
    RUN["flush_every"] = 1
    RUN["max_batch_tokens"] = 50
    RUN["attempts"] = {}
    RUN["batch_behaviors"] = {}
    RUN["canned_names"] = {}
    RUN["crash_pass1_done_at"] = None


async def fake_pass1(batch_lines, character_map, async_openai_client, model_name, book_text="", fingerprint=""):
    """Module-level so case 7 can reuse it (Pass 1 stays canned; the systemic
    failure happens in Pass 2). Two canned characters so the consolidation
    stage has more than one target (case 9)."""
    if RUN["crash_pass1_at"] is not None and RUN["counters"]["pass1"] == RUN["crash_pass1_at"]:
        _crash()
    RUN["counters"]["pass1"] += 1
    def _entry(name):
        return {"name": name, "age": "adult", "gender": "female",
                "gender_score": 5, "description": "test",
                "age_description": "adult", "personality_traits": ["neutral"],
                "speaking_style": "neutral"}
    return ({name: _entry(name) for name in ("testchar", "testchar2")}, {})


async def fake_consolidate(character_map, checkpoint, async_openai_client, model_name, fingerprint):
    """Offline stand-in for the consolidation stage with the SAME resume
    contract as the real one: rewrites each non-pseudo character's
    description, skips names already in the checkpoint's consolidation_done,
    and checkpoints per completed character (same meta fields)."""
    targets = [k for k in character_map if k not in ("narrator", "unknown")]
    done = set(checkpoint.get("consolidation_done", [])) if checkpoint else set()
    meta = checkpoint if checkpoint else cel._load_char_id_meta()
    for name in targets:
        if name in done:
            continue
        if RUN["crash_consolidation_at"] is not None and len(done) == RUN["crash_consolidation_at"]:
            _crash()
        RUN["counters"]["consolidation"] += 1
        character_map[name]["description"] = f"consolidated identity of {name}"
        done.add(name)
        cel.save_char_id_checkpoint(
            fingerprint,
            pass1_done_batches=meta.get("pass1_done_batches", 0),
            pass1_total_batches=meta.get("pass1_total_batches", 0),
            pass1_complete=meta.get("pass1_complete", True),
            character_map=character_map,
            consolidation_done=list(done),
            consolidation_complete=(len(done) == len(targets)),
            # Mirrors the real resume contract: consolidation saves carry the
            # recorded failed batches through, or they would be erased.
            pass1_failed_batches=meta.get("pass1_failed_batches", []),
        )
        yield f"Consolidated '{name}' ({len(done)}/{len(targets)} total)"

    # Persist the terminal state even when the loop had nothing to do (an
    # empty target set still completes) - mirrors the real stage's contract.
    if not (checkpoint and checkpoint.get("consolidation_complete")):
        cel.save_char_id_checkpoint(
            fingerprint,
            pass1_done_batches=meta.get("pass1_done_batches", 0),
            pass1_total_batches=meta.get("pass1_total_batches", 0),
            pass1_complete=meta.get("pass1_complete", True),
            character_map=character_map,
            consolidation_done=list(done),
            consolidation_complete=(len(done) == len(targets)),
            pass1_failed_batches=meta.get("pass1_failed_batches", []),
        )


async def fake_pass2(dialogue_line, context_before, context_after, character_map,
                     async_openai_client, model_name):
    """Module-level so case 7's resume run can use it (healthy LLM)."""
    if RUN["crash_pass2_at"] is not None and RUN["counters"]["pass2"] == RUN["crash_pass2_at"]:
        _crash()
    RUN["counters"]["pass2"] += 1
    return "testchar"


def fake_count_tokens(text):
    # Word count: deterministic per process, offline. count_tokens only drives
    # Pass 1 batch boundaries and the Pass 2 context budget, so a stable
    # substitute keeps the run reproducible without a tokenizer / network.
    return len(text.split())


# ── Cases 10-14: the REAL Pass 1 batch function under a stub Agent ──────────

def _batch_identities(text):
    """One identity per Pass 1 batch, in batch order: the smallest sentence
    number in the batch (make_book's lines carry unique numbers and batches
    partition the lines, so the identity is a stable per-batch key). Mirrors
    the stub's prompt parsing."""
    identities = []
    for _, _, batch in cel.compute_pass1_batches(cel.preprocess_text_into_lines(text)):
        nums = [int(m) for m in re.findall(r"sentence number (\d+)", "\n".join(batch))]
        identities.append(min(nums) if nums else -1)
    return identities


def _canned_extraction_result(names):
    """A CharacterExtractionResult for the stub Agent's success path. The
    default is empty (a batch that extracts nothing); named characters INSERT
    - in these cases the map holds only the pseudo entries (or one far-away
    name), so the finder yields zero candidates and no disambiguation Agent
    call is made."""
    characters = []
    for name in names:
        kwargs = {
            "operation": "insert",
            "name": name,
            "age": "adult",
            "gender": "female",
            "description": f"offline stub character {name}",
            "age_description": "adult",
            "personality_traits": ["neutral"],
            "speaking_style": "neutral",
        }
        if cel._INCLUDE_REASONING_FIELDS:
            kwargs["reason"] = "offline stub extraction"
        characters.append(cel.CharacterInfo(**kwargs))
    return cel.CharacterExtractionResult(characters=characters)


class _StubRunResult:
    """Stands in for a pydantic-ai RunResult on the stub Agent's success path
    (the REAL batch fn consumes .usage() and .output)."""
    input_tokens = 1
    output_tokens = 1
    total_tokens = 2

    def __init__(self, output):
        self._output = output

    def usage(self):
        return self

    @property
    def output(self):
        return self._output


class BatchExtractionAgentStub:
    """Stands in for pydantic-ai's Agent at the Pass 1 extraction boundary
    (cases 10-14): the REAL extract_character_info_from_batch runs (its retry
    loop is under test), this stub is its LLM boundary. It identifies the
    batch by the smallest sentence number in the prompt, counts attempts per
    identity, and follows the RUN script: "fail" (every attempt raises a
    content-level 400), "overflow_once" (the first attempt raises a
    context-overflow 400), "systemic" (a 5xx). Successes return the canned
    (default empty) extraction result."""

    def __init__(self, *args, **kwargs):
        pass

    async def run(self, user_prompt):
        nums = [int(m) for m in re.findall(r"sentence number (\d+)", user_prompt)]
        identity = min(nums) if nums else -1
        attempts = RUN["attempts"].get(identity, 0) + 1
        RUN["attempts"][identity] = attempts
        behavior = RUN["batch_behaviors"].get(identity)
        if behavior == "systemic":
            raise ModelHTTPError(500, "offline-systemic-test", b"")
        if behavior == "fail":
            raise ModelHTTPError(400, "offline-content-test", b"stub content failure after agent retries")
        if behavior == "overflow_once" and attempts == 1:
            raise ModelHTTPError(400, "offline-overflow-test", b"exceed_context_size")
        return _StubRunResult(_canned_extraction_result(RUN["canned_names"].get(identity, ())))


def _use_real_batch_fn_with_stub_agent():
    """Cases 10-14 drive the REAL extract_character_info_from_batch with the
    stub Agent as its LLM boundary; Pass 2, consolidation and the tokenizer
    stay faked, and the retry-delay knobs go to ~0 so the backoff sleeps are
    instant."""
    cel.extract_character_info_from_batch = _ORIG["extract_character_info_from_batch"]
    cel.Agent = BatchExtractionAgentStub
    cel.CHAR_ID_BATCH_RETRY_BASE_DELAY_S = 0.0
    cel.CHAR_ID_BATCH_RETRY_MAX_DELAY_S = 0.0


def _install_fakes():
    """Patch the leaf LLM functions (Pass 1, Pass 2, consolidation), the
    tokenizer, and the two tunables on the pipeline module so the run is fully
    offline and deterministic."""
    cel.extract_character_info_from_batch = fake_pass1
    cel.identify_speaker_for_dialogue_matching_only = fake_pass2
    cel.consolidate_character_descriptions = fake_consolidate
    cel.count_tokens = fake_count_tokens
    cel.MAX_BATCH_TOKENS = RUN["max_batch_tokens"]
    cel.CHAR_ID_CHECKPOINT_FLUSH_EVERY = RUN["flush_every"]


def _restore_fakes():
    cel.extract_character_info_from_batch = _ORIG["extract_character_info_from_batch"]
    cel.identify_speaker_for_dialogue_matching_only = _ORIG["identify_speaker_for_dialogue_matching_only"]
    cel.consolidate_character_descriptions = _ORIG["consolidate_character_descriptions"]
    cel.count_tokens = _ORIG["count_tokens"]
    cel.Agent = _ORIG["Agent"]
    cel.MAX_BATCH_TOKENS = _ORIG["MAX_BATCH_TOKENS"]
    cel.CHAR_ID_CHECKPOINT_FLUSH_EVERY = _ORIG["CHAR_ID_CHECKPOINT_FLUSH_EVERY"]
    cel.CHAR_ID_BATCH_RETRY_BASE_DELAY_S = _ORIG["CHAR_ID_BATCH_RETRY_BASE_DELAY_S"]
    cel.CHAR_ID_BATCH_RETRY_MAX_DELAY_S = _ORIG["CHAR_ID_BATCH_RETRY_MAX_DELAY_S"]


def _crash():
    """Abort a fake LLM call mid-run.

    There is deliberately no kill -9 mode here. The driver runs the pipeline in this same process,
    so `os._exit(1)` inside a fake call would end the guard itself - no tally, and `_test_tmp`
    left behind - and until a case runs the pipeline in a child process nothing can simulate the
    signal. What a hard kill actually leaves on disk is a shorter durable prefix, and that is case
    6's subject (the fsync-every-N case), so the state a SIGKILL would produce is measured here by
    the flush knob rather than by killing the process. A real hard-kill case needs a child-process
    runner: the parent launches this file with a crash armed, then checks the checkpoint on disk.
    """
    raise SimulatedCrash()


def make_book(n_lines=50):
    """A deterministic synthetic book: alternating pure-narration and pure-dialogue
    lines, ending on a dialogue line (so the last item is dialogue for case 4).
    Pure lines map 1:1 to preprocessed items, so item count == line count."""
    lines = []
    for i in range(n_lines):
        if i % 2 == 0:
            lines.append(f"Narration sentence number {i} describing the quiet scene.")
        else:
            lines.append(f'"Dialogue sentence number {i} spoken out loud."')
    return "\n".join(lines)


def _temp_dir(name):
    d = os.path.join(REPO_ROOT, "_test_tmp", name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    return d


def _read_jsonl(path="speaker_attributed_book.jsonl"):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    return [line for line in raw.split("\n") if line.strip()]


def _read_meta():
    path = "char_id_checkpoint.json"
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


async def _drive(text, force_fresh=False):
    """Drive the entry point, collecting yields. Returns (yields, crashed)."""
    yields = []
    crashed = False
    try:
        async for y in entry.identify_characters_and_output_book_to_jsonl(text, force_fresh=force_fresh):
            yields.append(y)
    except SimulatedCrash:
        crashed = True
    return yields, crashed


def _expected_lines(text):
    return [item["content"] for item in cel.preprocess_text_into_lines(text)]


def _verify_jsonl(text, label):
    """Assert the jsonl is complete, ordered, valid, and duplicate-free."""
    lines = _read_jsonl()
    assert lines is not None, f"[{label}] jsonl missing"
    expected = _expected_lines(text)
    assert len(lines) == len(expected), f"[{label}] jsonl has {len(lines)} lines, expected {len(expected)}"
    parsed = []
    for ln in lines:
        obj = json.loads(ln)  # raises if any line is torn/corrupt
        parsed.append(obj["line"])
    assert parsed == expected, f"[{label}] jsonl 'line' sequence does not match expected items"
    assert len(set(parsed)) == len(parsed), f"[{label}] jsonl contains duplicate lines"


def _fresh_case_dir(name):
    os.chdir(_temp_dir(name))


def case_full_fresh_run():
    """Case 1: a full fresh run produces a complete jsonl and an exact call count."""
    _fresh_case_dir("case1")
    text = make_book(50)
    asyncio_run(_run_fresh_full(text))


async def _run_fresh_full(text):
    yields, crashed = await _drive(text, force_fresh=False)
    assert not crashed, "[case1] unexpected crash"
    assert yields[0].startswith("Starting fresh"), f"[case1] mode={yields[0]!r}"

    total_batches = len(cel.compute_pass1_batches(cel.preprocess_text_into_lines(text)))
    total_dialogue = sum(1 for it in cel.preprocess_text_into_lines(text) if it["type"] == "dialogue")

    assert RUN["counters"]["pass1"] == total_batches, \
        f"[case1] pass1 calls {RUN['counters']['pass1']} != batches {total_batches}"
    assert RUN["counters"]["pass2"] == total_dialogue, \
        f"[case1] pass2 calls {RUN['counters']['pass2']} != dialogue {total_dialogue}"

    meta = _read_meta()
    assert meta is not None, "[case1] meta missing"
    assert meta["pass1_complete"] is True, "[case1] meta not marked complete"
    # The consolidation stage completed: every non-pseudo character is done.
    assert meta["consolidation_complete"] is True, "[case1] consolidation not marked complete"
    assert set(meta["consolidation_done"]) == {"testchar", "testchar2"}, \
        f"[case1] consolidation_done={meta['consolidation_done']}"

    _verify_jsonl(text, "case1")


def case_interrupt_pass2():
    """Case 2: interrupt mid-Pass 2, then resume. No dialogue LLM call is re-done."""
    _fresh_case_dir("case2")
    text = make_book(50)
    items = cel.preprocess_text_into_lines(text)
    total_dialogue = sum(1 for it in items if it["type"] == "dialogue")
    crash_at = total_dialogue // 2
    assert crash_at > 0 and crash_at < total_dialogue, "[case2] bad crash point"

    # Run 1: fresh, crashes at the crash_at-th completed dialogue call.
    RUN["crash_pass2_at"] = crash_at
    asyncio_run(_drive(text, force_fresh=False))
    run1_pass2 = RUN["counters"]["pass2"]
    assert run1_pass2 == crash_at, f"[case2] run1 pass2={run1_pass2}, expected {crash_at}"

    # Run 2: resume. Should continue from the jsonl prefix and finish.
    _reset_run_state()
    RUN["crash_pass2_at"] = None
    yields2, crashed2 = asyncio_run(_drive(text, force_fresh=False))
    assert not crashed2, "[case2] resume crashed"
    assert yields2[0].startswith("Resuming Pass 2"), f"[case2] resume mode={yields2[0]!r}"

    # The resume does exactly the remaining dialogue lines (no re-do): the
    # cross-run total across both runs equals the total dialogue count.
    total_dialogue = sum(1 for it in items if it["type"] == "dialogue")
    run2_pass2 = RUN["counters"]["pass2"]
    assert run2_pass2 == total_dialogue - crash_at, \
        f"[case2] resumed pass2 calls {run2_pass2} != remaining {total_dialogue - crash_at}"
    assert run1_pass2 + run2_pass2 == total_dialogue, \
        f"[case2] cross-run dialogue calls {run1_pass2 + run2_pass2} != total {total_dialogue} (re-do!)"

    _verify_jsonl(text, "case2")


def case_interrupt_pass1():
    """Case 3: interrupt mid-Pass 1, then resume. Pass 1 batches == total - done."""
    _fresh_case_dir("case3")
    text = make_book(50)
    items = cel.preprocess_text_into_lines(text)
    total_batches = len(cel.compute_pass1_batches(items))
    crash_at = max(1, total_batches // 2)
    assert crash_at < total_batches, "[case3] bad crash point"

    # Run 1: fresh, crashes at the crash_at-th completed batch.
    RUN["crash_pass1_at"] = crash_at
    asyncio_run(_drive(text, force_fresh=False))
    assert RUN["counters"]["pass1"] == crash_at, f"[case3] run1 pass1={RUN['counters']['pass1']}, expected {crash_at}"

    meta = _read_meta()
    assert meta is not None, "[case3] meta missing after interrupt"
    assert meta["pass1_done_batches"] == crash_at, f"[case3] meta done={meta['pass1_done_batches']}, expected {crash_at}"
    assert meta["pass1_complete"] is False, "[case3] meta should be incomplete"
    # Consolidation never ran: the meta carries the empty/incomplete defaults.
    assert meta["consolidation_done"] == [] and meta["consolidation_complete"] is False, \
        "[case3] consolidation state should be untouched while Pass 1 is incomplete"

    # Run 2: resume. Pass 1 should run only the remaining batches.
    _reset_run_state()
    yields2, crashed2 = asyncio_run(_drive(text, force_fresh=False))
    assert not crashed2, "[case3] resume crashed"
    assert yields2[0].startswith("Resuming Pass 1"), f"[case3] resume mode={yields2[0]!r}"
    assert RUN["counters"]["pass1"] == total_batches - crash_at, \
        f"[case3] resumed pass1 calls {RUN['counters']['pass1']} != remaining {total_batches - crash_at}"

    _verify_jsonl(text, "case3")


def case_torn_trailing_line():
    """Case 4: a torn trailing jsonl line is dropped and exactly that item re-done."""
    _fresh_case_dir("case4")
    text = make_book(50)

    # Full fresh run first.
    asyncio_run(_drive(text, force_fresh=False))
    _verify_jsonl(text, "case4-before")

    total_items = len(cel.preprocess_text_into_lines(text))
    # Corrupt: keep N-1 full lines, then a torn JSON fragment (mid-write power cut).
    lines = _read_jsonl()
    assert len(lines) == total_items, f"[case4] pre-corrupt jsonl {len(lines)} != {total_items}"
    torn = json.dumps({"speaker": "testchar", "line": '"Dialogue sentence number 49 spoken out loud."'})
    torn_fragment = torn[: len(torn) // 2]  # a partial JSON line
    with open("speaker_attributed_book.jsonl", "w", encoding="utf-8") as f:
        for ln in lines[:-1]:
            f.write(ln + "\n")
        f.write(torn_fragment)  # no trailing newline -> torn trailing line

    # Resume: the torn item (the last, a dialogue line) is re-done exactly once.
    _reset_run_state()
    yields2, crashed2 = asyncio_run(_drive(text, force_fresh=False))
    assert not crashed2, "[case4] resume crashed"
    assert yields2[0].startswith("Resuming Pass 2"), f"[case4] resume mode={yields2[0]!r}"
    # Pass 1 is complete (skipped, zero calls); only the last item is re-attributed.
    assert RUN["counters"]["pass1"] == 0, f"[case4] pass1 calls {RUN['counters']['pass1']}, expected 0"
    assert RUN["counters"]["pass2"] == 1, f"[case4] pass2 calls {RUN['counters']['pass2']}, expected 1"

    _verify_jsonl(text, "case4")


def case_book_text_change():
    """Case 5: changing the book text invalidates the checkpoint -> fresh re-run."""
    _fresh_case_dir("case5")
    text_a = make_book(50)
    text_b = make_book(40)

    # Run 1: full run on text A.
    asyncio_run(_drive(text_a, force_fresh=False))
    _verify_jsonl(text_a, "case5-a")

    # Run 2: different text, not forced fresh. The fingerprint mismatch must force
    # a fresh run (checkpoint cleared, full re-run of text B).
    _reset_run_state()
    yields2, crashed2 = asyncio_run(_drive(text_b, force_fresh=False))
    assert not crashed2, "[case5] run2 crashed"
    assert yields2[0].startswith("Starting fresh"), f"[case5] expected fresh, mode={yields2[0]!r}"

    items_b = cel.preprocess_text_into_lines(text_b)
    total_batches_b = len(cel.compute_pass1_batches(items_b))
    total_dialogue_b = sum(1 for it in items_b if it["type"] == "dialogue")
    assert RUN["counters"]["pass1"] == total_batches_b, \
        f"[case5] pass1 {RUN['counters']['pass1']} != B batches {total_batches_b}"
    assert RUN["counters"]["pass2"] == total_dialogue_b, \
        f"[case5] pass2 {RUN['counters']['pass2']} != B dialogue {total_dialogue_b}"

    _verify_jsonl(text_b, "case5")


def case_unflushed_tail():
    """Case 6: with fsync-every-N, resume from a durable-but-shorter prefix.

    Simulates the durable state after a power cut (the last un-fsynced items are
    lost): a completed jsonl truncated to a multiple of the flush interval, then a
    resume that re-does exactly the lost tail with no duplicates."""
    _fresh_case_dir("case6")
    text = make_book(50)
    RUN["flush_every"] = 3
    n = RUN["flush_every"]

    # Run 1: full fresh run (fsync every 3 items).
    asyncio_run(_drive(text, force_fresh=False))
    _verify_jsonl(text, "case6-before")
    total_items = len(cel.preprocess_text_into_lines(text))
    lines = _read_jsonl()
    assert len(lines) == total_items, f"[case6] jsonl {len(lines)} != {total_items}"

    # Truncate to the durable prefix: the largest multiple of n at or below the
    # number of lines (the last (n-1) items were never fsynced -> lost).
    durable = (len(lines) // n) * n
    assert durable < len(lines), "[case6] need a non-empty lost tail"
    with open("speaker_attributed_book.jsonl", "w", encoding="utf-8") as f:
        for ln in lines[:durable]:
            f.write(ln + "\n")

    # Run 2: resume. Only the lost tail is re-attributed.
    _reset_run_state()
    RUN["flush_every"] = 3
    yields2, crashed2 = asyncio_run(_drive(text, force_fresh=False))
    assert not crashed2, "[case6] resume crashed"
    assert yields2[0].startswith("Resuming Pass 2"), f"[case6] resume mode={yields2[0]!r}"
    # Pass 1 complete (skipped). The lost tail items are dialogue/narrator; the ones
    # re-done are exactly (total - durable). Count only the dialogue re-calls.
    lost = total_items - durable
    expected_pass2 = sum(
        1 for it in cel.preprocess_text_into_lines(text)[durable:] if it["type"] == "dialogue"
    )
    assert RUN["counters"]["pass1"] == 0, f"[case6] pass1 {RUN['counters']['pass1']}, expected 0"
    assert RUN["counters"]["pass2"] == expected_pass2, \
        f"[case6] pass2 {RUN['counters']['pass2']} != expected tail dialogue {expected_pass2}"
    assert lost >= 1, "[case6] lost tail should be non-empty"

    _verify_jsonl(text, "case6")


class _FakeRunResult:
    """Stands in for a pydantic-ai RunResult on the stub Agent's success path
    (the REAL speaker fn consumes .usage() and .output.speaker.value)."""
    input_tokens = 1
    output_tokens = 1
    total_tokens = 2

    def usage(self):
        return self

    @property
    def output(self):
        class _Match:
            speaker = type("Sp", (), {"value": "testchar"})
            reasoning = "stub match (offline systemic-failure test)"
        return _Match()


class SystemicAgentStub:
    """Stands in for pydantic-ai's Agent at case 7's LLM boundary. Successful
    speaker calls return a canned match; at RUN['systemic_error_at'] the
    endpoint 'dies' with the production-shaped error (pydantic-ai wraps a dead
    endpoint in a ModelAPIError that is NOT a ModelHTTPError)."""

    def __init__(self, *args, **kwargs):
        pass

    async def run(self, user_prompt):
        if RUN["systemic_error_at"] is not None and RUN["counters"]["pass2"] == RUN["systemic_error_at"]:
            raise ModelAPIError(model_name="systemic-test", message="Connection error.")
        RUN["counters"]["pass2"] += 1
        return _FakeRunResult()


async def _drive_via_runner(text, force_fresh=False):
    """Drive the entry point through the REAL PipelineTaskRunner (the app's
    user-visible path: mark starting, start task, consume). Returns the step
    status after the task reaches its terminal state."""
    from utils.background_task_runner import PipelineTaskRunner
    step = "character_identification"
    runner = PipelineTaskRunner()
    runner.mark_step_starting(step)
    ok, msg = runner.start_async_generator_task(
        step, entry.identify_characters_and_output_book_to_jsonl(text, force_fresh=force_fresh))
    assert ok, f"[case7] task not started: {msg}"
    await runner._tasks[step]  # the live task; awaiting it is the app's poll path
    return runner.get_step_status(step)


def case_systemic_llm_failure_stops_run():
    """Case 7: a systemic LLM failure (connection error) mid-Pass 2 STOPS the
    run - the step ends failed (the error is NOT swallowed into "unknown") and
    a healthy resume continues from the checkpoint with no duplicates."""
    _fresh_case_dir("case7")
    text = make_book(50)
    items = cel.preprocess_text_into_lines(text)
    total_dialogue = sum(1 for it in items if it["type"] == "dialogue")
    total_batches = len(cel.compute_pass1_batches(items))
    k = total_dialogue // 2  # speaker calls completed before the endpoint "dies"
    assert 0 < k < total_dialogue, "[case7] bad stop point"

    # -- The classifier itself (unit tier, per the error taxonomy) --
    req = httpx.Request("POST", "http://localhost:1234/v1/chat/completions")
    assert cel.is_systemic_llm_failure(ModelAPIError(model_name="m", message="Connection error.")) is True, \
        "[case7] ModelAPIError (transport wrap) must be systemic"
    assert cel.is_systemic_llm_failure(ModelHTTPError(500, "m", b"")) is True, \
        "[case7] HTTP 500 must be systemic"
    assert cel.is_systemic_llm_failure(ModelHTTPError(503, "m", b"")) is True, \
        "[case7] HTTP 503 must be systemic"
    assert cel.is_systemic_llm_failure(openai.APIConnectionError(request=req)) is True, \
        "[case7] openai connection error must be systemic"
    assert cel.is_systemic_llm_failure(openai.APITimeoutError(request=req)) is True, \
        "[case7] openai timeout must be systemic"
    assert cel.is_systemic_llm_failure(ModelHTTPError(400, "m", b"exceed_context_size")) is False, \
        "[case7] HTTP 400 (context overflow) must NOT be systemic"
    assert cel.is_systemic_llm_failure(Exception("schema validation failed")) is False, \
        "[case7] content-level errors must NOT be systemic"

    # -- Run 1: the REAL speaker fn runs (so its outer except executes); the
    # stub Agent is the LLM boundary. Driven via the real runner, as the app
    # drives it.
    RUN["systemic_error_at"] = k
    cel.identify_speaker_for_dialogue_matching_only = _ORIG["identify_speaker_for_dialogue_matching_only"]
    cel.Agent = SystemicAgentStub

    status = asyncio_run(_drive_via_runner(text, force_fresh=False))
    assert status["status"] == "failed", \
        f"[case7] step status={status['status']!r}, expected 'failed' (the run must STOP)"

    # The endpoint died at the k+1-th speaker call: exactly 2k+1 items (the
    # narrator + dialogue lines up to and before that call) are in the jsonl -
    # nothing after the failure was appended, so it was NOT swallowed.
    assert RUN["counters"]["pass1"] == total_batches, "[case7] Pass 1 must have completed"
    assert RUN["counters"]["pass2"] == k, \
        f"[case7] run1 completed speaker calls {RUN['counters']['pass2']} != {k}"
    prefix_lines = _read_jsonl()
    assert prefix_lines is not None, "[case7] jsonl missing after the stop"
    expected_prefix = 2 * k + 1
    assert len(prefix_lines) == expected_prefix, \
        f"[case7] jsonl after stop has {len(prefix_lines)} lines, expected {expected_prefix}"

    # The stop leaves a resumable checkpoint (what the Resume button uses).
    ckpt = cel.load_char_id_checkpoint(text, entry.model_name)
    assert ckpt is not None, "[case7] checkpoint not resumable after a systemic stop"
    assert ckpt["pass1_complete"] is True, "[case7] Pass 1 must be complete in the checkpoint"
    assert len(ckpt["line_map_prefix"]) == expected_prefix, \
        f"[case7] line_map_prefix has {len(ckpt['line_map_prefix'])} entries, expected {expected_prefix}"

    # -- Run 2: the endpoint is back (healthy fake); resume from the checkpoint.
    _reset_run_state()
    RUN["systemic_error_at"] = None
    cel.identify_speaker_for_dialogue_matching_only = fake_pass2
    cel.Agent = _ORIG["Agent"]

    yields2, crashed2 = asyncio_run(_drive(text, force_fresh=False))
    assert not crashed2, "[case7] resume crashed"
    assert yields2[0].startswith("Resuming Pass 2"), f"[case7] resume mode={yields2[0]!r}"

    # No work re-done: cross-run completed speaker calls == total dialogue
    # lines, and the stop point is resumed exactly (the failed line redone once).
    run2_pass2 = RUN["counters"]["pass2"]
    assert run2_pass2 == total_dialogue - k, \
        f"[case7] resumed pass2 calls {run2_pass2} != remaining {total_dialogue - k}"
    assert RUN["counters"]["pass1"] == 0, "[case7] Pass 1 must be skipped on resume"
    assert k + run2_pass2 == total_dialogue, \
        f"[case7] cross-run speaker calls {k + run2_pass2} != total {total_dialogue} (re-do!)"

    _verify_jsonl(text, "case7")


def case_corrupt_prefix_rejected():
    """Case 8: a parseable-but-wrong jsonl line (corrupt data, not a torn write)
    invalidates the checkpoint -> fresh re-run, not a resume."""
    _fresh_case_dir("case8")
    text = make_book(50)

    # Full fresh run first (valid jsonl + complete meta).
    asyncio_run(_drive(text, force_fresh=False))
    _verify_jsonl(text, "case8-before")

    total_items = len(cel.preprocess_text_into_lines(text))
    lines = _read_jsonl()
    assert len(lines) == total_items, f"[case8] pre-corrupt jsonl {len(lines)} != {total_items}"

    # Corrupt a MIDDLE line to a parseable JSON value that is not a
    # {"speaker", "line"} dict. This is corrupt data (we are the sole writer),
    # distinct from a torn trailing line (which fails to parse).
    mid = total_items // 2
    with open("speaker_attributed_book.jsonl", "w", encoding="utf-8") as f:
        for i, ln in enumerate(lines):
            if i == mid:
                f.write("999\n")  # a JSON scalar, not a {"speaker", "line"} dict
            else:
                f.write(ln + "\n")

    # Resume attempt: the fingerprint matches (same book) and Pass 1 is
    # complete, but the corrupt prefix makes load_char_id_checkpoint return
    # None -> the entry point clears state and starts fresh.
    _reset_run_state()
    yields2, crashed2 = asyncio_run(_drive(text, force_fresh=False))
    assert not crashed2, "[case8] run crashed"
    assert yields2[0].startswith("Starting fresh"), \
        f"[case8] corrupt prefix must force a fresh run, mode={yields2[0]!r}"

    # Full re-run: Pass 1 redone (all batches) and Pass 2 redone (all dialogue).
    items = cel.preprocess_text_into_lines(text)
    total_batches = len(cel.compute_pass1_batches(items))
    total_dialogue = sum(1 for it in items if it["type"] == "dialogue")
    assert RUN["counters"]["pass1"] == total_batches, \
        f"[case8] pass1 {RUN['counters']['pass1']} != {total_batches} (fresh re-run)"
    assert RUN["counters"]["pass2"] == total_dialogue, \
        f"[case8] pass2 {RUN['counters']['pass2']} != {total_dialogue} (fresh re-run)"

    _verify_jsonl(text, "case8")


def case_interrupt_consolidation():
    """Case 9: interrupt mid-consolidation. Pass 1 is complete and the checkpoint
    carries a partial consolidation_done; the resume skips the done characters,
    consolidates only the rest (no LLM re-call), then runs Pass 2 to completion."""
    _fresh_case_dir("case9")
    text = make_book(50)
    targets = ["testchar", "testchar2"]

    # Run 1: fresh, crashes when 1 character is already consolidated.
    RUN["crash_consolidation_at"] = 1
    asyncio_run(_drive(text, force_fresh=False))
    meta = _read_meta()
    assert meta is not None, "[case9] meta missing after interrupt"
    assert meta["pass1_complete"] is True, "[case9] Pass 1 must be complete"
    assert len(meta["consolidation_done"]) == 1, \
        f"[case9] consolidation_done={meta['consolidation_done']}, expected 1 name"
    assert meta["consolidation_complete"] is False, "[case9] consolidation should be incomplete"
    assert meta["consolidation_done"][0] in targets, "[case9] done name must be a target"

    # Run 2: resume. Skips the done character, consolidates exactly the rest,
    # then runs Pass 1 (skipped, zero calls) and Pass 2 (all dialogue).
    _reset_run_state()
    yields2, crashed2 = asyncio_run(_drive(text, force_fresh=False))
    assert not crashed2, "[case9] resume crashed"
    assert yields2[0].startswith("Resuming description consolidation"), \
        f"[case9] resume mode={yields2[0]!r}"
    assert RUN["counters"]["consolidation"] == 1, \
        f"[case9] resumed consolidation calls {RUN['counters']['consolidation']} != 1 (re-do of the done character)"
    assert RUN["counters"]["pass1"] == 0, "[case9] Pass 1 must be skipped on resume"
    total_dialogue = sum(1 for it in cel.preprocess_text_into_lines(text) if it["type"] == "dialogue")
    assert RUN["counters"]["pass2"] == total_dialogue, \
        f"[case9] pass2 {RUN['counters']['pass2']} != total dialogue {total_dialogue}"

    meta2 = _read_meta()
    assert meta2["consolidation_complete"] is True, "[case9] consolidation must end complete"
    assert set(meta2["consolidation_done"]) == set(targets), "[case9] all targets must be done"

    _verify_jsonl(text, "case9")


def case_content_failure_recorded_and_surfaced():
    """Case 10: a content-level failure exhausts the bounded retry budget; the
    batch is recorded as FAILED (never complete), the failure reaches the step
    log as a yielded message, and the run continues to a complete jsonl."""
    _fresh_case_dir("case10")
    _use_real_batch_fn_with_stub_agent()
    text = make_book(50)
    identities = _batch_identities(text)
    total_batches = len(identities)
    k = 2  # the failing batch's 0-based index
    assert k < total_batches, "[case10] book too small"
    RUN["batch_behaviors"][identities[k]] = "fail"

    yields, crashed = asyncio_run(_drive(text, force_fresh=False))
    assert not crashed, "[case10] unexpected crash"

    # Exactly the bounded budget for the failing batch, one attempt for the rest.
    assert RUN["attempts"][identities[k]] == cel.CHAR_ID_BATCH_MAX_ATTEMPTS, \
        f"[case10] failing batch attempts {RUN['attempts'][identities[k]]} != {cel.CHAR_ID_BATCH_MAX_ATTEMPTS}"
    for ident in identities:
        if ident != identities[k]:
            assert RUN["attempts"][ident] == 1, \
                f"[case10] batch {ident} attempts {RUN['attempts'][ident]} != 1"

    # Recorded as failed - never as complete - with the loop finished.
    meta = _read_meta()
    assert meta["pass1_failed_batches"] == [k], \
        f"[case10] pass1_failed_batches={meta['pass1_failed_batches']}, expected [{k}]"
    assert meta["pass1_complete"] is True, "[case10] the loop finished: degrade-and-continue"
    assert meta["pass1_done_batches"] == total_batches, "[case10] done frontier"

    # Surfaced: the failure message, the durable end-of-run summary, and the
    # entry point's completion message (the last progress string in the UI).
    assert any(
        isinstance(y, str) and f"batch {k + 1}/{total_batches} failed" in y for y in yields
    ), "[case10] no failure message yielded"
    assert any(
        isinstance(y, str) and y.startswith("Character identification finished")
        and "failed Pass 1 batch" in y for y in yields
    ), "[case10] no end-of-run failure summary"
    assert isinstance(yields[-1], str) and "failed Pass 1 batch" in yields[-1], \
        f"[case10] completion message must carry the note, got {yields[-1]!r}"

    _verify_jsonl(text, "case10")


def case_resume_retries_failure_and_redoes_downstream():
    """Case 11: a fresh run records batch k as failed and then crashes mid-Pass
    1; the resume re-asks exactly batch k, clears it from the failed list, and
    - the recovered character changed the map - re-consolidates and re-runs
    Pass 2 from empty."""
    _fresh_case_dir("case11")
    _use_real_batch_fn_with_stub_agent()
    text = make_book(50)
    items = cel.preprocess_text_into_lines(text)
    identities = _batch_identities(text)
    total_batches = len(identities)
    total_dialogue = sum(1 for it in items if it["type"] == "dialogue")
    k = 2
    assert k + 1 < total_batches, "[case11] need a batch after the failure"

    # Run 1: batch k fails (recorded), the next batch succeeds, and the save
    # at the following done frontier crashes (a mid-Pass-1 interruption).
    RUN["batch_behaviors"][identities[k]] = "fail"
    RUN["crash_pass1_done_at"] = k + 2
    orig_save = cel.save_char_id_checkpoint

    def crash_on_done_save(fingerprint, **kwargs):
        if RUN["crash_pass1_done_at"] is not None \
                and kwargs.get("pass1_done_batches") == RUN["crash_pass1_done_at"]:
            _crash()
        return orig_save(fingerprint, **kwargs)

    try:
        cel.save_char_id_checkpoint = crash_on_done_save
        _, crashed1 = asyncio_run(_drive(text, force_fresh=False))
    finally:
        cel.save_char_id_checkpoint = orig_save
    assert crashed1, "[case11] run 1 must crash mid-Pass 1"

    assert RUN["attempts"][identities[k]] == cel.CHAR_ID_BATCH_MAX_ATTEMPTS, \
        "[case11] the failing batch must exhaust the budget before the crash"
    meta = _read_meta()
    assert meta["pass1_failed_batches"] == [k], \
        f"[case11] pass1_failed_batches={meta['pass1_failed_batches']}, expected [{k}]"
    assert meta["pass1_done_batches"] == k + 1, \
        f"[case11] done frontier {meta['pass1_done_batches']} != {k + 1} (the failure record)"
    assert meta["pass1_complete"] is False, "[case11] Pass 1 must be incomplete at the crash"

    # Run 2: resume. The retry of batch k succeeds and recovers one character.
    _reset_run_state()
    RUN["canned_names"][identities[k]] = ("alice",)
    yields2, crashed2 = asyncio_run(_drive(text, force_fresh=False))
    assert not crashed2, "[case11] resume crashed"
    assert yields2[0].startswith("Resuming: 1 failed Pass 1 batch(es)"), \
        f"[case11] resume mode={yields2[0]!r}"

    # The resume re-asks exactly batch k (one attempt - it succeeds), the
    # batches after the crash point run once each, and the batches before k
    # stay skipped (zero attempts).
    assert RUN["attempts"].get(identities[k]) == 1, \
        f"[case11] retried batch attempts {RUN['attempts'].get(identities[k])} != 1"
    for ident in identities[k + 1:]:
        assert RUN["attempts"][ident] == 1, f"[case11] batch {ident} attempts != 1"
    for ident in identities[:k]:
        assert ident not in RUN["attempts"], f"[case11] skipped batch {ident} must not be re-asked"

    meta2 = _read_meta()
    assert meta2["pass1_failed_batches"] == [], "[case11] the retry must clear the record"
    assert meta2["pass1_done_batches"] == total_batches and meta2["pass1_complete"] is True, \
        "[case11] done frontier must end complete"

    # Redo fired (the recovered character changed the map): consolidation
    # re-ran and Pass 2 re-attributed every dialogue line from empty.
    assert RUN["counters"]["consolidation"] >= 1, \
        f"[case11] consolidation calls {RUN['counters']['consolidation']} != >= 1 (redo)"
    assert RUN["counters"]["pass2"] == total_dialogue, \
        f"[case11] pass2 calls {RUN['counters']['pass2']} != {total_dialogue} (redo from empty)"
    _verify_jsonl(text, "case11")


def case_retry_recovers_on_later_attempt():
    """Case 12: a retry recovers on a later attempt (one context-overflow
    error, then success): exactly 2 attempts for the batch, and it is not
    recorded as failed."""
    _fresh_case_dir("case12")
    _use_real_batch_fn_with_stub_agent()
    text = make_book(50)
    identities = _batch_identities(text)
    k = 2
    RUN["batch_behaviors"][identities[k]] = "overflow_once"

    yields, crashed = asyncio_run(_drive(text, force_fresh=False))
    assert not crashed, "[case12] unexpected crash"
    assert RUN["attempts"][identities[k]] == 2, \
        f"[case12] attempts {RUN['attempts'][identities[k]]} != 2 (one overflow, then success)"
    meta = _read_meta()
    assert meta["pass1_failed_batches"] == [], \
        f"[case12] pass1_failed_batches={meta['pass1_failed_batches']}, expected []"
    assert meta["pass1_complete"] is True and meta["pass1_done_batches"] == len(identities), \
        "[case12] the run must finish complete"
    assert not any(isinstance(y, str) and y.startswith("Pass 1: batch") for y in yields), \
        "[case12] a recovered batch must not yield a failure message"
    assert isinstance(yields[-1], str) and yields[-1].startswith("Character Identification Completed."), \
        f"[case12] completion message={yields[-1]!r}"
    _verify_jsonl(text, "case12")


async def _drive_collect_error(text):
    """Drive the entry point collecting yields, returning (yields, error)
    instead of letting the exception escape the asyncio.run call."""
    yields = []
    error = None
    try:
        async for y in entry.identify_characters_and_output_book_to_jsonl(text, force_fresh=False):
            yields.append(y)
    except Exception as e:
        error = e
    return yields, error


def case_systemic_failure_from_pass1_stops_run():
    """Case 13: a systemic endpoint failure inside Pass 1 re-raises without
    retry or recording and stops the run - the Pass 1 side of case 7's
    guarantee."""
    _fresh_case_dir("case13")
    _use_real_batch_fn_with_stub_agent()
    text = make_book(50)
    identities = _batch_identities(text)
    k = 2
    assert k < len(identities), "[case13] book too small"
    RUN["batch_behaviors"][identities[k]] = "systemic"

    yields, error = asyncio_run(_drive_collect_error(text))

    assert isinstance(error, ModelHTTPError) and error.status_code == 500, \
        f"[case13] expected the 5xx to re-raise, got {error!r}"
    assert RUN["attempts"][identities[k]] == 1, \
        "[case13] a systemic failure must not be retried"
    meta = _read_meta()
    assert meta["pass1_done_batches"] == k, \
        f"[case13] done frontier {meta['pass1_done_batches']} != {k} (batches before the failure)"
    assert meta["pass1_failed_batches"] == [], \
        "[case13] nothing recorded - the run stopped, it did not degrade"
    assert not any(isinstance(y, str) and y.startswith("Pass 1: batch") for y in yields), \
        "[case13] no failure message - the error re-raised instead"


def case_recovered_but_empty_retry_triggers_no_redo():
    """Case 14: a resumed retry of a recorded failure succeeds but extracts
    nothing - the map is unchanged, so consolidation stays complete and Pass 2
    resumes from the full prefix with zero new dialogue calls."""
    _fresh_case_dir("case14")
    _use_real_batch_fn_with_stub_agent()
    text = make_book(50)
    identities = _batch_identities(text)
    total_batches = len(identities)
    total_items = len(cel.preprocess_text_into_lines(text))
    k = 2

    # Run 1: batch k fails and is recorded; the run completes degraded.
    RUN["batch_behaviors"][identities[k]] = "fail"
    _, crashed1 = asyncio_run(_drive(text, force_fresh=False))
    assert not crashed1, "[case14] run 1 crashed"
    meta = _read_meta()
    assert meta["pass1_failed_batches"] == [k], "[case14] the failure must be recorded"
    assert meta["pass1_complete"] is True, "[case14] degrade-and-continue: Pass 1 complete"
    assert meta["consolidation_complete"] is True, "[case14] consolidation must be complete"
    jsonl_before = _read_jsonl()
    assert len(jsonl_before) == total_items, "[case14] jsonl incomplete after run 1"

    # Run 2: resume; the retry succeeds with zero characters (the default).
    _reset_run_state()
    yields2, crashed2 = asyncio_run(_drive(text, force_fresh=False))
    assert not crashed2, "[case14] resume crashed"
    assert yields2[0].startswith("Resuming: 1 failed Pass 1 batch(es)"), \
        f"[case14] resume mode={yields2[0]!r}"
    assert RUN["attempts"].get(identities[k]) == 1, "[case14] the retry must be re-asked once"

    # No redo: the map is unchanged, consolidation stays complete and Pass 2
    # makes zero new dialogue calls.
    assert RUN["counters"]["consolidation"] == 0, \
        f"[case14] consolidation calls {RUN['counters']['consolidation']} != 0"
    assert RUN["counters"]["pass2"] == 0, \
        f"[case14] pass2 calls {RUN['counters']['pass2']} != 0"

    # The retry succeeded, so the record clears; and the checkpoint stays
    # consistent for a later resume (the done frontier not rewound below the
    # total by the retry's save).
    meta2 = _read_meta()
    assert meta2["pass1_failed_batches"] == [], "[case14] the successful retry must clear the record"
    assert meta2["pass1_done_batches"] == total_batches and meta2["pass1_complete"] is True, \
        "[case14] the done frontier must not rewind"
    assert meta2["consolidation_complete"] is True, "[case14] consolidation state must survive"
    assert _read_jsonl() == jsonl_before, "[case14] jsonl must be unchanged"
    assert isinstance(yields2[-1], str) and yields2[-1].startswith("Character Identification Completed."), \
        f"[case14] completion message={yields2[-1]!r}"


def case_systemic_connection_error_mid_consolidation_is_resumable():
    """Case 15: an LLM connection error (systemic) during consolidation stops the
    run with every completed character saved; the error re-raises (never
    swallowed), and a resume re-asks only the remaining characters. Drives the
    REAL consolidate_character_descriptions with the Agent boundary stubbed -
    case 9 pins the resume mechanics through the fake stage; this case pins the
    real stage's systemic re-raise and per-character saves."""
    _fresh_case_dir("case15")
    cel.consolidate_character_descriptions = _ORIG["consolidate_character_descriptions"]

    def _entry(name):
        return {"name": name, "age": "adult", "gender": "female",
                "gender_score": 5, "description": f"accumulated scenes of {name}",
                "age_description": "adult", "personality_traits": ["neutral"],
                "speaking_style": "neutral"}

    class _ConsolOutput:
        def __init__(self, description):
            self.description = description

    character_map = {
        "narrator": _entry("narrator"), "unknown": _entry("unknown"),
        "alice": _entry("alice"), "bob": _entry("bob"), "carol": _entry("carol"),
    }
    asked = []
    fail_bob = True

    class ConsolidationAgentStub:
        """Stands in for pydantic-ai's Agent at the consolidation LLM boundary:
        alice succeeds, bob raises a connection error (systemic), carol is never
        reached in the failed run; after the flip, bob and carol succeed."""

        def __init__(self, *args, **kwargs):
            pass

        async def run(self, user_prompt):
            who = next((n for n in ("alice", "bob", "carol") if n in user_prompt), "?")
            asked.append(who)
            if fail_bob and who == "bob":
                raise openai.APIConnectionError(
                    request=httpx.Request("POST", "http://offline-stub/v1/chat/completions"))
            return _StubRunResult(_ConsolOutput(f"final identity of {who}"))

    cel.Agent = ConsolidationAgentStub
    client = openai.AsyncOpenAI(base_url="http://offline-stub/v1", api_key="test")

    # As production leaves it: Pass 1 complete, meta on disk, consolidation not run.
    cel.save_char_id_checkpoint(
        "test-fp",
        pass1_done_batches=5,
        pass1_total_batches=5,
        pass1_complete=True,
        character_map=character_map,
    )

    async def _drive_consolidation(cm, cp):
        collected = []
        error = None
        try:
            async for u in cel.consolidate_character_descriptions(
                    cm, cp, client, "test-model", "test-fp"):
                collected.append(u)
        except Exception as e:
            error = e
        return collected, error

    yields, error = asyncio_run(_drive_consolidation(character_map, None))

    # The connection error re-raised (systemic), never swallowed or degraded.
    assert isinstance(error, openai.APIConnectionError), \
        f"[case15] expected the connection error to re-raise, got {error!r}"
    assert asked == ["alice", "bob"], f"[case15] asked={asked}, expected ['alice', 'bob']"
    assert yields[0].startswith("Consolidating character descriptions: 3 of 3 remaining."), \
        f"[case15] first yield={yields[0]!r}"

    # Every completed character is saved; the failed one keeps its accumulated
    # description; the run stopped mid-stage.
    meta = _read_meta()
    assert meta["consolidation_done"] == ["alice"], \
        f"[case15] consolidation_done={meta['consolidation_done']}, expected ['alice']"
    assert meta["consolidation_complete"] is False, "[case15] the run stopped mid-stage"
    assert meta["pass1_complete"] is True and meta["pass1_failed_batches"] == [], \
        "[case15] Pass 1 state must be carried through the consolidation save"
    assert character_map["alice"]["description"] == "final identity of alice"
    assert character_map["bob"]["description"] == "accumulated scenes of bob", \
        "[case15] the character that failed must keep its accumulated description"

    # Resume: only the remaining characters are re-asked; none of the completed
    # work is redone, nothing is dropped.
    fail_bob = False
    asked.clear()
    resumed_checkpoint = _read_meta()
    cm_resume = resumed_checkpoint["character_map"]
    yields2, error2 = asyncio_run(_drive_consolidation(cm_resume, resumed_checkpoint))

    assert error2 is None, f"[case15] resume crashed: {error2!r}"
    assert asked == ["bob", "carol"], f"[case15] asked={asked}, expected ['bob', 'carol']"
    assert yields2[0].startswith("Consolidating character descriptions: 2 of 3 remaining."), \
        f"[case15] resume first yield={yields2[0]!r}"
    meta2 = _read_meta()
    assert set(meta2["consolidation_done"]) == {"alice", "bob", "carol"}, \
        f"[case15] consolidation_done={meta2['consolidation_done']}"
    assert meta2["consolidation_complete"] is True, "[case15] resume must finish the stage"
    assert cm_resume["bob"]["description"] == "final identity of bob"
    assert cm_resume["carol"]["description"] == "final identity of carol"
    assert cm_resume["alice"]["description"] == "final identity of alice", \
        "[case15] the completed character must not be redone"
    assert any("Consolidated 'bob' (2/3 total)" in y for y in yields2 if isinstance(y, str))
    assert any("Consolidated 'carol' (3/3 total)" in y for y in yields2 if isinstance(y, str))


def asyncio_run(coro):
    return asyncio.run(coro)


CASES = [
    ("1 full fresh run", case_full_fresh_run),
    ("2 interrupt mid-Pass 2", case_interrupt_pass2),
    ("3 interrupt mid-Pass 1", case_interrupt_pass1),
    ("4 torn trailing jsonl line", case_torn_trailing_line),
    ("5 book text change", case_book_text_change),
    ("6 unflushed tail (fsync N)", case_unflushed_tail),
    ("7 systemic LLM failure stops run", case_systemic_llm_failure_stops_run),
    ("8 corrupt prefix rejected", case_corrupt_prefix_rejected),
    ("9 interrupt mid-consolidation", case_interrupt_consolidation),
    ("10 content failure recorded and surfaced", case_content_failure_recorded_and_surfaced),
    ("11 resume retries failure, redoes downstream", case_resume_retries_failure_and_redoes_downstream),
    ("12 retry recovers on later attempt", case_retry_recovers_on_later_attempt),
    ("13 systemic failure inside Pass 1 stops run", case_systemic_failure_from_pass1_stops_run),
    ("14 empty retry triggers no redo", case_recovered_but_empty_retry_triggers_no_redo),
    ("15 connection error mid-consolidation is resumable", case_systemic_connection_error_mid_consolidation_is_resumable),
]


def main():
    if not __debug__:
        raise SystemExit("run this file without -O: its cases are `assert` statements, "
                         "which an optimising interpreter strips out")
    # Install fakes for the whole test run; restore on exit.
    _install_fakes()
    results = []
    try:
        for label, fn in CASES:
            _reset_run_state()
            try:
                fn()
                results.append((label, True, None))
                print(f"PASS  {label}")
            except Exception as e:
                results.append((label, False, e))
                print(f"FAIL  {label}: {e}")
            finally:
                _restore_fakes()
                _install_fakes()  # re-patch for the next case
                # Clean up the case's temp dir artifacts between cases.
    finally:
        _restore_fakes()
        shutil.rmtree(os.path.join(REPO_ROOT, "_test_tmp"), ignore_errors=True)

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\n{passed}/{len(results)} cases passed")
    if passed != len(results):
        for label, ok, e in results:
            if not ok:
                print(f"  FAILED: {label}: {e}")
        sys.exit(1)
    print("All checkpoint test cases passed.")


if __name__ == "__main__":
    main()
