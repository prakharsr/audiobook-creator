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
"""

import os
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
}


def _reset_run_state():
    RUN["counters"] = {"pass1": 0, "pass2": 0, "consolidation": 0}
    RUN["crash_pass1_at"] = None
    RUN["crash_pass2_at"] = None
    RUN["crash_consolidation_at"] = None
    RUN["systemic_error_at"] = None
    RUN["flush_every"] = 1
    RUN["max_batch_tokens"] = 50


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
        )
        yield f"Consolidated '{name}' ({len(done)}/{len(targets)} total)"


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
