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

Offline test for the parallel (gender-split) voice design generation.

Drives the real entry point (utils.voice_design_generation.generate_voice_designs)
against temp map + jsonl fixtures, with only the leaf LLM function
(generate_voice_design_for_character) monkeypatched (the repo has no pytest;
this is a standalone assert script).

Run from the repo root:  .venv/bin/python tests/test_voice_design_parallel.py
(the six cases are registered in `CASES`; the driver prints one line per case and an
`N/N cases passed` tally and exits 1 on any failure, the shape its five siblings print)

Cases:
  1. All designs generated & written back to the character map
  2. Same-gender context: each call sees exactly the same-gender designs
     generated earlier in its chain, in chain order, with no cross-gender
     entries (the context the differentiation prompt relies on)
  3. Cross-gender concurrency: a male and a female call are in flight
     simultaneously (the point of the change)
  4. Concurrency bound: in-flight LLM calls never exceed the semaphore cap (2)
  5. Failure isolation: one character's LLM failure (raised and returned-None
     variants) is skipped with a message, the rest complete, the map is still
     written for the survivors, and later same-gender context skips the failure
  6. Single-gender book: one chain, no cross-gender overlap, sequential
     context intact
"""

import asyncio
import json
import os
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import utils.voice_design_generation as vd
from utils.llm_settings import VOICE_DESIGN_LLM_MAX_PARALLEL_REQUESTS_BATCH_SIZE

# --- Mutable run state shared by the fake LLM. Reset (by replacement, from the
# defaults below) before every case so each case's counters start at zero.
RUN_DEFAULTS = {
    "fail_name": None,       # name to simulate a failure for (None = never)
    "fail_mode": "raise",    # "raise" (LLM error) or "none" (returns None)
    "sleep_s": 0.05,         # simulated per-call latency so chains overlap
    "in_flight": {"male": 0, "female": 0, "other": 0},
    "max_total_in_flight": 0,
    "overlaps_both_genders": False,
    "seen": [],              # [(char_name, [copy of existing_voices at call start])]
}
RUN = {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v)
       for k, v in RUN_DEFAULTS.items()}


def _gender_key(char_info):
    g = (char_info.get("gender") or "unknown").strip().lower()
    return g if g in ("male", "female") else "other"


async def fake_generate_for_character(char_name, char_info, dialogue_samples,
                                      existing_voices, async_openai_client,
                                      model_name, book_fingerprint=""):
    g = _gender_key(char_info)
    RUN["seen"].append((char_name, list(existing_voices)))
    RUN["in_flight"][g] += 1
    RUN["max_total_in_flight"] = max(RUN["max_total_in_flight"], sum(RUN["in_flight"].values()))
    if RUN["in_flight"]["male"] > 0 and RUN["in_flight"]["female"] > 0:
        RUN["overlaps_both_genders"] = True
    try:
        await asyncio.sleep(RUN["sleep_s"])
        if char_name == RUN["fail_name"]:
            if RUN["fail_mode"] == "raise":
                raise RuntimeError(f"simulated LLM failure for '{char_name}'")
            return None
        return f"A {g if g != 'other' else 'male'} voice for {char_name} (test)"
    finally:
        RUN["in_flight"][g] -= 1


# Install the fake for the whole run; the production call is never reached.
vd.generate_voice_design_for_character = fake_generate_for_character


def reset_run(**overrides):
    global RUN
    RUN = {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v)
           for k, v in RUN_DEFAULTS.items()}
    RUN.update(overrides)


def make_fixtures(tmpdir, chars):
    """chars: list of (lowercase_name, gender). Returns (map_path, jsonl_path)."""
    map_path = os.path.join(tmpdir, "character_gender_map.json")
    data = {
        "legend": {"gender": "male/female", "age": "age category"},
        "scores": {
            name: {
                "name": name, "gender": gender, "age": "adult",
                "age_description": "adult", "description": "test character",
                "personality_traits": ["calm"], "speaking_style": "measured",
            }
            for name, gender in chars
        },
    }
    with open(map_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)

    jsonl_path = os.path.join(tmpdir, "speaker_attributed_book.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for name, _ in chars:
            f.write(json.dumps({
                "speaker": name,
                "line": "a moderately long line of dialogue used for the voice sample reference",
            }) + "\n")
    return map_path, jsonl_path


def drive(map_path, jsonl_path):
    async def _go():
        updates = []
        async for update in vd.generate_voice_designs(None, "fake-model", map_path, jsonl_path):
            updates.append(update)
        return updates
    return asyncio.run(_go())


def read_map(map_path):
    with open(map_path, encoding="utf-8") as f:
        return json.load(f)["scores"]


def assert_context_is_same_gender_prefix(seen, gender, chars):
    """For every call to a character of this gender, existing_voices must equal
    exactly the earlier same-gender designs, in chain (sorted) order."""
    def expected_design(n):
        return f"A {gender} voice for {n} (test)"
    expected_order = sorted(n for n, g in chars if g == gender)
    calls = [ev for ev in seen if dict(chars).get(ev[0]) == gender]
    assert [ev[0] for ev in calls] == expected_order, \
        f"chain order not preserved: {[ev[0] for ev in calls]} != {expected_order}"
    for i, (name, existing) in enumerate(calls):
        expected = [(n, gender, expected_design(n)) for n in expected_order[:i]]
        assert existing == expected, \
            f"context mismatch for '{name}':\n  got      {existing}\n  expected {expected}"


MIXED_CHARS = [
    ("harry", "male"), ("ron", "male"), ("draco", "male"),
    ("hermione", "female"), ("ginny", "female"),
]
MALE_ONLY_CHARS = [("harry", "male"), ("ron", "male"), ("draco", "male")]


def case_1_all_generated():
    reset_run()
    with tempfile.TemporaryDirectory() as tmpdir:
        map_path, jsonl_path = make_fixtures(tmpdir, MIXED_CHARS)
        updates = drive(map_path, jsonl_path)
        scores = read_map(map_path)
        assert all(scores[n].get("voice_design_instruction") for n, _ in MIXED_CHARS), \
            "not all characters got a voice_design_instruction written back"
        assert any("Voice design generation complete" in u for u in updates), \
            "no completion update yielded"
        assert len(RUN["seen"]) == len(MIXED_CHARS), "LLM call count != character count"


def case_2_same_gender_context():
    reset_run()
    with tempfile.TemporaryDirectory() as tmpdir:
        map_path, jsonl_path = make_fixtures(tmpdir, MIXED_CHARS)
        drive(map_path, jsonl_path)
        assert_context_is_same_gender_prefix(RUN["seen"], "male", MIXED_CHARS)
        assert_context_is_same_gender_prefix(RUN["seen"], "female", MIXED_CHARS)


def case_3_cross_gender_concurrency():
    reset_run()
    with tempfile.TemporaryDirectory() as tmpdir:
        map_path, jsonl_path = make_fixtures(tmpdir, MIXED_CHARS)
        drive(map_path, jsonl_path)
        assert RUN["overlaps_both_genders"], \
            "no male/female calls ran in flight simultaneously - no parallelism"


def case_4_concurrency_bound():
    reset_run()
    with tempfile.TemporaryDirectory() as tmpdir:
        map_path, jsonl_path = make_fixtures(tmpdir, MIXED_CHARS)
        drive(map_path, jsonl_path)
        cap = VOICE_DESIGN_LLM_MAX_PARALLEL_REQUESTS_BATCH_SIZE
        assert RUN["max_total_in_flight"] <= cap, \
            f"in-flight {RUN['max_total_in_flight']} exceeded cap {cap}"
        assert RUN["max_total_in_flight"] == min(cap, 2), \
            f"expected peak concurrency {min(cap, 2)}, got {RUN['max_total_in_flight']}"


def case_5_failure_isolation():
    # Male chain order is [draco, harry, ron]; failing 'harry' (middle) checks
    # that a later same-gender call skips the failed character in its context.
    # 5a: raised failure mid-run
    reset_run(fail_name="harry", fail_mode="raise")
    with tempfile.TemporaryDirectory() as tmpdir:
        map_path, jsonl_path = make_fixtures(tmpdir, MIXED_CHARS)
        updates = drive(map_path, jsonl_path)
        scores = read_map(map_path)
        assert any("Error generating design for 'harry'" in u for u in updates), \
            "failure was not surfaced as a progress update"
        assert not scores["harry"].get("voice_design_instruction"), \
            "failed character must not get a design"
        survivors = [n for n, _ in MIXED_CHARS if n != "harry"]
        assert all(scores[n].get("voice_design_instruction") for n in survivors), \
            "a failure must not stop the other characters"
        # later same-gender context must skip the failed character
        ron_ctx = [ev[1] for ev in RUN["seen"] if ev[0] == "ron"][0]
        assert [t[0] for t in ron_ctx] == ["draco"], \
            f"ron's context should be [draco] only (harry failed), got {ron_ctx}"
    # 5b: returned-None failure (female chain order is [ginny, hermione])
    reset_run(fail_name="ginny", fail_mode="none")
    with tempfile.TemporaryDirectory() as tmpdir:
        map_path, jsonl_path = make_fixtures(tmpdir, MIXED_CHARS)
        updates = drive(map_path, jsonl_path)
        scores = read_map(map_path)
        assert any("Warning: no design returned for 'ginny'" in u for u in updates), \
            "None return was not surfaced as a warning update"
        assert not scores["ginny"].get("voice_design_instruction"), \
            "a returned-None failure must not get a design"
        assert all(scores[n].get("voice_design_instruction")
                   for n, _ in MIXED_CHARS if n != "ginny"), \
            "a returned-None failure must not stop the other characters"
        hermione_ctx = [ev[1] for ev in RUN["seen"] if ev[0] == "hermione"][0]
        assert hermione_ctx == [], \
            f"hermione's context should be empty (ginny returned None), got {hermione_ctx}"


def case_6_single_gender():
    reset_run()
    with tempfile.TemporaryDirectory() as tmpdir:
        map_path, jsonl_path = make_fixtures(tmpdir, MALE_ONLY_CHARS)
        drive(map_path, jsonl_path)
        assert not RUN["overlaps_both_genders"], \
            "a single-gender book has no other gender to overlap with"
        assert RUN["max_total_in_flight"] == 1, \
            "a single-gender book must stay fully sequential"
        assert_context_is_same_gender_prefix(RUN["seen"], "male", MALE_ONLY_CHARS)


CASES = [
    ("case 1: every character gets a design written back, one LLM call each",
     case_1_all_generated),
    ("case 2: each call sees exactly the earlier same-gender designs, in order",
     case_2_same_gender_context),
    ("case 3: a male and a female chain are in flight together",
     case_3_cross_gender_concurrency),
    ("case 4: in-flight LLM calls never exceed the semaphore cap",
     case_4_concurrency_bound),
    ("case 5: raised and returned-None failures are isolated, survivors complete",
     case_5_failure_isolation),
    ("case 6: a single-gender book runs one sequential chain",
     case_6_single_gender),
]


def main():
    """Run every case, print one line each, and exit 1 unless all of them passed.

    One try/except per case and a tally, the shape the other five guards print: the
    driver used to call the six cases bare, so the first failure ended the file and a CI
    red showed one traceback where its siblings show `N/N` - the later cases never ran to
    say whether they broke too.

    The cases are `assert` statements, which an optimising interpreter strips: under
    `-O` every case would report ok having compared nothing, so the run refuses rather
    than printing a green tally for a file with no checks in it."""
    if not __debug__:
        raise SystemExit("run this file without -O: its cases are `assert` statements, "
                         "which an optimising interpreter strips out")
    results = []
    for label, fn in CASES:
        try:
            fn()
            results.append((label, True))
            print(f"  ok    {label}")
        except Exception as exc:  # noqa: BLE001 - report every failure, don't mask it
            results.append((label, False))
            print(f"  FAIL  {label}: {exc}")
    passed = sum(1 for _, ok in results if ok)
    print(f"\n{passed}/{len(results)} cases passed")
    if passed != len(results):
        raise SystemExit(1)
    print("All voice design parallel cases passed.")


if __name__ == "__main__":
    main()
