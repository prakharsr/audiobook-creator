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

Offline test for the per-batch character name-resolution layer and the
pure book-grounding rename.

No LLM: the only LLM call site (cel.disambiguate_character_name) is
monkeypatched with a canned stub. Drives resolve_and_apply_characters
directly (the test seam) with canned CharacterExtractionResult objects,
and calls ground_character_names directly with synthetic book text.
Standalone assert script (the repo has no pytest).

Run from the repo root:  .venv/bin/python tests/test_character_name_resolution.py

Cases:
  1. INSERT 'ghania', map has 'ghanima'  -> single candidate -> LLM corrects
  2. UPDATE 'letto ii', map {'leto i','leto ii'} -> 2 candidates -> stub picks 'leto ii'
  3. Same two-candidate case, stub returns none (0) -> INSERT new entry + warning
  4. MERGE 'ziarenko javid', map {'javid'} -> containment candidate -> LLM -> strict-superset rename
  5. INSERT 'ziarenko javid', map {'ziarenka valefor'} -> ZERO candidates (multi-token guard)
  6. Exact passthrough: UPDATE 'ghanima' in map -> merged entry, same key
  7. INSERT no candidate -> fresh entry
  8. UPDATE on a name not in the map, no candidates -> INSERT (entry exists) + warning
  9. Grounding: only 'gurney hallick' renamed; the rest no-op
  10. Pass 1 loop grounds the map BEFORE the batch extraction (poisoned key
      from an earlier batch renamed to the book spelling first; the checkpoint
      persisted after the batch carries the grounded map)
  11. Grounding collision: both spellings exist as keys -> info-merge, no overwrite
  12. Single candidate 'zia' near 'alia', LLM matches -> merges (real-name case)
  13. Single candidate 'zia' near 'alia', LLM refuses (0) -> INSERT distinct entry
  14. Disambiguation prompt annotates extracted name + candidates with occurrence counts
  15. INSERT 'zia', map {ziarenka valefor, ziarenko javid, alia} -> 3 candidates
      (2x abbreviation + distance), stub matches 'ziarenka valefor' -> info-merge, no 'zia'
  16. UPDATE 'baron vladimir harkhoven', map {harkonnen, daniel} -> finder zero ->
      whole-map judged, stub matches harkonnen -> merge, no 'harkhoven'
  17. Same UPDATE, stub refuses (0) -> INSERT 'baron vladimir harkhoven' (recoverable escape)
  18. Abbreviation min-length guard: 'jo' (2 chars) -> 0 calls fresh entry; 'javi' -> 1 call ['javid']
  19. Gender score deterministic per (fingerprint, name): pinned seeds + bands (N1)
  20. Resolution seam reproduces the seeded gender score across runs (N1)
  21. (dropped: the voice-design `{age}` draw it pinned is gone - the seeded range
       and `resolve_age_placeholder` were removed with it. The number stays unused so
       the labels of the cases that survive keep matching this list.)
  22. Merge-path gender score is seeded per (fingerprint, name)
  23. Consolidation prompt pins the entry fields; the fingerprint consumes the
       consolidation prompt version (a prompt change invalidates old checkpoints)
  24. The fingerprint hashes the whole model-settings dict, so a timeout move
       invalidates every existing character map (what the docstring states)
  25. The character-ID entry point's client carries no timeout of its own, so the
       request-level value the fingerprint hashes is the only one in effect
"""

import ast
import os
import shutil
import subprocess
import sys
import tempfile
import asyncio

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import utils.character_extraction_llm as cel
import utils.llm_settings as llm_settings
from utils.character_extraction_llm import (
    CharacterExtractionResult,
    CharacterInfo,
    apply_extraction_updates,
    build_consolidation_user_prompt,
    build_disambiguation_user_prompt,
    calculate_gender_score,
    extract_all_characters_from_full_text,
    ground_character_names,
    preprocess_text_into_lines,
    resolve_and_apply_characters,
)


STUB = {"result": None, "calls": 0, "last_args": None}
_ORIG_DISAMBIGUATE = cel.disambiguate_character_name


async def fake_disambiguate(char_name, candidate_keys, character_map, batch_text, book_text, async_openai_client, model_name):
    """Canned same-person answer (the offline stand-in for the LLM call)."""
    STUB["calls"] += 1
    STUB["last_args"] = (char_name, list(candidate_keys))
    return STUB["result"]


def _make_char(**kwargs):
    """Build a CharacterInfo, adding the reason field only when the module
    was loaded with schema reasoning fields enabled."""
    if "reason" in CharacterInfo.model_fields:
        kwargs.setdefault("reason", "canned test extraction")
    return CharacterInfo(**kwargs)


def _pseudo_entries():
    return {
        "narrator": {"name": "narrator", "age": "adult", "gender": "female",
                     "gender_score": 0, "description": "The narrator of the story"},
        "unknown": {"name": "unknown", "age": "adult", "gender": "unknown",
                    "gender_score": 5, "description": "Unknown or ambiguous speaker"},
    }


def _existing_entry(name, age="adult", gender="female"):
    """A known map entry with non-placeholder values the info-merge must keep."""
    return {
        "name": name,
        "age": age,
        "gender": gender,
        "gender_score": 8,
        "description": f"Existing {name} description, longer than any fresh one.",
        "age_description": "mid-40s",
        "personality_traits": ["stern"],
        "speaking_style": "measured",
    }


CANNED_BOOK = "Canned book text that none of the case names appear in."

# N1 pins (cases 19/21): the fixed (fingerprint, name) inputs below must yield these
# exact values in a fresh process too - a regression pin on the seed construction and
# the candidate sets.
PIN_FP, PIN_NAME = "pin-fingerprint", "pin-character"
PIN_SCORES = {
    ("adult", "male"): 1,
    ("adult", "female"): 7,
    ("elderly", "male"): 1,
    ("elderly", "female"): 6,
}


def _resolve(result, character_map, book_text=CANNED_BOOK):
    """Run the resolution seam offline (the LLM call is stubbed; the batch
    text and book text are canned evidence)."""
    return asyncio.run(resolve_and_apply_characters(
        result, character_map, "Canned batch sentence one. Canned batch sentence two.", book_text, None, "canned-model"
    ))


def case1_insert_single_candidate_llm_corrects():
    """Case 1: 'ghania' (1 edit away from known 'ghanima') is a single near
    candidate, so it is decided by the LLM same-person call (Python no longer
    auto-corrects a single candidate on its own)."""
    STUB["result"], STUB["calls"] = "ghanima", 0
    character_map = {**_pseudo_entries(), "ghanima": _existing_entry("ghanima")}
    result = CharacterExtractionResult(characters=[
        _make_char(operation="insert", name="ghania", age="adult", gender="unknown", description="short")
    ])
    updates, renames = _resolve(result, character_map)
    assert STUB["calls"] == 1, f"[case1] a single candidate must reach the LLM ({STUB['calls']} calls)"
    assert STUB["last_args"][0] == "ghania", f"[case1] disambiguated name {STUB['last_args'][0]}"
    assert renames == {}, f"[case1] unexpected renames {renames}"
    assert "ghanima" in updates and "ghania" not in updates, f"[case1] updates keys {list(updates)}"
    assert updates["ghanima"]["name"] == "ghanima", f"[case1] name={updates['ghanima']['name']}"
    # info-merged into the canonical: placeholder values yield to the known ones
    assert updates["ghanima"]["description"].startswith("Existing ghanima"), "[case1] description must keep the existing one"
    assert updates["ghanima"]["personality_traits"] == ["stern"], "[case1] traits must keep the existing ones"


def case2_two_candidates_stub_matches():
    """Case 2: 'letto ii' vs {'leto i','leto ii'} -> disambiguation picks 'leto ii'."""
    STUB["result"], STUB["calls"] = "leto ii", 0
    character_map = {"leto i": _existing_entry("leto i"), "leto ii": _existing_entry("leto ii")}
    result = CharacterExtractionResult(characters=[
        _make_char(operation="update", name="letto ii", age="adult", gender="unknown", description="short")
    ])
    updates, renames = _resolve(result, character_map)
    assert STUB["calls"] == 1, f"[case2] disambiguation calls {STUB['calls']}, expected 1"
    assert STUB["last_args"][0] == "letto ii", f"[case2] disambiguated name {STUB['last_args'][0]}"
    assert set(STUB["last_args"][1]) == {"leto i", "leto ii"}, f"[case2] candidates {STUB['last_args'][1]}"
    assert renames == {}, f"[case2] unexpected renames {renames}"
    assert "leto ii" in updates and "letto ii" not in updates, f"[case2] updates keys {list(updates)}"
    entry = updates["leto ii"]
    assert entry["name"] == "leto ii", f"[case2] name={entry['name']}"
    assert entry["description"].startswith("Existing leto ii"), "[case2] info-merge must keep the existing description"
    assert entry["gender"] == "female", "[case2] info-merge must keep the known gender"


def case3_two_candidates_stub_none_inserts():
    """Case 3: disambiguation says 'none of these' (0) -> INSERT the new entry (never skip)."""
    STUB["result"], STUB["calls"] = None, 0
    character_map = {"leto i": _existing_entry("leto i"), "leto ii": _existing_entry("leto ii")}
    result = CharacterExtractionResult(characters=[
        _make_char(operation="update", name="letto ii", age="adult", gender="unknown", description="short")
    ])
    updates, renames = _resolve(result, character_map)
    assert STUB["calls"] == 1, f"[case3] disambiguation calls {STUB['calls']}, expected 1"
    assert renames == {}, f"[case3] unexpected renames {renames}"
    assert "letto ii" in updates, f"[case3] updates keys {list(updates)}"
    entry = updates["letto ii"]
    assert entry["name"] == "letto ii", f"[case3] name={entry['name']}"
    assert entry["description"] == "short", "[case3] a refused merge INSERTs fresh data (not merged)"
    assert entry["gender_score"] == 5, f"[case3] adult+unknown must be deterministic 5, got {entry['gender_score']}"


def case4_merge_strict_superset_renames():
    """Case 4: MERGE 'ziarenko javid' onto known 'javid' (a single containment
    candidate) is decided by the LLM, and since the extracted name is a strict
    token-superset it renames the entry."""
    STUB["result"], STUB["calls"] = "javid", 0
    character_map = {"javid": _existing_entry("javid")}
    result = CharacterExtractionResult(characters=[
        _make_char(operation="merge", name="ziarenko javid", age="adult", gender="unknown", description="short")
    ])
    updates, renames = _resolve(result, character_map)
    assert STUB["calls"] == 1, f"[case4] a containment candidate must reach the LLM ({STUB['calls']} calls)"
    assert STUB["last_args"] == ("ziarenko javid", ["javid"]), f"[case4] disambiguated {STUB['last_args']}"
    assert renames == {"javid": "ziarenko javid"}, f"[case4] renames {renames}"
    assert list(updates) == ["ziarenko javid"], f"[case4] updates keys {list(updates)}"
    assert updates["ziarenko javid"]["name"] == "ziarenko javid", "[case4] entry name field"
    # applying the batch must land the new key and drop the old one
    apply_extraction_updates(character_map, updates, renames)
    assert "ziarenko javid" in character_map, "[case4] final map missing the new key"
    assert "javid" not in character_map, "[case4] final map must not keep the old key"


def case5_multi_token_guard_zero_candidates():
    """Case 5: 'ziarenko javid' vs 'ziarenka valefor' -> ZERO candidates (the
    single similar token must not match)."""
    STUB["result"], STUB["calls"] = None, 0
    character_map = {"ziarenka valefor": _existing_entry("ziarenka valefor")}
    result = CharacterExtractionResult(characters=[
        _make_char(operation="insert", name="ziarenko javid", age="adult", gender="unknown", description="short")
    ])
    updates, renames = _resolve(result, character_map)
    assert STUB["calls"] == 0, "[case5] zero candidates must never reach the LLM"
    assert renames == {}, f"[case5] unexpected renames {renames}"
    assert list(updates) == ["ziarenko javid"], f"[case5] updates keys {list(updates)}"
    assert updates["ziarenko javid"]["name"] == "ziarenko javid", "[case5] name field"
    # the unrelated character is untouched
    assert "ziarenka valefor" not in updates, "[case5] 'ziarenka valefor' must not be in updates"


def case6_exact_passthrough_update():
    """Case 6: UPDATE on an exact key -> info-merged entry under the same key."""
    STUB["result"], STUB["calls"] = None, 0
    character_map = {"ghanima": _existing_entry("ghanima")}
    result = CharacterExtractionResult(characters=[
        _make_char(operation="update", name="ghanima", age="adult", gender="unknown", description="short")
    ])
    updates, renames = _resolve(result, character_map)
    assert STUB["calls"] == 0, f"[case6] exact match must never reach the LLM ({STUB['calls']} calls)"
    assert renames == {}, f"[case6] unexpected renames {renames}"
    assert list(updates) == ["ghanima"], f"[case6] updates keys {list(updates)}"
    assert updates["ghanima"]["description"].startswith("Existing ghanima"), "[case6] info-merge must keep the existing description"


def case7_insert_no_candidate_fresh_entry():
    """Case 7: INSERT with no candidate at all -> fresh entry, nothing else touched."""
    STUB["result"], STUB["calls"] = None, 0
    character_map = {"daniel": _existing_entry("daniel")}
    result = CharacterExtractionResult(characters=[
        _make_char(operation="insert", name="josephine", age="adult", gender="unknown", description="short")
    ])
    updates, renames = _resolve(result, character_map)
    assert STUB["calls"] == 0, "[case7] zero candidates must never reach the LLM"
    assert renames == {}, f"[case7] unexpected renames {renames}"
    assert list(updates) == ["josephine"], f"[case7] updates keys {list(updates)}"
    entry = updates["josephine"]
    assert entry["name"] == "josephine" and entry["description"] == "short", "[case7] fresh INSERT data"
    assert entry["gender_score"] == 5, f"[case7] adult+unknown must be deterministic 5, got {entry['gender_score']}"


def case8_update_without_candidate_inserts():
    """Case 8: UPDATE on an unknown name with no candidates -> INSERT (never skip)."""
    STUB["result"], STUB["calls"] = None, 0
    character_map = {"daniel": _existing_entry("daniel")}
    result = CharacterExtractionResult(characters=[
        _make_char(operation="update", name="josephine", age="adult", gender="unknown", description="short")
    ])
    updates, renames = _resolve(result, character_map)
    assert "josephine" in updates, f"[case8] the UPDATE must become an INSERT, updates keys {list(updates)}"
    assert "daniel" not in updates, "[case8] the unrelated character must not be touched"
    assert renames == {}, f"[case8] unexpected renames {renames}"


GROUNDING_BOOK = (
    'Gurney Halleck saluted the crowd. '
    '"Assan Tariq," the man said. '
    'The Preacher stood apart. '
    "Leto I sat on the throne and Leto II stood behind him."
)


def case9_grounding_renames_only_typed_names():
    """Case 9: book grounding renames ONLY 'gurney hallick'; the other entries
    all have book occurrences and must be untouched (prefix leniency keeps 'leto i')."""
    character_map = {k: _existing_entry(k) for k in [
        "gurney hallick", "assan tariq", "the preacher", "leto i", "leto ii",
    ]}
    ground_character_names(character_map, GROUNDING_BOOK)
    assert "gurney halleck" in character_map, "[case9] 'gurney hallick' must be renamed"
    assert "gurney hallick" not in character_map, "[case9] the old key must be gone"
    assert character_map["gurney halleck"]["name"] == "gurney halleck", "[case9] entry name field"
    for key in ["assan tariq", "the preacher", "leto i", "leto ii"]:
        assert key in character_map, f"[case9] '{key}' must be untouched"


def case10_per_batch_grounding_before_extraction():
    """Case 10: a poisoned key INSERTed by an earlier batch is grounded (renamed
    to the book spelling) BEFORE the next batch's extraction sees the map - so
    auto-correction always resolves onto the book-correct key - and the
    checkpoint persisted after the batch carries the grounded map (resume
    self-heals, no fresh run needed)."""
    captured = {"extraction_maps": [], "saved_maps": []}

    async def fake_pass1(batch_lines, character_map, async_openai_client, model_name, book_text="", fingerprint=""):
        captured["extraction_maps"].append(list(character_map.keys()))
        return {}, {}

    def fake_save(fingerprint, *, pass1_done_batches, pass1_total_batches, pass1_complete, character_map,
                  consolidation_done=None, consolidation_complete=False, pass1_failed_batches=None):
        captured["saved_maps"].append(dict(character_map))

    orig_pass1 = cel.extract_character_info_from_batch
    orig_save = cel.save_char_id_checkpoint
    orig_count = cel.count_tokens
    try:
        cel.extract_character_info_from_batch = fake_pass1
        cel.save_char_id_checkpoint = fake_save
        cel.count_tokens = lambda text: len(text.split())  # offline word count

        # Resume of a checkpoint whose map holds the poisoned key (the live
        # failure: 'gurney hallick' INSERTed on a corrupted first appearance).
        checkpoint = {
            "fingerprint": "canned",
            "pass1_done_batches": 0,
            "pass1_total_batches": 1,
            "pass1_complete": False,
            "character_map": {**_pseudo_entries(), "gurney hallick": _existing_entry("gurney hallick")},
        }
        items = preprocess_text_into_lines(GROUNDING_BOOK)

        async def _drive():
            async for _update in extract_all_characters_from_full_text(
                items, None, "canned-model", GROUNDING_BOOK, checkpoint=checkpoint
            ):
                pass
        asyncio.run(_drive())
    finally:
        cel.extract_character_info_from_batch = orig_pass1
        cel.save_char_id_checkpoint = orig_save
        cel.count_tokens = orig_count

    assert len(captured["extraction_maps"]) == 1, f"[case10] batches seen: {captured['extraction_maps']}"
    seen = captured["extraction_maps"][0]
    assert "gurney halleck" in seen, f"[case10] extraction must see the grounded key, saw: {seen}"
    assert "gurney hallick" not in seen, f"[case10] poisoned key must be gone before extraction, saw: {seen}"
    assert len(captured["saved_maps"]) == 1, f"[case10] checkpoint saved after the batch: {captured['saved_maps']}"
    assert "gurney halleck" in captured["saved_maps"][0], "[case10] persisted checkpoint must carry the grounded map"
    assert "gurney hallick" not in captured["saved_maps"][0], "[case10] poisoned key must not persist"


def case11_grounding_collision_info_merges():
    """Case 11: when one batch INSERTed both the corrupted and the book spelling
    (two keys), grounding folds the poisoned key into the existing entry by
    info-merge - never a silent overwrite of either entry's info."""
    character_map = {
        **_pseudo_entries(),
        "gurney hallick": _existing_entry("gurney hallick"),
        "gurney halleck": {
            "name": "gurney halleck", "age": "adult", "gender": "unknown",
            "gender_score": 5, "description": "short",
            "age_description": "adult", "personality_traits": ["neutral"],
            "speaking_style": "neutral",
        },
    }
    ground_character_names(character_map, GROUNDING_BOOK)
    assert "gurney halleck" in character_map, "[case11] grounded key must exist"
    assert "gurney hallick" not in character_map, "[case11] poisoned key must be gone"
    entry = character_map["gurney halleck"]
    assert entry["name"] == "gurney halleck", "[case11] entry name field"
    # the longer description and the only non-placeholder gender survive the merge
    assert entry["description"].startswith("Existing gurney hallick"), f"[case11] description: {entry['description']}"
    assert entry["gender"] == "female", "[case11] merge must keep the known gender"


def case12_single_candidate_real_name_llm_matches():
    """Case 12: 'zia' is edit-distance-near the known 'alia' (a single candidate)
    and the LLM says they are the same person -> merges (Python does not guess)."""
    STUB["result"], STUB["calls"] = "alia", 0
    character_map = {"alia": _existing_entry("alia")}
    result = CharacterExtractionResult(characters=[
        _make_char(operation="insert", name="zia", age="adult", gender="unknown", description="short")
    ])
    updates, renames = _resolve(result, character_map)
    assert STUB["calls"] == 1, f"[case12] a single candidate must reach the LLM ({STUB['calls']} calls)"
    assert STUB["last_args"] == ("zia", ["alia"]), f"[case12] disambiguated {STUB['last_args']}"
    assert "alia" in updates and "zia" not in updates, f"[case12] updates keys {list(updates)}"


def case13_single_candidate_real_name_llm_refuses_inserts():
    """Case 13: 'zia' is edit-distance-near the known 'alia' (a single candidate)
    and the LLM says they are DIFFERENT people (0) -> INSERT 'zia' as a new entry.
    This is the critical-merge bug: Python no longer merges them; the distinct
    real character is preserved."""
    STUB["result"], STUB["calls"] = None, 0
    character_map = {"alia": _existing_entry("alia")}
    result = CharacterExtractionResult(characters=[
        _make_char(operation="insert", name="zia", age="adult", gender="unknown", description="short")
    ])
    updates, renames = _resolve(result, character_map)
    assert STUB["calls"] == 1, f"[case13] a single candidate must reach the LLM ({STUB['calls']} calls)"
    assert renames == {}, f"[case13] unexpected renames {renames}"
    assert "zia" in updates, f"[case13] updates keys {list(updates)}"
    assert updates["zia"]["name"] == "zia", "[case13] new entry carries the extracted name"
    assert "alia" not in updates, "[case13] the distinct character 'alia' must not be touched"
    assert updates["zia"]["gender_score"] == 5, f"[case13] adult+unknown must be deterministic 5, got {updates['zia']['gender_score']}"


def case14_disambiguation_prompt_carries_occurrence_counts():
    """Case 14: the same-person prompt annotates the extracted name and every
    candidate with its whole-book occurrence count - the context the LLM needs to
    separate a misspelling the book never spells from a real lookalike name."""
    book = "Ghanima Ghanima Ghanima. Zia Zia. Alia."  # ghanima=3, zia=2, alia=1, ghania=0
    character_map = {"ghanima": _existing_entry("ghanima"), "alia": _existing_entry("alia")}
    prompt = build_disambiguation_user_prompt("zia", ["ghanima", "alia"], character_map, "Canned batch.", book)
    assert "Extracted name: zia (spelled 2 times in the book)" in prompt, f"[case14] extracted-name count missing:\n{prompt}"
    assert "spelled 3 times in the book" in prompt, f"[case14] candidate ghanima count missing:\n{prompt}"
    assert "spelled 1 times in the book" in prompt, f"[case14] candidate alia count missing:\n{prompt}"
    # A name the book never spells is annotated as such (the typo signal).
    prompt2 = build_disambiguation_user_prompt("ghania", ["ghanima"], character_map, "Canned batch.", book)
    assert "ghania (not spelled in the book)" in prompt2, f"[case14] typo 'not spelled' annotation missing:\n{prompt2}"


def case15_abbreviation_three_candidates_stub_matches():
    """Case 15: INSERT 'zia' (the live phantom: the book spells it 22x) against a map
    holding the ziaren* pair and 'alia'. The abbreviation rule links 'zia' to both
    ziaren* keys (truncation) and distance links 'alia' (distance 2) -> three candidates
    reach the LLM, and the stub's choice of 'ziarenka valefor' info-merges into that key
    - no 'zia' entry."""
    STUB["result"], STUB["calls"] = "ziarenka valefor", 0
    character_map = {
        "ziarenka valefor": _existing_entry("ziarenka valefor"),
        "ziarenko javid": _existing_entry("ziarenko javid"),
        "alia": _existing_entry("alia"),
    }
    result = CharacterExtractionResult(characters=[
        _make_char(operation="insert", name="zia", age="adult", gender="unknown", description="short")
    ])
    updates, renames = _resolve(result, character_map)
    assert STUB["calls"] == 1, f"[case15] one call ({STUB['calls']})"
    assert set(STUB["last_args"][1]) == {"ziarenka valefor", "ziarenko javid", "alia"}, \
        f"[case15] candidates {STUB['last_args'][1]}"
    assert renames == {}, f"[case15] unexpected renames {renames}"
    assert "ziarenka valefor" in updates and "zia" not in updates, f"[case15] updates keys {list(updates)}"
    assert updates["ziarenka valefor"]["description"].startswith("Existing ziarenka valefor"), \
        "[case15] must info-merge (keep the existing description)"


def case16_update_zero_finder_whole_map_judged_stub_matches():
    """Case 16: UPDATE 'baron vladimir harkhoven' (the live phantom: the book spells
    'Harkonnen' 24x). The finder returns zero (whole-name distance 3, no containment, no
    abbreviation - 'harkhoven' is not a truncation of 'harkonnen'), so the UPDATE is
    judged against the WHOLE map (all real keys). The stub picks 'baron vladimir
    harkonnen' -> merge, no 'harkhoven' entry."""
    STUB["result"], STUB["calls"] = "baron vladimir harkonnen", 0
    character_map = {
        "baron vladimir harkonnen": _existing_entry("baron vladimir harkonnen"),
        "daniel": _existing_entry("daniel"),
    }
    result = CharacterExtractionResult(characters=[
        _make_char(operation="update", name="baron vladimir harkhoven", age="adult", gender="unknown", description="short")
    ])
    updates, renames = _resolve(result, character_map)
    assert STUB["calls"] == 1, f"[case16] whole-map must reach the LLM once ({STUB['calls']})"
    assert set(STUB["last_args"][1]) == {"baron vladimir harkonnen", "daniel"}, \
        f"[case16] whole-map candidate list {STUB['last_args'][1]}"
    assert renames == {}, f"[case16] unexpected renames {renames}"
    assert "baron vladimir harkonnen" in updates and "baron vladimir harkhoven" not in updates, \
        f"[case16] updates keys {list(updates)}"
    assert updates["baron vladimir harkonnen"]["description"].startswith("Existing baron vladimir harkonnen"), \
        "[case16] must info-merge into the canonical key"


def case17_update_zero_finder_whole_map_refused_inserts():
    """Case 17: the same UPDATE as case 16, but the LLM judges that none of the map's
    characters is the same person (0) -> INSERT 'baron vladimir harkhoven' (the
    recoverable escape pinned - a genuinely new character is not merged away)."""
    STUB["result"], STUB["calls"] = None, 0
    character_map = {
        "baron vladimir harkonnen": _existing_entry("baron vladimir harkonnen"),
        "daniel": _existing_entry("daniel"),
    }
    result = CharacterExtractionResult(characters=[
        _make_char(operation="update", name="baron vladimir harkhoven", age="adult", gender="unknown", description="short")
    ])
    updates, renames = _resolve(result, character_map)
    assert STUB["calls"] == 1, f"[case17] whole-map must reach the LLM once ({STUB['calls']})"
    assert renames == {}, f"[case17] unexpected renames {renames}"
    assert list(updates) == ["baron vladimir harkhoven"], f"[case17] updates keys {list(updates)}"
    assert updates["baron vladimir harkhoven"]["name"] == "baron vladimir harkhoven", "[case17] name field"
    assert updates["baron vladimir harkhoven"]["description"] == "short", "[case17] a refused merge INSERTs fresh data"
    assert "baron vladimir harkonnen" not in updates, "[case17] the distinct character must not be touched"


def case18_abbreviation_min_length_guard():
    """Case 18: the abbreviation rule requires the shorter token to be at least
    NAME_ABBREVIATION_MIN_TOKEN_LENGTH (default 3) characters. 'jo' (2 chars) is a prefix
    of 'josephine' but too short to link -> zero candidates, no LLM call, fresh entry.
    'javi' (4 chars) is a prefix of 'javid' -> one candidate, one call."""
    STUB["result"], STUB["calls"] = None, 0
    character_map = {"josephine": _existing_entry("josephine"), "javid": _existing_entry("javid")}
    result = CharacterExtractionResult(characters=[
        _make_char(operation="insert", name="jo", age="adult", gender="unknown", description="short")
    ])
    updates, renames = _resolve(result, character_map)
    assert STUB["calls"] == 0, f"[case18] 2-char 'jo' must not reach the LLM ({STUB['calls']} calls)"
    assert list(updates) == ["jo"], f"[case18] 'jo' INSERTs fresh, keys {list(updates)}"

    STUB["result"], STUB["calls"] = "javid", 0
    character_map = {"josephine": _existing_entry("josephine"), "javid": _existing_entry("javid")}
    result = CharacterExtractionResult(characters=[
        _make_char(operation="insert", name="javi", age="adult", gender="unknown", description="short")
    ])
    updates, renames = _resolve(result, character_map)
    assert STUB["calls"] == 1, f"[case18] 'javi' must reach the LLM once ({STUB['calls']} calls)"
    assert STUB["last_args"][1] == ["javid"], f"[case18] candidates {STUB['last_args'][1]}"
    assert "javid" in updates and "javi" not in updates, f"[case18] updates keys {list(updates)}"


def case19_gender_score_deterministic_across_runs():
    """Case 19 (N1): gender scores are deterministic per (book fingerprint, character
    name): repeated calls give the same score, fixed inputs pin to exact values across
    processes, the score stays inside its (age, gender) band, and the band's candidate
    values are all reachable across characters (the old distribution is preserved)."""
    fp, name = PIN_FP, PIN_NAME
    expected = calculate_gender_score("adult", "male", fp, name)
    assert expected in (1, 2, 3), f"[case19] adult-male score out of band: {expected}"
    for _ in range(5):
        assert calculate_gender_score("adult", "male", fp, name) == expected, \
            "[case19] same (fingerprint, name) must pick the same score every time"
    # Pinned values (fresh-process regression pins on seed construction + candidate sets).
    for (age, gender), pinned in PIN_SCORES.items():
        assert calculate_gender_score(age, gender, fp, name) == pinned, \
            f"[case19] ({age}, {gender}) pinned score changed"
    # Fixed bands (never random, must stay fixed).
    assert calculate_gender_score("child", "male", fp, name) == 4, "[case19] child-male fixed band"
    assert calculate_gender_score("child", "female", fp, name) == 10, "[case19] child-female fixed band"
    assert calculate_gender_score("adult", "unknown", fp, name) == 5, "[case19] unknown default"
    # Candidate sets preserved: across characters every value of each random band occurs.
    male_vals = {calculate_gender_score("adult", "male", fp, f"char-{i:02d}") for i in range(40)}
    female_vals = {calculate_gender_score("adult", "female", fp, f"char-{i:02d}") for i in range(40)}
    assert male_vals == {1, 2, 3}, f"[case19] adult-male candidate set changed: {sorted(male_vals)}"
    assert female_vals == {7, 8, 9}, f"[case19] adult-female candidate set changed: {sorted(female_vals)}"


def case20_resolution_seam_reproducible_gender_score():
    """Case 20 (N1): the resolution seam seeds gender scores too - driving
    resolve_and_apply_characters twice with the same INSERT inputs (a fresh map each
    time, as in two runs) yields the same score, with no LLM call, equal to the seeded
    calculate_gender_score on the same (fingerprint, name) (default empty fingerprint
    offline)."""
    STUB["result"], STUB["calls"] = None, 0
    result = CharacterExtractionResult(characters=[
        _make_char(operation="insert", name=PIN_NAME, age="adult", gender="male", description="short")
    ])
    scores = []
    for _ in range(2):
        character_map = {**_pseudo_entries()}
        updates, renames = _resolve(result, character_map)
        assert renames == {}, f"[case20] unexpected renames {renames}"
        assert list(updates) == [PIN_NAME], f"[case20] updates keys {list(updates)}"
        scores.append(updates[PIN_NAME]["gender_score"])
    assert STUB["calls"] == 0, f"[case20] zero-candidate INSERT must not reach the LLM ({STUB['calls']})"
    assert scores[0] == scores[1], f"[case20] same inputs must score identically across runs: {scores}"
    assert scores[0] in (1, 2, 3), f"[case20] adult-male band: {scores[0]}"
    assert scores[0] == calculate_gender_score("adult", "male", "", PIN_NAME), \
        "[case20] seam score must equal the seeded function score (default fingerprint)"


def case22_merge_path_gender_score_seeded():
    """Case 22 (N1): the UPDATE/merge path seeds gender_score the same way the
    INSERT path does - merging the same (fingerprint, name) twice reproduces the
    score and matches the INSERT pin for the fixed inputs, and the band's
    candidate values stay reachable across characters (old distribution preserved).
    At the seam, an exact-key UPDATE info-merges with zero LLM calls and its score
    equals the seeded function score under the default (offline) fingerprint."""

    def merged(fp, name, age="adult", gender="male"):
        return cel._merge_character_entry(
            {"age": age, "gender": gender, "description": "short",
             "age_description": "adult", "personality_traits": ["neutral"],
             "speaking_style": "neutral"},
            {}, name, fp)["gender_score"]

    assert merged(PIN_FP, PIN_NAME) == merged(PIN_FP, PIN_NAME) == PIN_SCORES[("adult", "male")], \
        "[case22] merge-path score must reproduce and match the INSERT pin"
    male_vals = {merged(PIN_FP, f"char-{i:02d}") for i in range(40)}
    female_vals = {merged(PIN_FP, f"char-{i:02d}", "adult", "female") for i in range(40)}
    assert male_vals == {1, 2, 3}, f"[case22] merge adult-male candidate set changed: {sorted(male_vals)}"
    assert female_vals == {7, 8, 9}, f"[case22] merge adult-female candidate set changed: {sorted(female_vals)}"

    STUB["result"], STUB["calls"] = None, 0
    result = CharacterExtractionResult(characters=[
        _make_char(operation="update", name=PIN_NAME, age="adult", gender="male", description="short")
    ])
    scores = []
    for _ in range(2):
        character_map = {**_pseudo_entries(), PIN_NAME: _existing_entry(PIN_NAME, age="adult", gender="male")}
        updates, renames = _resolve(result, character_map)
        assert renames == {}, f"[case22] unexpected renames {renames}"
        assert STUB["calls"] == 0, f"[case22] exact-key UPDATE must not reach the LLM ({STUB['calls']})"
        scores.append(updates[PIN_NAME]["gender_score"])
    assert scores[0] == scores[1], f"[case22] same UPDATE inputs must score identically across runs: {scores}"
    assert scores[0] == calculate_gender_score("adult", "male", "", PIN_NAME), \
        "[case22] seam merge score must equal the seeded function score (default fingerprint)"


def case23_consolidation_prompt_pins_entry_and_version():
    """Case 23: the consolidation user prompt carries the character's name,
    identity fields, and accumulated description, and the run fingerprint
    consumes the consolidation prompt version - a prompt change must invalidate
    an existing checkpoint (the stale checkpoint is a natural fingerprint miss)."""
    entry = _existing_entry("ghanima")
    prompt = build_consolidation_user_prompt(entry)
    assert "Character: ghanima" in prompt, f"[case23] name missing:\n{prompt}"
    assert "Age: adult" in prompt, f"[case23] age missing:\n{prompt}"
    assert "Gender: female" in prompt, f"[case23] gender missing:\n{prompt}"
    assert "Personality traits: stern" in prompt, f"[case23] traits missing:\n{prompt}"
    assert "Speaking style: measured" in prompt, f"[case23] speaking style missing:\n{prompt}"
    assert entry["description"] in prompt, f"[case23] accumulated description missing:\n{prompt}"
    assert "<accumulated_description>" in prompt, f"[case23] description tag missing:\n{prompt}"

    # The fingerprint must change when the consolidation prompt version changes
    # (an existing checkpoint then misses and the run re-consolidates).
    fp_before = cel.char_id_fingerprint("fingerprint book text", "canned-model")
    saved_version = cel._CONSOLIDATION_PROMPT_VERSION
    cel._CONSOLIDATION_PROMPT_VERSION = "99"
    try:
        fp_after = cel.char_id_fingerprint("fingerprint book text", "canned-model")
        assert fp_before != fp_after, \
            "[case23] fingerprint must change when the consolidation prompt version changes"
    finally:
        cel._CONSOLIDATION_PROMPT_VERSION = saved_version


def case24_fingerprint_invalidates_on_a_timeout_move():
    """Case 24: the run fingerprint hashes the whole `build_model_settings` dict,
    and that dict carries `timeout`, resolved from the central settings
    declaration, so raising a timeout invalidates every existing character map
    with no prompt, model or book moved to explain it. `char_id_fingerprint`'s
    docstring states that consequence and the key's keeper-the-alternative trade;
    before this case nothing in the suite held either - dropping `timeout` from
    the settings dict left the file green (measured 2026-11-28), which is the day
    a real sampling change could reuse an old map in silence.

    The knob is moved at `utils.llm_settings`, not at a consumer's import-time
    copy: the declaration is the seam the operator edits through `.env`, while a
    consumer's copy is an implementation detail that a legal refactor may move,
    and a case pinned to the copy reddens on the refactor while the behavior it
    guards has not changed."""
    text, model = "fingerprint book text", "canned-model"
    fp_before = cel.char_id_fingerprint(text, model)
    saved_timeout = llm_settings.LLM_TIMEOUT
    llm_settings.LLM_TIMEOUT = saved_timeout + 1
    try:
        fp_moved = cel.char_id_fingerprint(text, model)
    finally:
        llm_settings.LLM_TIMEOUT = saved_timeout
    assert fp_before != fp_moved, (
        "[case24] the fingerprint must move when LLM_TIMEOUT moves: build_model_settings puts "
        f"`timeout` in the dict the payload hashes twice ({fp_before[:12]} == {fp_moved[:12]}), so a "
        "timeout bump re-extracts every character map - the behaviour the docstring tells the operator "
        "to expect, and the one that stops being true the day the key leaves the payload")
    assert fp_before == cel.char_id_fingerprint(text, model), (
        "[case24] restoring the timeout must restore the fingerprint: a checkpoint miss that outlived "
        "the setting would be an unexplained invalidation, not the re-extraction the docstring promises")


CHAR_ID_ENTRY_POINT = os.path.join(REPO_ROOT, "identify_characters_and_output_book_to_jsonl.py")


def _client_constructions_and_llm_names(path):
    """The `AsyncOpenAI(...)` calls in `path` and the names it binds from
    `utils.llm_settings`, spelled as that module spells them, read from its source
    (importing the entry point is not an option for a test: it runs `load_dotenv()` and
    reads the live settings at import, and builds its client there — so the shape is read
    off the parse tree rather than by running the module).

    The names come back as `alias.name` rather than `alias.asname or alias.name`: what the
    callers ask is whether the file holds a copy of a given knob, and an aliased import
    holds the same copy under letters that question cannot answer. A star import binds
    every name the module declares, so it counts as holding each of the ones asked about.

    The filename is handed to `ast.parse` so that a source that stops parsing
    names the file it failed in rather than raising a bare syntax error."""
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "AsyncOpenAI")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "AsyncOpenAI")
        )
    ]
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and (node.module or "").endswith("llm_settings")
        for alias in node.names
    }
    if "*" in imported:
        imported.discard("*")
        imported |= {n for n in vars(llm_settings) if n.isupper()}
    return calls, imported


def case25_character_id_client_carries_no_timeout_of_its_own():
    """Case 25: `identify_characters_and_output_book_to_jsonl.py`'s
    module-level `AsyncOpenAI(...)` carries no `timeout=`, and the file binds no
    `LLM_TIMEOUT` of its own, so the timeout every character-ID request runs with
    is the one `build_model_settings` puts in `model_settings` - the same value
    `char_id_fingerprint` hashes (case 24) and the one the operator sets through
    `.env`.

    A client-level timeout is a second value for that one knob, and the two
    differ in *when* they are read: `utils.llm_utils` deliberately reads
    `LLM_TIMEOUT` through the module (its comment states why), while an
    import-time copy in a caller freezes the value at import. Today the copy would
    be inert because every request through this client already names its own
    timeout - the four character-ID runs through `model_settings`, whose
    request-level timeout wins, and the health check through the request-level
    `timeout=` `check_if_llm_is_up` passes itself - so the case holds the shape
    that keeps it inert. A request carrying neither now runs at the openai SDK's
    own default (600 s read, 2 retries), not at `LLM_TIMEOUT`: also unhashed, also
    unnamed in provenance, and shorter than what the operator set.

    Both halves are needed. Deleting only the `timeout=` keyword leaves a bound
    `LLM_TIMEOUT` that a later edit can re-attach anywhere in the file; deleting
    only the import leaves a client that reads its timeout from an argument
    passed in, which is the same second binding one line away."""
    calls, imported = _client_constructions_and_llm_names(CHAR_ID_ENTRY_POINT)
    assert calls, (
        f"[case25] {os.path.basename(CHAR_ID_ENTRY_POINT)} builds no AsyncOpenAI client, so this case "
        "is reporting ok on nothing - re-point it at wherever that client is constructed now")
    for call in calls:
        timeouts = [src for name, src in _timeout_bindings(call) if name == "timeout"]
        unproven = [src for name, src in _timeout_bindings(call) if name == "unproven"]
        assert not timeouts and not unproven, (
            f"[case25] line {call.lineno}: the character-ID client carries a timeout of its own or one "
            f"this case cannot read (timeout={', '.join(timeouts + unproven)}), a second value for the "
            "one knob whose single declaration is utils.llm_settings.LLM_TIMEOUT, beside the "
            "request-level one the fingerprint hashes - and the one that becomes live for any request "
            "carrying neither. `AsyncOpenAI` takes `timeout` as a keyword, so the read covers a plain "
            "`timeout=` and a `**` splat of a dict carrying that key; a splat of anything else fails "
            "closed here, because a client this case cannot read is not a client proven timeout-free")
    assert "LLM_TIMEOUT" not in imported, (
        "[case25] the character-ID entry point imports LLM_TIMEOUT from utils.llm_settings, an "
        "import-time copy of a knob whose single declaration is read through the module elsewhere: "
        "it can only be used to attach a second timeout to a request or to a client")


def _timeout_bindings(call):
    """Every timeout a call attaches to itself, as `(kind, source)` pairs.

    `kind` is "timeout" for a value the reader saw - `timeout=<expr>`, or a `**` splat of a dict
    literal carrying that key - "absent" for a `**` splat of a dict literal it could read and that
    holds no such key, and "unproven" for a `**` splat it cannot read.

    The splat half is not decoration. Measured 2026-12-01, `AsyncOpenAI(**{"timeout": 900})` went
    green through a reader that looked only at `kw.arg`, because a splat's `arg` is None: the case
    answered "no timeout of its own" about a client that carries one. A splat of something the reader
    cannot resolve is "unproven" rather than absent, so an unreadable client reddens instead of
    voting ok.

    Absence is its own kind because the same evasion arrived from the other side on the request half:
    a readable `**{...}` with no `timeout` key was also called "unproven", and half 2 accepted
    anything unproven, so `create(**{"model": "m"})` - provably naming no timeout - measured green
    against a case that states every raw request names one (2026-12-01). The two halves then read
    the same kind in opposite directions, which is what they mean: for a client, absence IS the
    property, so "absent" passes and only "timeout" or "unproven" redden it; for a request, the
    property is that a timeout is named, so "absent" reddens and "unproven" reddens too - a keyword
    set this case cannot read is not proof that a timeout is in it."""
    found = []
    for kw in call.keywords:
        if kw.arg == "timeout":
            found.append(("timeout", f"timeout={ast.unparse(kw.value)}"))
        elif kw.arg is None:
            # A dict literal is readable only if none of its keys is a `**` unpacking: `{**cfg,
            # "model": "m"}` may hold a `timeout` inside `cfg`, so the reader cannot call it absent
            # and says "unproven" - the same verdict a splat of a bare name gets.
            readable = isinstance(kw.value, ast.Dict) and all(k is not None for k in kw.value.keys)
            if not readable:
                found.append(("unproven", f"**{ast.unparse(kw.value)}"))
                continue
            keys = {
                ast.unparse(k).strip("'\""): ast.unparse(v)
                for k, v in zip(kw.value.keys, kw.value.values)
            }
            if "timeout" in keys:
                found.append(("timeout", f"**{{'timeout': {keys['timeout']}}}"))
            else:
                found.append(("absent", f"**{ast.unparse(kw.value)}"))
    return found


def _tracked_pipeline_sources():
    """Every tracked `.py` outside `tests/` - the shipped set this case speaks for. `git ls-files`
    answers it without a hand-kept exclusion list (`scratch/`'s mutants, `.venv/` and the untracked
    documents are not tracked, so they are already out); `tests/` is tracked but is the guard suite
    itself, whose clients are stubs, so the one exclusion is by directory and is stated here rather
    than tuned file by file."""
    git = shutil.which("git")
    assert git, (
        "[case26] git is not on PATH, so the shipped source set cannot be listed and this case would "
        "report ok about nothing")
    proc = subprocess.run(
        [git, "ls-files", "-z", "--", "*.py"], cwd=REPO_ROOT, capture_output=True, text=True,
        timeout=llm_settings.GUARD_SUBPROCESS_TIMEOUT)
    assert proc.returncode == 0, (
        f"[case26] `git ls-files '*.py'` failed ({proc.returncode}): {proc.stderr.strip()[:200]}")
    return sorted(p for p in proc.stdout.split("\0")
                  if p and not p.startswith("tests" + os.sep))


def _timeout_reads_a_settings_knob(call):
    """Whether every timeout a call names reads a value the central settings module declares.

    Returns `(ok, offenders)`, where `offenders` names the timeout expressions that are not such a
    read. Case 26's request half asks only that a timeout be *named*, and a name is not a value:
    `create(timeout=60)` clears that half while cutting the call off well below the 1800 s
    `LLM_TIMEOUT` hands out by default, which is the very failure that half exists to prevent - the
    same truncation, arrived at through a literal instead of through the SDK's own default.
    `centralize-tunables-in-settings` and `agent-parameters` both put a role's timeout in settings,
    so this is where the value has to come from.

    The settings module's own namespace is the check, not its spelling: an attribute read of a name
    `utils.llm_settings` declares passes whatever the caller aliases the module to, and a future
    per-role knob passes the day settings declares it, so this is not a ban on `LLM_TIMEOUT` by
    name. The value has to be a number, which is what excludes a settings entry that happens to be
    a module, a function or a string - and a boolean, which is never a timeout.
    """
    offenders = []
    for kw in call.keywords:
        value = None
        if kw.arg == "timeout":
            value = kw.value
        elif kw.arg is None and isinstance(kw.value, ast.Dict) and all(
                k is not None for k in kw.value.keys):
            for key, val in zip(kw.value.keys, kw.value.values):
                if ast.unparse(key).strip("'\"") == "timeout":
                    value = val
        if value is None:
            continue
        is_knob = (
            isinstance(value, ast.Attribute)
            and isinstance(value.value, ast.Name)
            and hasattr(llm_settings, value.attr)
            and isinstance(getattr(llm_settings, value.attr, None), (int, float))
            and not isinstance(getattr(llm_settings, value.attr, None), bool)
        )
        if not is_knob:
            offenders.append(ast.unparse(value))
    return not offenders, offenders


def _tts_endpoint_names():
    """The settings module's audio-engine endpoint variable names.

    `utils.llm_settings` names a text-LLM endpoint `*_LLM_BASE_URL` and an audio-engine endpoint with
    `TTS` in the name, so the split is read from that module's own namespace rather than from a list
    this file keeps by hand: `centralize-tunables-in-settings` puts the names in one place, and an
    endpoint added or renamed there moves the split with it. Anything that ends `_BASE_URL` and does
    not mention TTS is on the LLM side, which is the fail-closed side — a `_BASE_URL` naming neither
    engine is judged by half 1 rather than excused.
    """
    return frozenset(
        n for n in vars(llm_settings)
        if n.endswith("_BASE_URL") and not n.startswith("_") and "TTS" in n)


_TTS_ENDPOINT_NAMES = _tts_endpoint_names()


def _is_llm_client(base):
    """Whether a client built on `base` (the `ast.unparse`d `base_url` keyword) is in half 1's class.

    Only a client built directly on a settings name the split calls TTS is out. Everything else is in
    — an LLM endpoint name, a variable this case cannot place, a computed or literal URL, and no
    `base_url` keyword at all — because half 1 forbids a second copy of `LLM_TIMEOUT` on a client, and
    an unplaceable endpoint is not evidence that the copy is audio-side.
    """
    if not base:
        return True
    return base.split(".")[-1].strip() not in _TTS_ENDPOINT_NAMES


def case26_no_shipped_llm_client_carries_a_timeout_and_no_request_runs_without_one():
    """Case 26: case 25's property across the whole class of shipped LLM clients, not the one entry
    point that was booked. Deferred item (d) closed
    `identify_characters_and_output_book_to_jsonl.py` and recorded that the same import-time shape
    still sat in `generate_voice_designs.py`, `scripts/qa/voice_design_ab_test.py`,
    `utils/add_emotion_tags_to_text.py` and `utils/find_book_protagonist.py`; a case that reads every
    tracked source cannot go stale file by file that way again.

    Three halves, all needed together:

      1. No LLM client construction carries a timeout of its own (case 25's shape, read splat-aware),
         and the file building it binds no `LLM_TIMEOUT` name of its own.
      2. Every raw `chat.completions.create` in a shipped source names a timeout, and the value it
         names is a knob `utils.llm_settings` declares (`_timeout_reads_a_settings_knob`). Without
         this half the first is a trap: removing a client-level default would move any unmarked
         request from `LLM_TIMEOUT` onto the openai SDK's own 600 s read default, below what the
         operator set. Naming a timeout is not the same as naming the operator's: a literal clears
         the first sentence and reproduces that cutoff at whatever number the call happens to carry.
      3. Every `Agent` construction in a tracked source carries `model_settings=`, because that keyword
         is where an agent run's request-level timeout comes from - `build_model_settings` puts it
         there, read through the module and hashed by `char_id_fingerprint`. The scope is every
         shipped source, not only the files that also build `OpenAIProvider`: measured 2026-12-01, the
         file-scoped pairing walked `provider_files & agent_files`, so an `Agent` in a module handed its
         model from elsewhere sat outside the loop while both sets stayed non-empty, and the case
         reported ok on a half that compared nothing. The floor below is what makes this half's
         emptiness mean "no bare Agent" rather than "no Agent read".

    A client is in class by what its `base_url` names, resolved against the settings module's own
    endpoint variables (see `_tts_endpoint_names`): only a client built on a name settings spells as
    an audio-engine endpoint is out — today `generate_audiobook.py` and
    `utils/generate_audio_samples.py`, whose knob is `TTS_TIMEOUT`, a different declaration, and which
    the character-ID fingerprint never reads. Everything else is in, including a variable this case
    cannot place, a computed or literal URL, and no `base_url` keyword at all. The gate used to ask
    whether the keyword's source text contained `_LLM_BASE_URL`, which released a client built on a
    renamed LLM variable without a murmur: measured 2026-12-01,
    `AsyncOpenAI(base_url=OTHER_URL, timeout=30)` in a shipped source sat outside the case entirely,
    as did every sync `OpenAI(...)` construction (`utils/generate_audio_samples.py` is the live one),
    which the old reader did not match at all. Reading every tracked source is what covers a fifth
    entry point the day it lands, and it is also why the non-empty floors below are load-bearing: a
    reader that stopped matching the shipped spelling would otherwise answer about an empty set.

    Two limits, stated here as well as on the board so a reader of the check meets them first. The
    protection is asymmetric, and the direction is the whole reason for the floors: the openai SDK's
    own read default (`openai/_constants.py`) is 600 s, below the 1800 s `LLM_TIMEOUT` hands out by
    default, so a request that stops naming a timeout is cut off mid-call rather than left running
    long — what this case prevents is a truncation that surfaces as a short answer with nothing in
    provenance to explain it, not an over-long run. And half 3 checks the `model_settings` keyword's
    presence, not its value: `model_settings={}` satisfies it, because proving the keyword's value
    carries a `timeout` means resolving `build_model_settings(...)`, which would be the case
    re-implementing the settings module instead of reading it. That link is pinned one level up, by
    case 24, which reddens when `timeout` moves out of what `char_id_fingerprint` hashes."""
    clients, requests, provider_files, agent_files, bare_agents = [], [], set(), set(), []
    sources = _tracked_pipeline_sources()
    for rel in sources:
        path = os.path.join(REPO_ROOT, rel)
        try:
            tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
        except SyntaxError as exc:
            raise AssertionError(
                f"[case26] {rel} does not parse, so its clients and requests cannot be read: {exc}")
        clients_here = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = getattr(fn, "id", None) or getattr(fn, "attr", None)
            if name in ("AsyncOpenAI", "OpenAI"):
                base = next((ast.unparse(kw.value) for kw in node.keywords if kw.arg == "base_url"), "")
                if _is_llm_client(base):
                    clients_here.append((rel, node))
            elif name == "create" and isinstance(fn, ast.Attribute) and ast.unparse(fn).endswith(
                    "chat.completions.create"):
                requests.append((rel, node))
            elif name == "OpenAIProvider":
                provider_files.add(rel)
            elif name == "Agent":
                agent_files.add(rel)
                if not any(kw.arg == "model_settings" for kw in node.keywords):
                    bare_agents.append(f"{rel}:{node.lineno}")
        if clients_here:
            imported = _client_constructions_and_llm_names(path)[1]
            clients.extend((rel, node, imported) for rel, node in clients_here)

    assert _TTS_ENDPOINT_NAMES, (
        "[case26] utils.llm_settings exposes no `*TTS*_BASE_URL` name, so nothing can be recognised as "
        "an audio-engine client and half 1 would judge the shipped TTS clients against `LLM_TIMEOUT` — "
        "their knob is `TTS_TIMEOUT`, a separate declaration the fingerprint does not read. That is an "
        "endpoint rename in settings, not a defect in the files this case then names")

    assert clients and requests and provider_files and agent_files, (
        f"[case26] read {len(clients)} LLM client(s), {len(requests)} raw completion request(s), "
        f"{len(provider_files)} OpenAIProvider file(s) and {len(agent_files)} Agent file(s) out of "
        f"{len(sources)} tracked sources: an empty group means the reader stopped matching the "
        "shipped spelling, and a case that compared nothing must not report ok")

    for rel, call, imported in clients:
        # "absent" is not a bound here: for a client the property is that it carries no timeout, so a
        # readable dict literal without the key is the property holding, not a gap in the reading.
        bound = [src for kind, src in _timeout_bindings(call) if kind != "absent"]
        assert not bound, (
            f"[case26] {rel} line {call.lineno}: an LLM client carries a timeout of its own, or one "
            f"this case cannot read ({', '.join(bound)}) - a second value for the knob whose single "
            "declaration is utils.llm_settings.LLM_TIMEOUT, frozen at this module's import. It stays "
            "inert only while every request names its own, and the day one does not, a request the "
            "operator sized with LLM_TIMEOUT runs at whatever the client was built with")
        assert "LLM_TIMEOUT" not in imported, (
            f"[case26] {rel} imports LLM_TIMEOUT from utils.llm_settings while its client carries no "
            "timeout of its own: that binding exists only to put a second copy of the knob back on a "
            "request or on the client")

    for rel, node in requests:
        bindings = _timeout_bindings(node)
        named = [src for kind, src in bindings if kind == "timeout"]
        assert named, (
            f"[case26] {rel} line {node.lineno}: a raw chat-completion request names no timeout "
            f"({', '.join(src for _, src in bindings) or 'no keyword arguments at all'}), so with no "
            "client-level default (half 1 forbids one) it runs at the openai SDK's own 600 s read "
            "default - below the LLM_TIMEOUT the operator set, unhashed by the fingerprint, and "
            "unnamed in provenance. A `**` splat this case cannot read counts as no timeout: an "
            "unreadable keyword set is not proof that a timeout is in it")
        reads_knob, offenders = _timeout_reads_a_settings_knob(node)
        assert reads_knob, (
            f"[case26] {rel} line {node.lineno}: a raw chat-completion request names a timeout of "
            f"{', '.join(offenders)} instead of a knob utils.llm_settings declares, so the value the "
            "operator sets through `.env` is not the value the call runs with - and a smaller one "
            "cuts the request off mid-call exactly as the SDK's own 600 s default would, neither "
            "value named in provenance")

    assert not bare_agents, (
        f"[case26] {', '.join(bare_agents)}: an `Agent` built with no `model_settings=` carries no "
        "request-level timeout, falls to the client (which half 1 keeps timeout-free) and then to the "
        "openai SDK's own 600 s default - the outcome half 1 exists to prevent, arrived at from the "
        "other side. The keyword's presence is what is checked, not that its value carries a "
        "`timeout` key — `model_settings={}` passes, and case 24 is what holds the value's side. "
        "Settings passed positionally, or only at `agent.run(..., model_settings=...)`, "
        "count as missing here: a keyword this case does not look at is not proof that the run names "
        "a timeout, and an author who needs that spelling widens the reader rather than passing a "
        "bare `Agent` through")


def case27_the_two_readers_behind_cases_25_and_26_keep_their_verdicts():
    """Case 27: controls for the readers cases 25 and 26 judge with, so that a green case 25 or 26
    still means the reader distinguishes what it was written to distinguish.

    Case 26's fixes were each proved by a hand-run mutation and none of them is pinned. An edit
    that folds "absent" back into "unproven", or that calls a literal holding a `**` unpacking
    readable, or that takes an import's local spelling for the name the module binds, or that stops
    asking what a named timeout's value actually is, reddens nothing by itself - it silently changes
    what cases 25 and 26 answer about the shipped files, and a case that compares the wrong thing
    reports ok. These fixtures are the shapes themselves, parsed here rather than read out of a
    shipped file, so the verdict is what is asserted and not whichever file happens to be in the
    tree today. The settings-knob fixtures read the live module rather than a list this file keeps,
    which also makes them a floor: if `LLM_TIMEOUT` stopped being a number `utils.llm_settings`
    declares, the fixture reddens here instead of case 26 quietly accepting every spelling."""

    def kinds(src):
        """The verdicts the timeout reader reaches for a call spelled `src`."""
        call = ast.parse(f"client({src})").body[0].value
        return [kind for kind, _ in _timeout_bindings(call)]

    def knob_ok(src):
        """Whether the timeout reader accepts a call spelled `src` as reading a settings knob."""
        call = ast.parse(f"client({src})").body[0].value
        return _timeout_reads_a_settings_knob(call)[0]

    for src, expected, why in [
        ("timeout=llm_settings.LLM_TIMEOUT", True,
         "the shipped spelling: a request's timeout read from the module that declares it"),
        ("timeout=60", False,
         "a literal names a timeout without naming the operator's - it clears case 26's request "
         "half and reproduces the same mid-call cutoff the half exists to prevent"),
        ("timeout=my_timeout", False,
         "a bare local is not a read of settings, whatever it was assigned from"),
        ("timeout=settings.LLM_TIMEOUT", True,
         "the caller's spelling of the module is not the question - the knob it reads is"),
        ('**{"timeout": llm_settings.TTS_TIMEOUT}', True,
         "a settings read arriving through a readable dict splat is still a settings read"),
        ('**{"timeout": 900}', False,
         "a literal hiding inside a readable dict splat is still a literal"),
    ]:
        got = knob_ok(src)
        assert got == expected, (
            f"[case27] client({src}): expected a settings-knob read = {expected}, got {got} - {why}")

    def imported_names(src):
        """The settings names the reader reports for a file whose source is `src`."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "fixture.py")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(src)
            return sorted(_client_constructions_and_llm_names(path)[1])

    for src, expected, why in [
        ('**{"model": "m"}', ["absent"],
         "a readable dict literal naming no `timeout` is absence, not proof missing - cases 25 and "
         "26 read that verdict in opposite directions (the property for a client, the failure for a "
         "request), so folding the kinds back together silently changes both halves"),
        ('**{"timeout": 30}', ["timeout"],
         "a dict literal carrying a `timeout` key is a timeout the call attached to itself - the "
         "spelling that went green through a reader that looked only at `kw.arg`"),
        ("**cfg", ["unproven"],
         "a splat of a name the reader cannot resolve is not absence: an unreadable client is not a "
         "client proven timeout-free"),
        ('**{**cfg, "model": "m"}', ["unproven"],
         'a literal containing a `**` unpacking is not readable either - the unpacked mapping may '
         "carry the timeout - so it takes the same verdict as a bare-name splat"),
        ('timeout=30, **{"model": "m"}', ["timeout", "absent"],
         "one verdict does not overwrite the other: a call that names a timeout and splats a "
         "readable dict keeps both readings, in the order the call spells them"),
    ]:
        got = kinds(src)
        assert got == expected, f"[case27] client({src}): expected {expected}, got {got} - {why}"

    aliased = imported_names("from utils.llm_settings import LLM_TIMEOUT as T")
    assert "LLM_TIMEOUT" in aliased, (
        "[case27] the reader must report the name the module binds, not the file's local spelling: "
        "`from utils.llm_settings import LLM_TIMEOUT as T` copies the same value and can re-attach "
        f"it as freely as the plain spelling, so judging the copy by its letters releases the "
        f"evasion - this is the import-side twin of the `**` splat case 26 closed. Got {aliased}")

    stared = imported_names("from utils.llm_settings import *")
    assert "LLM_TIMEOUT" in stared, (
        "[case27] a star import binds whatever the settings module declares, `LLM_TIMEOUT` among it, "
        f"so it is an import-time copy whether or not the file spells the knob out. Got {stared}")

    through_module = imported_names("from utils import llm_settings")
    assert "LLM_TIMEOUT" not in through_module, (
        "[case27] reaching the knob through the module is not an import-time copy, and it is the "
        "spelling every shipped caller uses - a reader that counted it would redden the shipped "
        f"tree rather than protect it. Got {through_module}")


CASES = [
    ("1 INSERT single candidate -> LLM corrects", case1_insert_single_candidate_llm_corrects),
    ("2 two candidates, disambiguation matches", case2_two_candidates_stub_matches),
    ("3 two candidates, disambiguation refuses", case3_two_candidates_stub_none_inserts),
    ("4 MERGE strict-superset rename via LLM", case4_merge_strict_superset_renames),
    ("5 multi-token guard, zero candidates", case5_multi_token_guard_zero_candidates),
    ("6 exact passthrough UPDATE", case6_exact_passthrough_update),
    ("7 INSERT no candidate, fresh entry", case7_insert_no_candidate_fresh_entry),
    ("8 UPDATE without candidate becomes INSERT", case8_update_without_candidate_inserts),
    ("9 grounding renames only the typed name", case9_grounding_renames_only_typed_names),
    ("10 per-batch grounding before extraction", case10_per_batch_grounding_before_extraction),
    ("11 grounding collision info-merges", case11_grounding_collision_info_merges),
    ("12 single candidate, LLM matches (real name)", case12_single_candidate_real_name_llm_matches),
    ("13 single candidate, LLM refuses -> INSERT (distinct)", case13_single_candidate_real_name_llm_refuses_inserts),
    ("14 disambiguation prompt carries occurrence counts", case14_disambiguation_prompt_carries_occurrence_counts),
    ("15 abbreviation rule -> three candidates, stub matches", case15_abbreviation_three_candidates_stub_matches),
    ("16 UPDATE zero finder candidates -> whole-map judged, stub matches", case16_update_zero_finder_whole_map_judged_stub_matches),
    ("17 UPDATE zero finder candidates -> whole-map refused, INSERT", case17_update_zero_finder_whole_map_refused_inserts),
    ("18 abbreviation min-length guard", case18_abbreviation_min_length_guard),
    ("19 gender score deterministic per (fingerprint, name)", case19_gender_score_deterministic_across_runs),
    ("20 resolution seam reproduces the seeded score", case20_resolution_seam_reproducible_gender_score),
    ("22 merge-path gender score seeded per (fingerprint, name)", case22_merge_path_gender_score_seeded),
    ("23 consolidation prompt pins entry + version in fingerprint", case23_consolidation_prompt_pins_entry_and_version),
    ("24 fingerprint invalidates when LLM_TIMEOUT moves", case24_fingerprint_invalidates_on_a_timeout_move),
    ("25 character-ID client carries no timeout of its own", case25_character_id_client_carries_no_timeout_of_its_own),
    ("26 no shipped LLM client carries a timeout, no request runs without one",
     case26_no_shipped_llm_client_carries_a_timeout_and_no_request_runs_without_one),
    ("27 the timeout and import readers keep their verdicts",
     case27_the_two_readers_behind_cases_25_and_26_keep_their_verdicts),
]


def main():
    if not __debug__:
        raise SystemExit("run this file without -O: its cases are `assert` statements, "
                         "which an optimising interpreter strips out")
    cel.disambiguate_character_name = fake_disambiguate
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
        cel.disambiguate_character_name = _ORIG_DISAMBIGUATE

    passed = sum(1 for r in results if r[1])
    print(f"\n{passed}/{len(results)} cases passed")
    if passed != len(results):
        for label, ok, e in results:
            if not ok:
                print(f"  FAILED: {label}: {e}")
        sys.exit(1)
    print("All name-resolution test cases passed.")


if __name__ == "__main__":
    main()
