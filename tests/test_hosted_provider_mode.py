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

Offline test for the HOSTED_PROVIDER knob (the hosted-API route, issue #40).

Strict hosted OpenAI-compatible endpoints reject the provider-specific fields the
local stack sends - measured 2026-12-18 against Gemini's compatibility endpoint:
400 "Unknown name" on chat_template_kwargs / top_k / min_p / repetition_penalty,
and the app's default reasoning level (xhigh) is rejected by gemini-3.5-flash-lite
too. HOSTED_PROVIDER=true must strip all of them from the wire; "false" (or any
other value) must leave the shipped local-stack payloads exactly as they are.

Run from the repo root:  .venv/bin/python tests/test_hosted_provider_mode.py

Cases:
  1. Knob off, NO_THINK_MODE=false - thinking-mode payload unchanged
     (chat_template_kwargs + reasoning_effort; the three sampling fields ride
     on top in build_model_settings)
  2. Knob off, NO_THINK_MODE=true  - legacy payload unchanged
     (enable_thinking:false + the three sampling fields, no reasoning_effort)
  3. Knob on - get_thinking_extra_body returns {} under both NO_THINK_MODE values,
     and a capital-T "True" stays off (the documented lower-case convention)
  4. Knob on - build_model_settings sends temperature/top_p/timeout only, even with
     an explicit per-call reasoning_effort argument
  5. Knob on moves the character-ID fingerprint - a hosted run never resumes a
     local-stack checkpoint, and the local fingerprint is stable
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import utils.llm_utils as lu
import utils.character_extraction_llm as cel


# Module globals the cases patch, and their values at import time (which came from
# the environment / .env, so every case sets the knobs explicitly, never assumes).
_ORIG = {
    "HOSTED_PROVIDER": lu.HOSTED_PROVIDER,
    "NO_THINK_MODE": lu.NO_THINK_MODE,
    "LLM_REASONING_EFFORT": lu.LLM_REASONING_EFFORT,
}


def _set_knobs(hosted, no_think):
    lu.HOSTED_PROVIDER = hosted
    lu.NO_THINK_MODE = no_think


def _restore_knobs():
    for name, value in _ORIG.items():
        setattr(lu, name, value)


def case_off_thinking_mode_unchanged():
    _set_knobs("false", "false")
    lu.LLM_REASONING_EFFORT = "xhigh"  # pinned: the case asserts the shape, not .env's level
    extra_body = lu.get_thinking_extra_body()
    assert extra_body == {
        "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},
        "reasoning_effort": "xhigh",
    }, f"[case1] thinking-mode extra_body drifted: {extra_body}"
    settings = lu.build_model_settings("deterministic")
    assert settings["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},
        "reasoning_effort": "xhigh",
        "top_k": lu.LLM_TOP_K,
        "min_p": lu.LLM_MIN_P,
        "repetition_penalty": lu.LLM_REPETITION_PENALTY,
    }, f"[case1] model_settings extra_body drifted: {settings['extra_body']}"
    assert set(settings) == {"temperature", "top_p", "timeout", "extra_body"}, \
        f"[case1] model_settings keys drifted: {sorted(settings)}"
    assert settings["temperature"] == lu.LLM_TEMPERATURE, "[case1] temperature must come from settings"
    assert settings["top_p"] == lu.LLM_TOP_P, "[case1] top_p must come from settings"


def case_off_legacy_mode_unchanged():
    _set_knobs("false", "true")
    extra_body = lu.get_thinking_extra_body()
    assert extra_body == {
        "chat_template_kwargs": {"enable_thinking": False},
    }, f"[case2] legacy-mode extra_body drifted: {extra_body}"
    settings = lu.build_model_settings("deterministic")
    assert settings["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False},
        "top_k": lu.LLM_TOP_K,
        "min_p": lu.LLM_MIN_P,
        "repetition_penalty": lu.LLM_REPETITION_PENALTY,
    }, f"[case2] model_settings extra_body drifted: {settings['extra_body']}"
    assert "reasoning_effort" not in settings["extra_body"], \
        "[case2] legacy mode must not send a reasoning level"


def case_on_strips_everything():
    _set_knobs("true", "false")
    assert lu.get_thinking_extra_body() == {}, \
        "[case3] hosted mode must send no thinking fields"
    _set_knobs("true", "true")
    assert lu.get_thinking_extra_body() == {}, \
        "[case3] hosted mode must win over NO_THINK_MODE"
    _set_knobs("True", "false")
    assert lu.get_thinking_extra_body() != {}, \
        "[case3] only the exact lower-case 'true' enables the knob"


def case_on_build_model_settings():
    _set_knobs("true", "false")
    settings = lu.build_model_settings("deterministic", reasoning_effort="high")
    assert settings["extra_body"] == {}, \
        f"[case4] hosted model_settings extra_body must be empty: {settings['extra_body']}"
    assert set(settings) == {"temperature", "top_p", "timeout", "extra_body"}, \
        f"[case4] model_settings keys drifted: {sorted(settings)}"


def case_on_moves_fingerprint():
    text = "Sherlock said it was trivial. Watson disagreed."
    model = "test-model"
    _set_knobs("false", "false")
    fp_local = cel.char_id_fingerprint(text, model)
    _set_knobs("true", "false")
    fp_hosted = cel.char_id_fingerprint(text, model)
    assert fp_local != fp_hosted, \
        "[case5] hosted mode must move the fingerprint so local checkpoints never resume"
    _set_knobs("false", "false")
    assert cel.char_id_fingerprint(text, model) == fp_local, \
        "[case5] the local fingerprint must be stable"


CASES = [
    ("1 knob off, thinking mode unchanged", case_off_thinking_mode_unchanged),
    ("2 knob off, legacy mode unchanged", case_off_legacy_mode_unchanged),
    ("3 knob on strips all thinking fields", case_on_strips_everything),
    ("4 knob on, build_model_settings clean", case_on_build_model_settings),
    ("5 knob on moves the fingerprint", case_on_moves_fingerprint),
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
                _restore_knobs()
    finally:
        _restore_knobs()

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\n{passed}/{len(results)} cases passed")
    if passed != len(results):
        for label, ok, e in results:
            if not ok:
                print(f"  FAILED: {label}: {e}")
        sys.exit(1)
    print("All hosted-provider test cases passed.")


if __name__ == "__main__":
    main()
