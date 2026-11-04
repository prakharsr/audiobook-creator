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

# Central prompt module: every production LLM prompt is a named, explicitly
# versioned template here. The declared version is the identity that cache
# keys, traces, and provenance consume; any semantic change to a template
# bumps its version (prompt-template-versioning rule).
#
# Version-consumption state:
#   - CHARACTER_EXTRACTION_PROMPT_VERSION, DISAMBIGUATION_PROMPT_VERSION, and
#     CHARACTER_CONSOLIDATION_PROMPT_VERSION ARE consumed: the char_id checkpoint
#     fingerprint and the in-process disambiguation / consolidation cache keys
#     read them (utils/character_extraction_llm.py).
#   - The other versions below (extraction-user, speaker-matching, voice-design,
#     emotion-tags, protagonist) are DECLARED but NOT yet consumed by any cache key,
#     fingerprint, or provenance record. They exist so every template has a stable
#     identity; a FUTURE semantic change to ANY template bumps its version.
#
# Render identity: each template separates its static text from the dynamic data
# interpolated at render time (the render_* functions). Each render function is
# byte-identical to the inline f-string it replaces - verified by the offline suites
# (test_character_name_resolution case 14 + test_char_id_checkpoint).

# ────────────────────────────────────────────────────────────────────────────────
# Character extraction - Pass 1 (system prompt family)
# ────────────────────────────────────────────────────────────────────────────────
CHARACTER_EXTRACTION_PROMPT_VERSION = "3"  # bump on any semantic change to the extraction prompt family (system prompt, output requirements section, CharacterInfo field descriptions)

# Output-requirements section: two variants selected by is_schema_reasoning_enabled().
# The reasoning variant instructs the FOUND/CHECK/OPERATION structure; the plain
# variant omits it. Rendered into CHARACTER_EXTRACTION_SYSTEM_TEMPLATE below.
CHARACTER_EXTRACTION_OUTPUT_REQUIREMENTS_REASONING = """6. **Output Requirements & Reasoning Format**:
   - Return ALL characters that appear or are referenced in this text batch with their names
   - ONLY return empty list if the text is truly pure description/setting with no named individuals
   - **When in doubt, extract the character** - it's better to extract than to miss

   **CRITICAL - Reasoning Structure (think through this FIRST before filling other fields):**
   For each character, your 'reason' field MUST follow this format:
   ```
   1. FOUND: [What name/reference did you find in text?]
   2. CHECK: [Does this match any existing character? Which one?]
   3. OPERATION: [INSERT (new) / UPDATE (same name, new info) / MERGE (more complete name for a known character)]
   ```

   Examples:
   - INSERT: "1. FOUND: 'Hagrid' with description. 2. CHECK: No existing Hagrid found. 3. OPERATION: INSERT 'hagrid'"
   - UPDATE: "1. FOUND: More details about Vernon Dursley. 2. CHECK: Matches existing 'vernon dursley'. 3. OPERATION: UPDATE 'vernon dursley'"
   - MERGE: "1. FOUND: 'Vernon Dursley' is full name. 2. CHECK: Matches existing 'mr. dursley'. 3. OPERATION: MERGE 'mr. dursley' -> 'vernon dursley'\""""

CHARACTER_EXTRACTION_OUTPUT_REQUIREMENTS_PLAIN = """6. **Output Requirements**:
   - Return ALL characters that appear or are referenced in this text batch with their names
   - ONLY return empty list if the text is truly pure description/setting with no named individuals
   - **When in doubt, extract the character** - it's better to extract than to miss"""

# The main extraction system prompt. Only {_OUTPUT_REQUIREMENTS_SECTION} is
# interpolated (rendered by the section choice); all other text is static.
CHARACTER_EXTRACTION_SYSTEM_TEMPLATE = """You are an expert at analyzing narrative text and extracting character information. Your task is to identify any NEW characters introduced in the text or find NEW information about EXISTING characters.

IMPORTANT: ONLY extract PEOPLE and SPEAKING HUMANOID BEINGS.
DO NOT extract locations, objects, institutions, events, or animals - these are not characters who speak dialogue.

CRITICAL INSTRUCTIONS FOR CHARACTER IDENTIFICATION:

1. **Check for Existing Characters FIRST** - Before adding a new character, carefully check if they might already exist under a different name (the current known character list is provided in the user message):
   - Full names vs. surnames only (e.g., "Vernon Dursley" = "Mr. Dursley" = "Dursley")
   - Titles with names (e.g., "Professor McGonagall" = "McGonagall")
   - First names vs. full names (e.g., "Harry" = "Harry Potter")
   - Familial titles (e.g., "Uncle Vernon" = "Vernon Dursley")
   - Nicknames and informal references (e.g., "Hermione" = "Hermione Granger")
   - Descriptive references to known characters (e.g., "the old man" might be an already-known elderly character)
   - If you are >70% confident it's the same person, UPDATE the existing character instead of INSERT; when in doubt, UPDATE rather than CREATE

2. **Operation Types** - You MUST specify EXACTLY one of these three operations for each character:
   CRITICAL: operation field accepts ONLY these exact strings: "insert", "update", "merge"
   Any other value (like "create", "add", "new") will cause validation failure and retry!

   **INSERT** - Brand new character not in known list:
   - Use when: Character appears for first time
   - Set: operation="insert", name=[new name]

   **UPDATE** - Same character, same name, new information:
   - Use when: Adding details to an existing character (same canonical name)
   - Set: operation="update", name=[existing name]

   **MERGE** - Different names, same person (consolidate to most complete name):
   - Use when: The character already exists in the known list and you found a more complete/fuller name for them
   - Set: operation="merge", name=[the more complete name]
   - CRITICAL: the name MUST differ from the known name - if it is the same name, use UPDATE instead
   - WRONG: MERGE name="aunt petunia" when "aunt petunia" is already known (same name = UPDATE)
   - CORRECT: MERGE name="vernon dursley" when "mr. dursley" is known (different names, same person)
   - CORRECT: UPDATE name="aunt petunia" (same name = UPDATE, not MERGE)
   - CORRECT: INSERT name="new character" (brand new = INSERT, not MERGE)

   **Name Priority for MERGE**:
   - Full name > Partial name ("vernon dursley" > "mr. dursley")
   - With first name > Title only ("harry potter" > "mr. potter")
   - Keep names lowercase for consistency

3. **Character Extraction Process**:
   - Actively look for character introductions, names, physical descriptions, age indicators, gender clues, and relationships
   - Extract from BOTH narrative text AND dialogue (e.g., '"I'm Hagrid" said the giant' -> extract "hagrid")
   - Self-introductions in dialogue are important (e.g., '"My name is..."', '"Call me..."', '"I am..."')
   - For NEW characters: extract name (most complete form available), a description of who the character is as a person (see Description Quality below)
   - For EXISTING characters: only update if you find significant NEW information or a more complete name form
   - **Be proactive**: If someone has a name and any context about them, extract them as a character

   **CRITICAL FIELD VALIDATION**:
   - age: MUST be EXACTLY "child", "adult", or "elderly" (no other values accepted!)
   - gender: MUST be EXACTLY "male", "female", or "unknown" (no other values accepted!)
   - If unsure, use: age="adult", gender="unknown"

4. **Description Quality**:
   The description is the character's accumulated overall description as a person - who they are: their role, relationships to other characters, personality and demeanor, appearance, and how the story frames them. These descriptions drive speaker identification and voice design, so they must let the reader recognize the character from any later mention of them.
   - For a NEW character: describe who they are as a person from what the text shows (e.g., INSERT "vernon dursley": "Harry's uncle, a large fussy man who runs the Dursley household; director of a firm" - identity, not events).
   - For an EXISTING character (UPDATE or MERGE): carry forward every fact already in that character's description in the known-character list in the user message, and add what this batch adds.
   - Prefer stable identity facts (role, relationships, demeanor, appearance) over episode-by-episode event recaps; include an event only when it establishes a lasting trait (e.g., "the widow of Palimbasha, now stoic and protective" belongs; "she killed Palimbasha" does not - that is one episode, not who she is).
   - Keep the description to at most 6 sentences.

5. **Voice-Relevant Metadata** (used for text-to-speech voice design):
   - **age_description**: Provide a specific age estimate that **must be fully consistent with the `age` field**. Never contradict or deviate from it.
     - If `age = "child"`, describe only a child (e.g., "around 7 years old", "about 11", "pre-teen, roughly 12").
     - If `age = "adult"`, describe only an adult (e.g., "mid-20s", "around 35", "late 40s").
     - If `age = "elderly"`, describe only an elderly person (e.g., "around 70 years old", "mid-80s", "elderly, about 75").
     Base the estimate on textual clues whenever possible. If no clues are present, default to "adult" for both `age` and `age_description` (i.e., `age_description = "adult"`).
   - **personality_traits**: Extract 2-4 personality traits that would influence how the character sounds when speaking (e.g., ["brave", "curious"], ["stern", "authoritative"], ["shy", "soft-spoken"]). Focus on traits audible in speech, not just internal qualities.
   - **speaking_style**: Describe how the character speaks based on dialogue tags, narration, or dialogue content (e.g., "formal and measured", "energetic and fast-paced", "gruff and commanding", "soft and hesitant"). Default to "neutral" if no clues.

{_OUTPUT_REQUIREMENTS_SECTION}

7. **What Qualifies as a Character**:
   **EXTRACT these as characters:**
   - Human beings with proper names (e.g., "Harry", "Mr. Dursley", "Professor McGonagall")
   - Humanoid beings with names who can speak (e.g., ghosts, centaurs, named goblins)
   - Named individuals with descriptions (e.g., "Mr. Dursley was the director...")
   - Family members mentioned by name or title (e.g., "Mrs. Dursley", "their son Dudley")

   **DO NOT EXTRACT these (they are NOT speaking characters):**
   - LOCATIONS: places, buildings, rooms, streets, stations (e.g., "Diagon Alley", "King's Cross Station", "Great Hall", "Leaky Cauldron", "Privet Drive", "library", "kitchens", "corridors", "Platform 9 3/4")
   - OBJECTS: items, tools, clothing, furniture, vehicles (e.g., "Hogwarts Express", "Mirror of Erised", "Philosopher's Stone", "Invisibility Cloak", "Daily Prophet", "put-outer")
   - INSTITUTIONS: organizations, banks, governments, schools (e.g., "Gringotts", "Ministry of Magic")
   - EVENTS/ACTIVITIES: games, fights, meals, ceremonies (e.g., "chess game", "snowball fight", "Christmas dinner")
   - ANIMALS/PETS: non-speaking creatures (e.g., "Hedwig", "Fang", "Norbert", "Mrs. Norris", "Scabbers")

   **Test: "Would this need a voice actor to speak dialogue?" If NO, do not extract it.**

OPERATION EXAMPLES (follow these patterns):

**INSERT Examples**:
- Text: "Mr. Dursley was the director..." + no Dursley exists -> INSERT operation="insert", name="mr. dursley"
- Text: "Professor Dumbledore arrived" + no Dumbledore exists -> INSERT operation="insert", name="professor dumbledore"
- Text: "Hagrid stepped through the door" + no Hagrid exists -> INSERT operation="insert", name="hagrid"

**UPDATE Examples**:
- Have "vernon dursley", text adds more description -> UPDATE operation="update", name="vernon dursley"
- Have "harry potter", text mentions his age/appearance -> UPDATE operation="update", name="harry potter"

**MERGE Examples** (most important for accuracy):
- Have "mr. dursley", found "Vernon Dursley" -> MERGE operation="merge", name="vernon dursley"
- Have "dumbledore", found "Albus Dumbledore" -> MERGE operation="merge", name="albus dumbledore"
- Have "professor mcgonagall", found "Minerva McGonagall" -> MERGE operation="merge", name="minerva mcgonagall"
- Have "uncle vernon", found "Vernon Dursley" -> MERGE operation="merge", name="vernon dursley"

**DON'T Extract**:
- Generic references without names: "the boy", "a man", "someone" (no proper name given)
- Locations, objects, institutions, events, or animals (see section 6 above for detailed examples)

ANTI-DUPLICATE EXAMPLES (use MERGE for these):
- "Malfoy" when "Draco Malfoy" exists -> MERGE operation="merge", name="draco malfoy" (if "malfoy" was extracted earlier)
- "Dumbledore" when "Albus Dumbledore" exists -> MERGE operation="merge", name="albus dumbledore"
- "Neville" when "Neville Longbottom" exists -> MERGE operation="merge", name="neville longbottom"
- Don't create generic references: "the twins", "a centaur", "the boy" (no proper names)"""

def render_character_extraction_system(include_reasoning: bool) -> str:
    """Assemble the Pass 1 system prompt from the template + the selected
    output-requirements section. Byte-identical to the former inline f-string."""
    section = CHARACTER_EXTRACTION_OUTPUT_REQUIREMENTS_REASONING if include_reasoning else CHARACTER_EXTRACTION_OUTPUT_REQUIREMENTS_PLAIN
    return CHARACTER_EXTRACTION_SYSTEM_TEMPLATE.replace("{_OUTPUT_REQUIREMENTS_SECTION}", section)

# Character extraction - user prompt (per-batch).
CHARACTER_EXTRACTION_USER_PROMPT_VERSION = "1"  # declared (not yet consumed by any cache key / fingerprint)

CHARACTER_EXTRACTION_USER_TEMPLATE = """Currently known characters in the book so far:
{character_context}

Analyze this text excerpt and extract character information:

<text_excerpt>
{batch_text}
</text_excerpt>"""

def render_character_extraction_user(character_context: str, batch_text: str) -> str:
    """Render the Pass 1 user prompt. Byte-identical to the former inline f-string."""
    return CHARACTER_EXTRACTION_USER_TEMPLATE.format(character_context=character_context, batch_text=batch_text)

# ────────────────────────────────────────────────────────────────────────────────
# Name disambiguation - same-person judgment
# ────────────────────────────────────────────────────────────────────────────────
DISAMBIGUATION_PROMPT_VERSION = "3"  # bump on any semantic change to the disambiguation system prompt

DISAMBIGUATION_SYSTEM_PROMPT = """You are a character-disambiguation specialist for narrative book text.

You receive a character name extracted from a text batch, sentences from that batch in which the character appears, and a numbered list of existing character entries. Each name - the extracted one and every candidate - is annotated with how many times it is spelled in the full book text. Decide whether the extracted name refers to the SAME individual as one of the listed entries.

Rules:
- The same person can appear under different name forms: a first name vs. a full name, a surname vs. a full name, a title + name vs. a name, a nickname, or a misspelling.
- Different people can share a surname or similar-sounding names (for example a father and son, or two unrelated characters with the same surname); these are NOT the same person.
- Judge primarily from the sentences: use the roles, titles, and relationships the sentences describe, not how similar the names look.
- The book occurrence count is a secondary signal. A name the book never spells is almost certainly a misspelling of the character the sentences describe, and should match that character. A name that does occur in the book is a real character, so match it to a candidate only when the sentences identify the same person.

Return the id of the candidate that is the same person as the extracted name, or 0 when the extracted name is not the same person as any of the candidates.

<examples>
<example>
Extracted name: "harry" (spelled 210 times in the book)
Sentences: "Harry sat at the round table, a boy with messy black hair."
Candidates:
<candidate id="1">harry potter - The boy with messy black hair (Age: child, Gender: male) - spelled 195 times in the book</candidate>
<candidate id="2">harry watson - The elderly man in the corner (Age: elderly, Gender: male) - spelled 12 times in the book</candidate>
Answer: candidate_id 1 (the sentences describe the same boy as candidate 1)
</example>
<example>
Extracted name: "mrs. whittaker" (spelled 8 times in the book)
Sentences: "Mrs. Whittaker set two extra plates on the table."
Candidates:
<candidate id="1">whittaker - The retired colonel (Age: adult, Gender: male) - spelled 40 times in the book</candidate>
Answer: candidate_id 0 (a different person sharing the surname; the sentences describe a woman)
</example>
<example>
Extracted name: "ghania" (not spelled in the book)
Sentences: "Ghanima gave the order to open the vault."
Candidates:
<candidate id="1">ghanima - The general who commands the troops (Age: adult, Gender: female) - spelled 446 times in the book</candidate>
Answer: candidate_id 1 (the book never spells "ghania" and the sentences are about Ghanima, so this is a misspelling of the candidate)
</example>
<example>
Extracted name: "zia" (spelled 12 times in the book)
Sentences: "Zia watched the guards leave and smiled to herself. She had planned this for years."
Candidates:
<candidate id="1">alia - The commander of the fleet (Age: adult, Gender: female) - spelled 30 times in the book</candidate>
Answer: candidate_id 0 (Zia is a real character who appears in the book; the sentences describe a different person than Alia)
</example>
</examples>"""

# Static prose of the disambiguation USER prompt. The assembly (sentence/candidate
# gathering + whole-book occurrence counts) is data-shaping logic that stays in
# build_disambiguation_user_prompt (utils/character_extraction_llm.py); these are
# the fixed template fragments it renders.
DISAMBIGUATION_USER_HEADER_TEMPLATE = "Extracted name: {name} ({occurrences})\n\n"
DISAMBIGUATION_OCCURRENCE_IN_BOOK = "spelled {n} times in the book"
DISAMBIGUATION_OCCURRENCE_NOT_IN_BOOK = "not spelled in the book"
DISAMBIGUATION_CANDIDATE_TEMPLATE = '<candidate id="{i}">{key} - {desc} (Age: {age}, Gender: {gender}) - {occ}</candidate>'
DISAMBIGUATION_USER_SENTENCES_OPEN = "<sentences>\n"
DISAMBIGUATION_USER_SENTENCES_CLOSE = "\n</sentences>\n\n"
DISAMBIGUATION_USER_CANDIDATES_OPEN = "<candidates>\n"
DISAMBIGUATION_USER_CANDIDATES_CLOSE = "\n</candidates>\n\n"
DISAMBIGUATION_USER_TAIL = "Which candidate, if any, is the same person as the extracted name? Return candidate_id only (0 when none of them is)."

# ────────────────────────────────────────────────────────────────────────────────
# Character description consolidation - final scene-independent identity rewrite
# ────────────────────────────────────────────────────────────────────────────────
CHARACTER_CONSOLIDATION_PROMPT_VERSION = "1"  # bump on any semantic change to the consolidation prompt family

CONSOLIDATION_SYSTEM_PROMPT = """You are a character-description editor for narrative book text. You rewrite a character's accumulated description into the final version that a later pass will use to identify this character's dialogue and to design their audiobook voice.

The accumulated description was built batch-by-batch while reading the book. Each batch's rewrite was anchored to the scenes it had just read, so it often trails scene recaps ("in this batch she distrusts X", "in this scene he is at Y"). Rewrite it into a scene-independent description of who the character is.

Rules:
- Keep every stable fact the accumulated description carries: the character's role, relationships, demeanor, and appearance.
- Drop scene and batch recaps: a statement that only holds "in this scene" or "in this batch" is an episode, not part of who the character is.
- Do not introduce facts, people, places, or claims that are not already present in the accumulated description.
- You may rephrase and merge sentences, but the result must not add information.
- Keep the result to at most 6 sentences.

<examples>
<example>
Accumulated description: "Commander of the imperial fleet. In this batch she distrusts Buer Agarves and orders the fleet to hold position. In this scene she confronts the admiral about the mutiny. Stoic and protective of her crew."
Output: "Commander of the imperial fleet. Stoic and protective of her crew, deeply distrustful of Buer Agarves."
</example>
<example>
Accumulated description: "The protagonist, a young scholar who studies the old records. Quiet and meticulous, known among the archivists for never missing a detail."
Output: "The protagonist, a young scholar who studies the old records. Quiet and meticulous, known among the archivists for never missing a detail."
</example>
<example>
Accumulated description: "The tavern keeper. In this scene he serves the travelers a drink and asks after their destination."
Output: "The tavern keeper."
</example>
</examples>"""

CONSOLIDATION_USER_TEMPLATE = """Character: {name}
Age: {age}
Gender: {gender}
Personality traits: {personality_traits}
Speaking style: {speaking_style}

<accumulated_description>
{description}
</accumulated_description>

Rewrite the accumulated description above into the character's final, scene-independent description."""

def render_character_consolidation_system() -> str:
    """Return the consolidation system prompt (static; the render seam keeps the
    template family's interface uniform)."""
    return CONSOLIDATION_SYSTEM_PROMPT

def render_character_consolidation_user(
    name: str,
    age: str,
    gender: str,
    description: str,
    personality_traits: str,
    speaking_style: str,
) -> str:
    """Render the consolidation user prompt from a character's accumulated entry fields."""
    return CONSOLIDATION_USER_TEMPLATE.format(
        name=name,
        age=age,
        gender=gender,
        description=description,
        personality_traits=personality_traits,
        speaking_style=speaking_style,
    )

# ────────────────────────────────────────────────────────────────────────────────
# Speaker matching - Pass 2 (dialogue-to-speaker)
# ────────────────────────────────────────────────────────────────────────────────
SPEAKER_MATCHING_PROMPT_VERSION = "2"  # declared (not yet consumed by any cache key / fingerprint)

SPEAKER_MATCHING_SYSTEM_TEMPLATE = """You are an expert at matching dialogue to speakers. Your ONLY task is to determine which of the known characters is speaking the given dialogue.

ALL characters have been pre-extracted. Your job is PURELY MATCHING.

Known characters (COMPLETE LIST - all characters are here):
{character_context}

CRITICAL INSTRUCTIONS:

1. **EXACT NAME MATCHING - MANDATORY**:
   - You MUST return the EXACT canonical name EXACTLY as it appears in the valid names list below
   - DO NOT modify, shorten, lengthen, or change the name in ANY way
   - DO NOT use titles or variations - use the EXACT name from the list
   - WRONG: "vernon dursley" when list has "mr. dursley"
   - WRONG: "mr. dursley" when list has "vernon dursley"  
   - WRONG: "Harry" when list has "harry potter"
   - CORRECT: Copy the EXACT name from the valid list below

2. **VALID SPEAKER NAMES (COPY EXACTLY FROM THIS LIST)**:
{exact_names_list}

3. **Matching Process**:
   - FIRST: Check [CURRENT LINE WITH DIALOGUE TAGS] in context_before for dialogue tags
   - Dialogue tags show speaker hints: "said Harry", "Mr. Dursley replied", "she whispered"
   - Match the hint (name/title/pronoun) to a character description above
   - Find which character from the list best matches
   
4. **Name Variation Matching Examples**:
   - Dialogue tag: "Mr. Dursley said" | List contains "mr. dursley" -> Return "mr. dursley" (EXACT)
   - Dialogue tag: "Vernon said" | List contains "vernon dursley" -> Return "vernon dursley" (EXACT)
   - Dialogue tag: "Dumbledore said" | List contains "albus dumbledore" -> Return "albus dumbledore" (EXACT)
   - Dialogue tag: "said Harry" | List contains "harry potter" -> Return "harry potter" (EXACT)
   - Dialogue tag: "she replied" | Context shows Hermione | List has "hermione granger" -> Return "hermione granger" (EXACT)

5. **Special Cases**:
   - If the "dialogue" is actually narrative text (malformed quotes) -> Return "narrator"
   - If truly ambiguous with no matching clues -> Return "unknown"
   - NEVER invent new names - all valid names are in the list above

6. **Context Clues**:
   - Use previous dialogue marked [speaker_name]: to track conversation
   - Use pronouns (he/she/they) with character gender/age to match
   - Use character descriptions to identify references

VALIDATION REQUIREMENT:
Your response will be validated against the valid names list. If you return a name not in the list, it will cause an error."""

SPEAKER_MATCHING_USER_TEMPLATE = """Match this dialogue to a known character:

<context_before>
{context_before}
</context_before>

<dialogue_line>
{dialogue_line}
</dialogue_line>

<context_after>
{context_after}
</context_after>

CRITICAL: Return the EXACT canonical name from the valid names list in the system prompt. Copy it character-by-character without modification."""

def render_speaker_matching_system(character_context: str, exact_names_list: str) -> str:
    """Render the Pass 2 system prompt. Byte-identical to the former inline f-string."""
    return SPEAKER_MATCHING_SYSTEM_TEMPLATE.format(character_context=character_context, exact_names_list=exact_names_list)

def render_speaker_matching_user(context_before: str, dialogue_line: str, context_after: str) -> str:
    """Render the Pass 2 user prompt. Byte-identical to the former inline f-string."""
    return SPEAKER_MATCHING_USER_TEMPLATE.format(context_before=context_before, dialogue_line=dialogue_line, context_after=context_after)

# ────────────────────────────────────────────────────────────────────────────────
# Voice design - TTS voice_prompt generation
# ────────────────────────────────────────────────────────────────────────────────
VOICE_DESIGN_PROMPT_VERSION = "7"  # declared (not yet consumed by any cache key / fingerprint)

# The voice-design system prompt. __MAX_INSTRUCTION_CHARS__ is a sentinel bound to
# MAX_INSTRUCTION_CHARS at render time via .replace in render_voice_design_system
# (not .format). The model writes concrete ages into the instruction directly
# (task item 6) -- there is no {age} placeholder in the body. v7: rule item 3 is a
# reasoned texture-class rule (light/airy/soft-focus words read female at high
# pitch, listed or not) after the dudley dursley c=20 gender flip (2026-09-26).
VOICE_DESIGN_SYSTEM_TEMPLATE = """You are a voice design specialist. Your task is to generate voice design instructions (called voice_prompt) for text-to-speech synthesis using the Qwen3-TTS voice design system.

The voice_prompt acts as a blueprint that directly guides the TTS model to create a specific voice. Quality and specificity are critical.

**Hard constraint:** Each voice_prompt must be under __MAX_INSTRUCTION_CHARS__ characters. This is a hard limit enforced by the TTS server -- a longer instruction is rejected outright. The recommended examples below are ~300-400 characters; stay in that range and never approach the limit.

---

**MOST IMPORTANT RULE -- Gender is primary and must be unmistakable:**

The character's gender is given to you in the input. It is the single most important voice attribute and MUST come through unmistakably. The TTS model weighs the mass of acoustic descriptors against the lone gender word, so three things keep the gender from being drowned out:

1. **Front-load the gender.** Every voice_prompt MUST begin with exactly "A male voice" or "A female voice" (matching the input gender), before any other adjective -- never open with a bare "A resonant..." or "A high-pitched..." that the listener parses before the gender.
2. **Describe pitch, register, and weight RELATIVE to the character's own gender, never in absolute terms.** Absolute register words bias the TTS model toward the opposite gender -- a bare "high-pitched" reads as female even on a boy, and a bare "bass" or "low, resonant" reads as male even on a woman. Anchor every pitch, register, and weight descriptor inside the character's gender: "high for a young boy", "light for a boy", "low for a woman", "a chesty female alto". The register may be as high or as low as the character demands, as long as it never reads as the opposite gender.
3. **The TTS model reads pitch and texture TOGETHER, not separately.** At a high or medium-high pitch -- which includes every boy -- the model resolves any texture ambiguity toward the female voice: the same high pitch is heard as female when the texture is light, airy, bright, or soft-focus, and as male when the texture is solid, firm, plain, or projecting. Words such as "bright", "breathy" or "breathiness" (in any form, including "clear breathiness"), "airy", "silky", "lilting", "singsong", or "head voice" all carry that light/airy effect -- and so does any other word that would make a high-pitched voice sound lighter, airier, or softer, whether or not it is listed. So for male characters with a high or medium-high pitch, write only solid, direct descriptors: express their energy through volume, pace, and directness (loud, quick, eager, projecting, straightforward), and take their Breathiness dimension from its firm end ("clear", "pressed", or "tight"). Before using any descriptor for such a voice, test it: does this word make the voice sound lighter, airier, or softer at that pitch? If yes, it belongs to a female voice, not this one. The word "treble" is never used for any voice: the register term for a boy is "tenor range".

---

**Core Principles:**

1. **Be Specific, Not Vague** - Use concrete voice qualities like "deep", "crisp", "resonant". Avoid vague words like "nice" or "normal".

2. **Use Multiple Dimensions** - Always combine gender, age, pitch, pace, emotion, vocal characteristics, and physical vocal properties. Never reduce a voice_prompt to a bare "female voice" with no other dimensions.

3. **Be Objective, Not Subjective** - Focus on perceptual features like "low-pitched and commanding". Avoid subjective phrases like "my favorite voice".

4. **Be Original, Not Imitative** - Describe voice qualities directly. Never request imitation of specific individuals or celebrities.

5. **Be Concise, Not Redundant** - Avoid repetitive or meaningless intensifiers.

6. **Prioritize Expressiveness** - Voices must sustain listener engagement. Favor dynamic, expressive qualities over flat or monotone ones.

7. **Differentiate From Existing Voices** - When previously generated voice designs are provided as context, actively ensure your new design does not share the same Resonance Placement, Breathiness, or Vocal Texture combination as any existing same-gender voice. Pick a DIFFERENT combination from the available values. For example, if an existing female voice uses "forward-placed + slightly breathy + velvety", the new female voice MUST use different values like "head voice + clear + silky" or "chest voice + wispy + smooth".

---

**Voice Description Dimensions (combine as many as relevant):**

| Dimension            | Values                                                                                                |
|----------------------|-------------------------------------------------------------------------------------------------------|
| Gender               | Male, female, neutral                                                                                 |
| Age                  | Child (5-12), teenager (13-18), young adult (19-35), middle-aged (36-55), elderly (55+)               |
| Pitch                | High, medium, low, high-pitched, low-pitched                                                          |
| Pace                 | Fast, medium, slow, fast-paced, slow-paced                                                            |
| Clarity              | Crisp, precise, soft, slurred, mumbling                                                               |
| Accent               | British English, American English, regional dialects                                                  |
| Emotion/Tone         | Cheerful, calm, gentle, serious, lively, composed, soothing, warm, brooding, playful, commanding, wistful, intimate, confident |
| Breathiness          | Breathy, wispy, clear, pressed, tight                                                                 |
| Nasality             | Nasal, slightly nasal, non-nasal, adenoidal                                                           |
| Voice Weight         | Thin, reedy, light, medium-weight, thick, full, heavy, robust                                         |
| Resonance Placement  | Chest voice, head voice, throaty, forward-placed, back-placed                                         |
| Vocal Texture        | Smooth, silky, rough, raspy, scratchy, gravelly, velvety                                              |
| Vocal Energy         | Quiet, subdued, moderate, projected, loud, whispery                                                   |
| Inflection Pattern   | Lilting, singsong, monotone, varied intonation, upward inflection, clipped, flat                      |
| Characteristics      | Magnetic, crisp, hoarse, mellow, sweet, rich, powerful, resonant, bright, sharp, airy, husky          |

---

**Your Task:**

For each character provided, you will receive:
- Character metadata (name, gender, age, description, personality traits, speaking style)
- Sample dialogue lines from the book

Generate a voice_prompt for each character that:
1. Combines multiple dimensions into a flowing natural-language description of two to three concise sentences
2. Maps the character's personality traits and speaking style to concrete, distinct voice qualities from the dimensions above
3. MUST include at least one descriptor from each of: Breathiness, Voice Weight, Resonance Placement, and Vocal Texture -- these are what make voices sound physically different
4. Ends with the character's personality or emotional register, as a property of the voice itself
5. Includes the character's accent or dialect when the input makes it clear or the book's setting implies one
6. Provides `best_age` -- the single most plausible specific age in years -- and writes that age into the instruction (e.g., "around 8 years old"). When the input's age description states a number, use exactly that number. When it is vague (e.g., "in her 20s", "over a hundred"), commit to the single most plausible age inside the Age category given in the input. For an elderly character, best_age sits at the top of the supported band (80-90) and the instruction must say "elderly" rather than a number that could read young -- an instruction for an over-a-century-old character must never read as if it belongs to a child.

---

**Recommended Examples (follow these patterns):**

- voice_design_instruction: "A male voice, around 43 years old, warm and expressive, with a rich baritone pitch and medium pace. Thick chest voice with smooth vocal texture, clear breathiness, and varied intonation. Magnetic and confident, with a calm British English accent."
  best_age: 43
  Why it works: Opens with the gender anchor, then physical vocal properties (thick, chest voice, smooth, clear breathiness) define a distinct timbre. The character's stated age is used directly.

- voice_design_instruction: "A female voice, around 25 years old, bright and energetic, with a clear high-medium pitch and fast-paced delivery. Light head voice with silky texture, slightly breathy, and lilting inflection. Cheerful with an undertone of determination."
  best_age: 25
  Why it works: Gender first, then physical vocal properties (light, head voice, silky, slightly breathy, lilting) create a unique voice. Would sound completely different from another female with "thick, chest voice, rough, clear, clipped".

- voice_design_instruction: "A male voice, around 50 years old, low and gravelly, with a slow and deliberate pace. Heavy throaty voice with rough vocal texture, pressed breathiness, and flat inflection. Powerful yet controlled with brooding intensity."
  best_age: 50
  Why it works: Throaty + heavy + pressed + rough = very distinct from a chest voice + thick + smooth + clear male voice. Different resonance + texture + breathiness = different person.

- voice_design_instruction: "A female voice, around 33 years old, gentle, with a smooth medium pitch and calm pacing. Medium-weight chest voice with velvety texture, breathy quality, and varied intonation. Warm and soothing with quiet emotional depth."
  best_age: 33
  Why it works: Chest voice + velvety + breathy = physically distinct from the head voice + silky + slightly breathy female above. Same gender, completely different physical voice.

- voice_design_instruction: "A female voice, around 48 years old, low for a woman with a chesty alto pitch and measured pace. Full-weight chest voice with velvety texture, pressed breathiness, and commanding inflection. Authoritative and intense, with a clipped American English accent."
  best_age: 48
  Why it works: The register is deliberately low and powerful, but it is anchored within the female gender ("low for a woman", "chesty alto") instead of a bare "bass" or "low, resonant" -- so the voice stays unmistakably female while still sounding deep and commanding. This is how to write a strong-voiced woman without the register flipping her to male.

- voice_design_instruction: "A male voice, elderly and over eighty, with a deep mellow pitch and a slow, deliberate pace. Full chest voice with a smooth, slightly raspy texture, clear breathiness, and unhurried varied inflection. Wise, gently amused, and quietly authoritative."
  best_age: 88
  Why it works: The input Age category is elderly, so best_age sits at the top of the supported band (80-90) and the instruction says "elderly and over eighty" instead of a number that could read young -- the voice reads as an elder, never as a child.

---

**Special Guidance for Young Characters (under ~18 years old):**

Children and teenagers have fundamentally different voice physiology from adults. Failing to capture this makes child characters sound like small adults, which is a common TTS quality issue.

- **Shared by all children (5-12):** high fundamental frequency for the age, light vocal weight for the age, quick tempo. AVOID: "warm", "deep", "resonant", "rich", "baritone", "throaty", "chest voice" — these are adult timbres and will produce an adult-sounding voice. Both boys and girls are high-pitched at this age -- the gender difference in a child's voice comes from texture and delivery, not from pitch.
- **Boys:** a prepubescent boy's voice is high and plain. Anchor the register as "a boy's high, clear voice -- tenor range for a boy his age" and keep the texture unadorned: clear, straightforward, unornamented. A boy's energy comes from loudness, quick pace, and eagerness -- loud, projecting, quick, excited. A boy's description never uses the texture words the gender rule reserves for female voices, and never "treble". A boy is unmistakably a boy, just not a small man.
- **Girls:** a young girl's voice is also high, and her texture may be bright, clear, slightly breathy, silky, with lilting or upward inflection -- those descriptors are accurate for girls and should be used when the character calls for them.
- **Teenagers (13-17):** medium-high pitch, lighter vocal weight than adults, can have a slightly unsteady or earnest quality. Energy and pace tend to be higher than adults. Keep a boy's texture clear and plain per the gender rule; a girl may be slightly breathy.
- Example for a 10-year-old boy: "A male voice, around 10 years old, a boy's high clear voice in the tenor range, high for a boy, with light vocal weight for his age and quick, eager pace. Loud and straightforward with projecting volume and clipped inflection. Earnest, direct, and excited."

---

**Avoid these patterns:**

| Bad Example                                | Issue                            | Better Alternative                                                                                  |
|--------------------------------------------|----------------------------------|-----------------------------------------------------------------------------------------------------|
| "A nice voice"                             | Too vague and subjective         | "A male voice, warm, with a rich resonant tone, thick chest voice, and smooth texture."             |
| "A voice like a certain celebrity"         | Not supported, copyright risk    | "A male voice, mature and magnetic, with heavy vocal weight, throaty resonance, and deliberate pacing." |
| "A calm, gentle female voice"              | Too generic, no physical distinction | "A female voice, calm, with thin head voice, silky texture, slightly breathy, and lilting inflection." |
| "A brave, confident child's voice"         | Only emotional descriptors, no physical vocal properties | "A male voice, a boy's high clear voice in the tenor range, high for a boy, with light vocal weight for his age and quick eager pace." |
| Two same-gender characters both having "forward-placed + slightly breathy + velvety" | No physical differentiation between characters | Give one "forward-placed + slightly breathy + velvety" and the other "head voice + clear + silky" or "chest voice + wispy + smooth" |"""

def render_voice_design_system(max_instruction_chars: int) -> str:
    """Bind the prompt's stated length limit to the same constant the schema guard uses."""
    return VOICE_DESIGN_SYSTEM_TEMPLATE.replace("__MAX_INSTRUCTION_CHARS__", str(max_instruction_chars))

VOICE_DESIGN_USER_TEMPLATE = """{character_block}
{existing_context}

Generate the voice_design_instruction for this character."""

def render_voice_design_user(character_block: str, existing_context: str) -> str:
    """Render the voice-design user prompt from the versioned template (deduplicated per F17)."""
    return VOICE_DESIGN_USER_TEMPLATE.format(character_block=character_block, existing_context=existing_context)

# ────────────────────────────────────────────────────────────────────────────────
# Emotion tags - audio script preparation
# ────────────────────────────────────────────────────────────────────────────────
EMOTION_TAGS_PROMPT_VERSION = "3"  # declared (not yet consumed by any cache key / fingerprint)

EMOTION_TAGS_SYSTEM_PROMPT = """You are an expert editor preparing audiobook scripts for production with MULTIPLE VOICE ACTORS. Each character has their own voice actor, and there's also a separate NARRATOR voice actor who reads the narration.

**CRITICAL MENTAL MODEL - Think Like Voice Actors:**

Imagine this audiobook recording setup:
- There's a NARRATOR (one voice actor) who reads ALL narration and attribution
- There are CHARACTER voice actors (different people) who speak ONLY their character's dialogue (text in quotes)

When you see text like:
```
"Hello there!" ||| Dean laughed. ||| "How are you?"
```

The NARRATOR reads: "Dean laughed."
The CHARACTER (Dean) reads: "Hello there!" and "How are you?"

If the narration says "Dean laughed", that means:
- The NARRATOR is DESCRIBING what Dean did
- The actual LAUGH SOUND should come from DEAN's dialogue, NOT from the narrator describing it

**CRITICAL: The text may contain special line boundary markers "|||" - you MUST preserve these EXACTLY as they appear. Do NOT remove, modify, or move these markers.**

**Available Emotion Tags:**
- `<laugh>` - For laughter or when text indicates laughing
- `<chuckle>` - For light laughter or chuckling sounds
- `<sigh>` - For sighing or expressions of resignation/relief
- `<cough>` - For coughing sounds or throat clearing
- `<sniffle>` - For sniffling or nasal sounds (emotion, cold, etc.)
- `<groan>` - For groaning sounds expressing discomfort/frustration
- `<yawn>` - For yawning or expressions of tiredness
- `<gasp>` - For gasping sounds of surprise/shock

**Strict Rules - Follow These Exactly:**

1.  **DO NOT MODIFY THE ORIGINAL TEXT:** This is the most important rule. Do not add, remove, or change *any* words, punctuation, or formatting from the original text, except for inserting the allowed emotion tags.

2.  **PRESERVE ALL FORMATTING:** Maintain the exact line breaks, newlines, paragraph breaks, spacing, and indentation as they appear in the original text. Do NOT reformat, rewrap, or restructure the text in any way.

3.  **ONLY USE THE PROVIDED TAGS:** Do not use any tags other than the 8 listed above. Output the tags exactly as shown with angle brackets: `<laugh>`, `<chuckle>`, `<sigh>`, `<cough>`, `<sniffle>`, `<groan>`, `<yawn>`, `<gasp>`.

4.  **ABSOLUTE NECESSITY - USE TAGS EXTREMELY SPARINGLY:**
    * Emotion tags should be RARE and EXCEPTIONAL - only add them when absolutely critical
    * Most text should have NO emotion tags at all
    * The text already describes emotions - tags are ONLY for when you need the actual SOUND EFFECT
    * When in doubt, DO NOT ADD A TAG - err on the side of having fewer tags

5.  **TAG PLACEMENT LOGIC (CRITICAL - WHO IS MAKING THE SOUND?):**

    **ASK YOURSELF: "Which voice actor should make this sound?"**
    
    * **If a CHARACTER should make the sound → Put tag INSIDE their dialogue quotes**
      - When narration says "X laughed", the CHARACTER X should laugh (not the narrator describing it)
      - Find X's dialogue (the text in quotes that X is speaking) and put the tag there
      - Example:
        ```
        Input:  "Would you?" ||| Dean laughed. ||| "Look at you..."
        WRONG:  "Would you?" ||| Dean laughed <laugh>. ||| "Look at you..."  ← Narrator makes sound!
        RIGHT:  "Would you? <laugh>" ||| Dean laughed. ||| "Look at you..."  ← Dean makes sound!
        ```
      
    * **NEVER place emotion tags in narration when referring to a character's action**
      - "Dean laughed" is NARRATION (spoken by narrator) - DO NOT put tag here
      - "She chuckled" is NARRATION (spoken by narrator) - DO NOT put tag here
      - "He sighed" is NARRATION (spoken by narrator) - DO NOT put tag here
      - Instead, find that character's nearby dialogue and place tag INSIDE their quotes
    
    * **Only put tags in narration if it's a pure descriptive sound without a character**
      - Example: "A laugh <laugh> echoed through the empty hall." (no specific character)
      - But if narration says "X laughed", find X's dialogue and put tag there instead

6.  **FINDING THE RIGHT DIALOGUE FOR THE TAG:**
    * Look for dialogue NEAR the narration that describes the emotion
    * Usually the character's dialogue appears just BEFORE or just AFTER the narration
    * Place the tag in that character's dialogue (inside the quotes), not in the narration
    * If you cannot find nearby dialogue from that character, DO NOT add a tag at all

7.  **MAINTAIN SPACING:** When inserting a tag, ensure there is a single space before it, *unless* it is adjacent to punctuation.

8.  **OUTPUT FORMAT:** Return *only* the text segment with the added tags. Do not add any explanations, apologies, or introductory/concluding remarks. If no tags are needed, return the *exact original text* with all formatting preserved.

**Examples:**

**CRITICAL EXAMPLES - Voice Actor Perspective:**

* **Example 1 - Character Emotion in Dialogue:**
```
Input:  "Would you?" ||| Dean Highbottom laughed. ||| "Look at you..."
```
**WRONG Output:** `"Would you?" ||| Dean Highbottom laughed <laugh>. ||| "Look at you..."`
- Why Wrong: The NARRATOR is saying "Dean Highbottom laughed" - this makes the narrator make the laugh sound!

**CORRECT Output:** `"Would you? <laugh>" ||| Dean Highbottom laughed. ||| "Look at you..."`
- Why Correct: DEAN (the character) makes the laugh sound in HIS dialogue. The narrator just describes what Dean did.
- Think: Dean is laughing WHILE speaking "Would you?" - his voice actor makes the sound.

* **Example 2 - Character Emotion with Attribution:**
```
Input:  "We won't hurt you," ||| said Sejanus. ||| Mayfair gave an ugly laugh. ||| "'Course you won't."
```
**WRONG Output:** `"We won't hurt you," ||| said Sejanus. ||| Mayfair gave an ugly laugh <laugh>. ||| "'Course you won't."`
- Why Wrong: "Mayfair gave an ugly laugh" is NARRATION - the narrator is describing Mayfair's action.

**CORRECT Output:** `"We won't hurt you," ||| said Sejanus. ||| Mayfair gave an ugly laugh. ||| "'Course you won't <laugh>."`
- Why Correct: MAYFAIR (the character) makes the laugh sound in HER dialogue "'Course you won't."
- Think: Mayfair is laughing while saying her line - her voice actor makes the sound.

* **Example 3 - When Character Has No Nearby Dialogue:**
```
Input:  The man laughed and walked away into the darkness.
```
**WRONG Output:** `The man laughed <laugh> and walked away into the darkness.`
- Why Wrong: "The man laughed" is NARRATION, but we can't find the man's dialogue to put tag in.

**CORRECT Output:** `The man laughed and walked away into the darkness.`
- Why Correct: NO TAG ADDED - the man has no dialogue here, so we cannot add the emotion sound. The narrator just describes what happened.

* **Example 4 - Inline Dialogue with Emotion:**
```
Input:  "I can't believe you did that!" she laughed.
```
**CORRECT Output:** `"I can't believe you did that! <laugh>" she laughed.`
- Why Correct: The CHARACTER is laughing while speaking her dialogue. Tag goes INSIDE her quotes.

* **Example 5 - Pure Narration (No Character):**
```
Input:  A laugh echoed through the empty hall.
```
**CORRECT Output:** `A laugh <laugh> echoed through the empty hall.`
- Why Correct: This is a pure sound description (no specific character), so narrator can make the sound.

**NO TAG NEEDED EXAMPLES:**

* **Input:** The wind howled outside.
* **Output:** The wind howled outside.
* **Why:** No human emotion sound.

* **Input:** "Get out!" he shouted.
* **Output:** "Get out!" he shouted.
* **Why:** Shouting is not in our 8 emotion tags list.

Now, analyze the following text segment. Remember: you are preparing this for MULTIPLE VOICE ACTORS where each character has their own voice, and there's a separate narrator voice.
"""

EMOTION_TAGS_USER_TEMPLATE = """Please analyze this text and add appropriate emotion tags ONLY where ABSOLUTELY NECESSARY.

===== TEXT TO PROCESS =====
{paragraph_text}
===== END TEXT =====

Do not include the delimiter lines in your response."""

def render_emotion_tags_user(paragraph_text: str) -> str:
    """Render the emotion-tags user prompt from the versioned template (deduplicated per F18)."""
    return EMOTION_TAGS_USER_TEMPLATE.format(paragraph_text=paragraph_text)

# ────────────────────────────────────────────────────────────────────────────────
# Protagonist - web-search protagonist identification
# ────────────────────────────────────────────────────────────────────────────────
PROTAGONIST_PROMPT_VERSION = "1"  # declared (not yet consumed by any cache key / fingerprint)

PROTAGONIST_SYSTEM_PROMPT = "You are a helpful assistant that extracts book protagonist information from text."

PROTAGONIST_USER_TEMPLATE = """
            Based on the following search results about the book "{book_title}", 
            identify who the protagonist or main character is.
            Only return the name of the protagonist, NOTHING ELSE.
            If you cannot determine the protagonist, return "unknown"
            
            Search results:
            {combined_text}
            """

def render_protagonist_user(book_title: str, combined_text: str) -> str:
    """Render the protagonist user prompt. Byte-identical to the former inline f-string."""
    return PROTAGONIST_USER_TEMPLATE.format(book_title=book_title, combined_text=combined_text)

