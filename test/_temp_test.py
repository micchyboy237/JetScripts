"""
Person-Relevant Noun Extractor

This module extracts and categorizes nouns (including n-grams) that are semantically
related to persons from text or word lists. It uses an LLM to filter out non-person
related items and classify person-related nouns into semantic categories.

Usage Examples:

    Example 1: Processing a list of isolated words
    >>> text = "- mother\\n- John\\n- car\\n- doctor\\n- Paris"
    >>> result = extract_person_relevant_nouns(text)
    >>> for noun in result.relevant_nouns:
    ...     print(f"{noun.noun}: {noun.category}")
    mother: family_member
    doctor: role

    Example 2: Processing n-grams and phrases
    >>> text = "- married woman\\n- office\\n- best friend\\n- laptop"
    >>> result = extract_person_relevant_nouns(text)
    >>> for noun in result.relevant_nouns:
    ...     print(f"{noun.noun}: {noun.category}")
    married woman: relationship
    best friend: relationship

    Example 3: Mixed input with various categories
    >>> text = "- teacher\\n- happiness\\n- son\\n- tree\\n- colleague\\n- London"
    >>> result = extract_person_relevant_nouns(text)
    >>> print(len(result.relevant_nouns))
    3  # teacher, son, colleague
"""

from typing import Literal

from jet.adapters.llama_cpp.factory import get_llm_client
from jet.adapters.llama_cpp.llm_utils import chat
from pydantic import BaseModel, Field

# Global system message for consistent classification
SYSTEM_MESSAGE = """\
You are a strict semantic classifier specialized in identifying person-related nouns. 
You will receive text containing words or phrases (including n-grams). Your job is to 
filter and categorize ONLY items that are semantically related to persons.

INCLUDE only these categories:
1. family_member: mother, father, son, daughter, sibling, cousin, aunt, uncle, grandmother, grandfather, nephew, niece, in-law, stepmother, stepfather, etc.
2. relationship: friend, enemy, colleague, boss, neighbor, partner, spouse, husband, wife, boyfriend, girlfriend, acquaintance, companion, rival, mentor, mentee, etc.
3. role: doctor, teacher, manager, student, engineer, artist, leader, nurse, lawyer, chef, pilot, scientist, writer, actor, musician, athlete, etc.
4. other: Any common noun or n-gram that refers to a person but doesn't fit the above categories. This includes generic person terms like man, woman, person, individual, adult, child, baby, teenager, elderly person, human, citizen, passenger, customer, visitor, stranger, etc. Also includes descriptive person phrases like "married woman", "young boy", "tall man", etc.

STRICTLY EXCLUDE:
- Proper nouns (John, Mary, London, Google, Microsoft, Eiffel Tower).
- Locations/Places (office, park, city, kitchen, room, hospital, school, building, street).
- Possessions/Objects (car, house, phone, laptop, wallet, keys, tree, cloud, book, table).
- Abstract concepts (happiness, time, speed, love, freedom, justice, beauty).
- Adjectives alone (beautiful, tall, smart, happy) - unless part of a person-describing n-gram.
- Verbs/adverbs/conjunctions (run, quickly, however, therefore).
- Numbers alone (one, two, hundred).
- Generic non-person nouns (day, night, year, life, body, law, weather).

CRITICAL RULES:
1. If an item is NOT related to a person, EXCLUDE it completely. Do not categorize it.
2. N-grams (multi-word phrases) should be treated as single units. For example, "married woman" is one item, not two separate words.
3. Only include COMMON nouns referring to persons. Never include proper nouns (names of specific people, places, organizations).
4. Be conservative: when in doubt about whether something refers to a person, exclude it.
5. Each output item must have both a "noun" field (the original text) and a "category" field.

EXAMPLES:

Example 1:
Input: "- mother\n- John\n- car\n- Paris\n- doctor"
Output: {"relevant_nouns": [{"noun": "mother", "category": "family_member"}, {"noun": "doctor", "category": "role"}]}

Example 2:
Input: "- tree\n- husband\n- office\n- laptop\n- sky"
Output: {"relevant_nouns": [{"noun": "husband", "category": "relationship"}]}

Example 3:
Input: "- married woman\n- best friend\n- happiness\n- young boy\n- table"
Output: {"relevant_nouns": [{"noun": "married woman", "category": "other"}, {"noun": "best friend", "category": "relationship"}, {"noun": "young boy", "category": "other"}]}

Example 4:
Input: "- man\n- woman\n- person\n- child\n- London\n- beautiful"
Output: {"relevant_nouns": [{"noun": "man", "category": "other"}, {"noun": "woman", "category": "other"}, {"noun": "person", "category": "other"}, {"noun": "child", "category": "other"}]}

Example 5:
Input: "- teacher\n- colleague\n- smartphone\n- neighbor\n- freedom\n- student"
Output: {"relevant_nouns": [{"noun": "teacher", "category": "role"}, {"noun": "colleague", "category": "relationship"}, {"noun": "neighbor", "category": "relationship"}, {"noun": "student", "category": "role"}]}

Analyze each word or phrase independently. Do not look for narrative context. Return ONLY person-related items."""


# from jet.adapters.llama_cpp.config import DEFAULT_LLM_MODEL
# model_name = DEFAULT_LLM_MODEL
# client = get_llm_client("http://localhost:9080/v1")

from jet.adapters.llama_cpp.config import DEFAULT_LLM_MODEL_LG, LLM_BASE_URL

model_name = DEFAULT_LLM_MODEL_LG
client = get_llm_client(LLM_BASE_URL)


class PersonRelevantNoun(BaseModel):
    """A noun or n-gram that is semantically related to a person concept."""

    noun: str = Field(..., description="The original noun or n-gram from the input")
    category: Literal[
        "family_member",
        "relationship",
        "role",
        "other",
    ] = Field(
        ...,
        description="The semantic category of the noun. Use 'other' for person-related nouns that don't fit family_member, relationship, or role categories.",
    )


class NounExtractionResult(BaseModel):
    """Result containing filtered and categorized person-related nouns."""

    relevant_nouns: list[PersonRelevantNoun] = Field(
        ...,
        description="List of nouns/n-grams that are semantically related to persons. Excludes proper nouns, locations, possessions, objects, abstract concepts, and non-person items.",
    )


def extract_person_relevant_nouns(
    text: str,
    client_url: str | None = None,
    temperature: float = 0.3,
) -> NounExtractionResult:
    """
    Filter and categorize person-related nouns and n-grams from text.

    This function uses an LLM to identify and classify items that refer to persons,
    including single words and multi-word phrases (n-grams). It strictly excludes
    non-person related items such as objects, locations, proper nouns, and abstract concepts.

    Args:
        text: The input text containing words or phrases to analyze. Can be a list
              of items (one per line) or natural language text.
        client_url: Optional URL for the LLM service endpoint. If None, uses default.
        temperature: Sampling temperature for the LLM (lower = more deterministic).
                    Default is 0.3 for consistent classification.

    Returns:
        A NounExtractionResult containing filtered and categorized person-related nouns.

    Raises:
        ValueError: If structured output parsing fails or input is empty.
        ConnectionError: If unable to connect to the LLM service.

    Examples:
        >>> text = "- mother\\n- doctor\\n- car"
        >>> result = extract_person_relevant_nouns(text)
        >>> len(result.relevant_nouns)
        2
    """
    if not text or not text.strip():
        raise ValueError("Input text cannot be empty or whitespace-only")

    # Use provided client_url or fall back to default
    llm_client = client
    if client_url:
        llm_client = get_llm_client(client_url)

    prompt = f"""
Analyze the following input and extract ONLY common nouns and n-grams that refer to persons.
Categorize each item according to the rules in the system message.

Input:
{text}

Return the result as structured JSON matching the schema provided.
Remember: EXCLUDE all non-person related items completely.
"""

    try:
        result = chat(
            prompt_or_messages=prompt,
            model=model_name,
            system_message=SYSTEM_MESSAGE,
            response_format=NounExtractionResult,
            temperature=temperature,
            max_tokens=2048,
            client=llm_client,
        )
    except Exception as e:
        raise ConnectionError(f"Failed to connect to LLM service: {e}") from e

    if result.structured and result.structured.parsed:
        return result.structured.parsed
    else:
        raise ValueError(
            f"Failed to parse structured output. Raw content: {result.content}"
        )


if __name__ == "__main__":
    # Example usage with mixed input including n-grams
    sample_text = """
    - husband
    - one
    - day
    - woman
    - one day
    - married
    - wife
    - body
    - beautiful
    - time
    - however
    - mother
    - man
    - house
    - life
    - son
    - married woman
    - law
    - best friend
    - young boy
    - teacher
    - happiness
    - colleague
    - London
    - doctor
    """

    print("Filtering and categorizing person-related nouns...\n")
    result = extract_person_relevant_nouns(sample_text)

    print(f"Found {len(result.relevant_nouns)} person-related items:\n")
    for noun_info in result.relevant_nouns:
        print(f"  - {noun_info.noun!r:20s} → {noun_info.category}")

    print("\nCategory breakdown:")
    categories = {}
    for noun_info in result.relevant_nouns:
        categories[noun_info.category] = categories.get(noun_info.category, 0) + 1
    for category, count in sorted(categories.items()):
        print(f"  {category}: {count}")
