from typing import Literal

from jet.adapters.llama_cpp.factory import get_llm_client
from jet.adapters.llama_cpp.llm_utils import chat
from pydantic import BaseModel, Field

client = get_llm_client("http://localhost:9080/v1")

SYSTEM_MESSAGE = """
You are a flexible semantic classifier for nouns related to people. 
Your goal is to identify common nouns that have a strong semantic connection to humans, their lives, identities, or interactions.

CATEGORIES (Use these as guidelines, not strict limits):
1. family_member: Any relative or kin (e.g., mother, cousin, ancestor, in-law).
2. possession: Items owned, used, or carried by people (e.g., car, phone, wallet, clothes, tools).
3. relationship: Social or professional connections (e.g., friend, boss, rival, teammate).
4. role: Jobs, titles, or functions people perform (e.g., doctor, student, leader, artist).

GUIDELINES:
- Be inclusive. If a noun is commonly associated with people, include it.
- Exclude Proper Nouns (names of specific people, places, brands).
- Exclude Pure Locations (cities, countries, rooms) unless they describe a person's status (e.g., 'resident').
- Exclude Abstract Concepts (love, time) and Nature (trees, sky) unless they are metaphors for human traits.
- If a word is ambiguous but has a common human-related meaning, include it with lower confidence.

Assign a confidence score (0.0 - 1.0) based on how strongly the word relates to a person.
"""


class PersonRelevantNoun(BaseModel):
    """A noun that is semantically related to a person concept."""

    noun: str = Field(..., description="The original noun from the input")
    category: Literal[
        "family_member",
        "possession",
        "relationship",
        "role",
    ] = Field(
        ...,
        description="The semantic category of the noun",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score (0-1) that this noun fits the category.",
    )


class NounExtractionResult(BaseModel):
    """Result containing filtered and categorized nouns."""

    relevant_nouns: list[PersonRelevantNoun] = Field(
        ...,
        description="List of nouns that are semantically related to persons.",
    )


def extract_person_relevant_nouns(text: str) -> NounExtractionResult:
    """
    Filter and categorize nouns from a list or text based on their semantic relationship to persons.

    Designed for inputs without contextual relationships (e.g., raw word lists).
    Evaluates each word individually based on its primary definition.

    Args:
        text: The input text or list of words.

    Returns:
        A NounExtractionResult containing filtered and categorized nouns.
    """
    prompt = f"""
    Analyze the following input and extract common nouns that fit the person-related categories.

    Input:
    {text}

    Return the result as structured JSON matching the schema provided. Only include items with confidence > 0.5.
    """

    result = chat(
        prompt_or_messages=prompt,
        system_message=SYSTEM_MESSAGE,
        response_format=NounExtractionResult,
        temperature=0.1,
        max_tokens=2048,
        client=client,
    )

    if result.structured and result.structured.parsed:
        return result.structured.parsed
    else:
        raise ValueError(
            f"Failed to parse structured output. Raw content: {result.content}"
        )


if __name__ == "__main__":
    # Example usage with a mixed list of random words
    sample_text = """
    - mother
    - John
    - car
    - Paris
    - doctor
    - tree
    - husband
    - office
    - laptop
    - friend
    - sky
    - manager
    - cloud
    - wallet
    - happiness
    - dog
    """

    print("Filtering and categorizing nouns...\n")
    result = extract_person_relevant_nouns(sample_text)

    print("Relevant nouns:")
    for noun_info in result.relevant_nouns:
        print(
            f"  - {noun_info.noun} ({noun_info.category}) [Conf: {noun_info.confidence}]"
        )
