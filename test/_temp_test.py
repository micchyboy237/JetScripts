from typing import Literal

from jet.adapters.llama_cpp.factory import get_llm_client
from jet.adapters.llama_cpp.llm_utils import chat
from pydantic import BaseModel, Field

client = get_llm_client("http://localhost:9080/v1")


class PersonRelevantNoun(BaseModel):
    """A noun that is semantically related to a person concept."""

    noun: str = Field(..., description="The original noun from the input")
    category: Literal[
        "family_member",
        "relationship",
        "role",
    ] = Field(
        ...,
        description="The semantic category of the noun",
    )


class NounExtractionResult(BaseModel):
    """Result containing filtered and categorized nouns."""

    relevant_nouns: list[PersonRelevantNoun] = Field(
        ...,
        description="List of nouns that are semantically related to persons (family, roles, relationships). Excludes proper nouns, locations, possessions, and generic objects.",
    )


def extract_person_relevant_nouns(text: str) -> NounExtractionResult:
    """
    Filter and categorize nouns from a list or text based on their semantic relationship to persons.

    This function is designed for inputs without contextual relationships (e.g., raw word lists).
    It evaluates each word individually to determine if it belongs to a person-related category.

    Args:
        text: The input text or list of words.

    Returns:
        A NounExtractionResult containing filtered and categorized nouns.
    """
    system_message = (
        "You are a strict semantic classifier. You will receive a list of words or text. "
        "Your job is to filter and categorize ONLY common nouns that define or describe a person. "
        "\n\n"
        "INCLUDE only these categories:\n"
        "1. family_member: mother, father, son, daughter, sibling, cousin, aunt, uncle.\n"
        "2. relationship: friend, enemy, colleague, boss, neighbor, partner, spouse.\n"
        "3. role: doctor, teacher, manager, student, engineer, artist, leader.\n"
        "\n\n"
        "STRICTLY EXCLUDE:\n"
        "- Proper nouns (John, Mary, London, Google).\n"
        "- Locations (office, park, city, kitchen, room).\n"
        "- Possessions/Objects (car, house, phone, laptop, wallet, keys, tree, cloud).\n"
        "- Abstract concepts (happiness, time, speed).\n"
        "\n\n"
        "EXAMPLES:\n"
        "Input: '- mother\\n- John\\n- car\\n- Paris\\n- doctor'\n"
        'Output: {"relevant_nouns": [{"noun": "mother", "category": "family_member"}, {"noun": "doctor", "category": "role"}]}\n'
        "\n"
        "Input: '- tree\\n- husband\\n- office\\n- laptop\\n- sky'\n"
        'Output: {"relevant_nouns": [{"noun": "husband", "category": "family_member"}]}\n'
        "\n"
        "Analyze each word independently. Do not look for narrative context."
    )

    prompt = f"""
    Analyze the following input and extract ONLY common nouns that fit the person-related categories defined in the system message.

    Input:
    {text}

    Return the result as structured JSON matching the schema provided.
    """

    result = chat(
        prompt_or_messages=prompt,
        system_message=system_message,
        response_format=NounExtractionResult,
        temperature=0.1,  # Low temperature for consistent classification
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
    # Example usage with a list of isolated words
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
    """

    print("Filtering and categorizing nouns...\n")
    result = extract_person_relevant_nouns(sample_text)

    print("Relevant nouns:")
    for noun_info in result.relevant_nouns:
        print(f"  - {noun_info.noun} ({noun_info.category})")
