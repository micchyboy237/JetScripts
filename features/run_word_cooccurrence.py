import os
import shutil
import time
from collections import defaultdict

from jet.adapters.llama_cpp.classifiers.person_noun_extractor import (
    extract_person_relevant_nouns,
)
from jet.adapters.turftopic.missav import get_missav_video_records_by_code
from jet.file.utils import save_file
from jet.wordnet.keywords.helpers import preprocess_texts
from jet.wordnet.n_grams import count_ngrams_with_texts
from jet.wordnet.word_cooccurrence import find_cooccurring_words


def log_step(step_name: str, start_time: float) -> float:
    now = time.perf_counter()
    print(f"[{step_name}] Done in {now - start_time:.2f}s")
    return now


if __name__ == "__main__":
    script_start = time.perf_counter()
    step_start = script_start

    output_dir = os.path.join(
        os.path.dirname(__file__),
        "generated",
        os.path.splitext(os.path.basename(__file__))[0],
    )
    shutil.rmtree(output_dir, ignore_errors=True)
    os.makedirs(output_dir, exist_ok=True)

    code = "juc"
    print(f"Fetching records for code '{code}'...")
    records = get_missav_video_records_by_code(code=[code])
    texts = [f"{v.title}\n{v.details}" for v in records]
    print(f"Fetched {len(texts)} documents.")
    step_start = log_step("Fetch records", step_start)

    print("Preprocessing texts...")
    # Preprocess specifically for NOUNs to help with extraction and co-occurrence
    preprocessed_texts = preprocess_texts(texts, ["NOUN"])
    step_start = log_step("Preprocess", step_start)

    print("Counting ngrams doc occurrences on preprocessed texts...")
    ngrams_count = count_ngrams_with_texts(
        texts=preprocessed_texts,
        min_words=1,
        min_count=10,
        include_percentage=True,
    )
    save_file(ngrams_count, f"{output_dir}/ngrams_count.json")
    step_start = log_step("Ngrams counting", step_start)

    print("Finding cooccurring ngrams on preprocessed texts...")
    word_cooccurrences = find_cooccurring_words(
        preprocessed_texts,
        min_docs=8,
        ngram_range=(1, 1),
        track_document_ids=True,
    )
    save_file(word_cooccurrences, f"{output_dir}/word_cooccurrences.json")
    step_start = log_step("Co-occurrence", step_start)

    print("Extracting up to 50 person relevant nouns...")
    limit = 50
    high_occurring_words = [o["ngram"] for o in ngrams_count[:limit]]
    person_relevant_nouns_result = extract_person_relevant_nouns(high_occurring_words)
    save_file(person_relevant_nouns_result, f"{output_dir}/person_relevant_nouns.json")
    step_start = log_step("Person relevant nouns extraction", step_start)

    # --- NEW STEPS START HERE ---

    print("Filtering person relevant nouns (excluding 'other' category)...")
    filtered_nouns = [
        noun.noun
        for noun in person_relevant_nouns_result.relevant_nouns
        if noun.category != "other"
    ]
    print(
        f"Filtered {len(person_relevant_nouns_result.relevant_nouns)} nouns down to {len(filtered_nouns)} non-'other' nouns."
    )

    # Save filtered n-grams
    filtered_n_grams_data = {
        "filtered_nouns": filtered_nouns,
        "original_count": len(person_relevant_nouns_result.relevant_nouns),
        "filtered_count": len(filtered_nouns),
        "excluded_categories": ["other"],
    }
    save_file(filtered_n_grams_data, f"{output_dir}/filtered_n_grams.json")
    step_start = log_step("Save filtered n-grams", step_start)

    print("Computing filtered word co-occurrences...")
    # Filter co-occurrences to only include those containing filtered nouns
    filtered_cooccurrences = []
    for item in word_cooccurrences:
        has_filtered_noun = any(
            any(noun in ngram for noun in filtered_nouns) for ngram in item["ngrams"]
        )
        if has_filtered_noun:
            filtered_cooccurrences.append(item)

    filtered_cooccurrence_data = {
        "filtered_cooccurrences": filtered_cooccurrences,
        "metadata": {
            "total_original_cooccurrences": len(word_cooccurrences),
            "total_filtered_cooccurrences": len(filtered_cooccurrences),
            "filtered_nouns_used": filtered_nouns,
            "filter_criteria": "category != 'other'",
        },
    }
    save_file(
        filtered_cooccurrence_data, f"{output_dir}/filtered_word_cooccurrence.json"
    )
    step_start = log_step("Save filtered word co-occurrence", step_start)

    print("Consolidating filtered documents by noun...")
    # Map each filtered noun to the documents it appears in
    noun_to_documents = defaultdict(list)

    for i, text in enumerate(texts):
        # Use lower case for case-insensitive matching
        text_lower = text.lower()
        found_nouns_in_doc = []

        for noun in filtered_nouns:
            if noun.lower() in text_lower:
                found_nouns_in_doc.append(noun)

        # If any filtered noun was found in this document, add the document to those nouns' lists
        if found_nouns_in_doc:
            doc_info = {
                "index": i,
                "title": records[i].title
                if hasattr(records[i], "title")
                else f"Doc {i}",
                "snippet": text[:200] + "..." if len(text) > 200 else text,
                "matched_nouns": found_nouns_in_doc,
            }
            for noun in found_nouns_in_doc:
                noun_to_documents[noun].append(doc_info)

    # Convert defaultdict to regular dict for JSON serialization
    consolidated_documents = {noun: docs for noun, docs in noun_to_documents.items()}

    consolidation_metadata = {
        "total_documents_scanned": len(texts),
        "documents_with_matches": sum(
            1 for docs in noun_to_documents.values() for _ in docs
        ),  # Note: this counts doc-noun pairs, not unique docs
        "unique_documents_with_matches": len(
            set(doc["index"] for docs in noun_to_documents.values() for doc in docs)
        ),
        "filtered_nouns_found_in_docs": list(consolidated_documents.keys()),
    }

    final_consolidated_data = {
        "metadata": consolidation_metadata,
        "noun_groups": consolidated_documents,
    }

    save_file(final_consolidated_data, f"{output_dir}/filtered_documents.json")
    step_start = log_step("Save consolidated filtered documents", step_start)

    print(f"All steps complete in {time.perf_counter() - script_start:.2f}s.")
