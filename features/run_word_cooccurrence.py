import os
import shutil
import time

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

    code = "juc"
    print(f"Fetching records for code '{code}'...")
    texts = [
        f"{v.title}\n{v.details}" for v in get_missav_video_records_by_code(code=[code])
    ]
    print(f"Fetched {len(texts)} documents.")
    step_start = log_step("Fetch records", step_start)

    # results = find_cooccurring_words(texts, min_docs=5, ngram_range=(1, 1))
    # save_file(results, f"{output_dir}/results.json")

    print("Preprocessing texts & finding co-occurring words...")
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

    # Add new steps here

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
        # Check if any ngram in the co-occurrence contains a filtered noun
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

    print(f"All steps complete in {time.perf_counter() - script_start:.2f}s.")
