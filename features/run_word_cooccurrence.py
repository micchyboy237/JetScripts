import os
import shutil
import time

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
        max_words=3,
        include_percentage=True,
    )
    save_file(ngrams_count, f"{output_dir}/ngrams_count.json")
    step_start = log_step("Ngrams counting", step_start)

    print("Finding cooccurring ngrams on preprocessed texts...")
    preprocessed_results = find_cooccurring_words(
        preprocessed_texts,
        min_docs=8,
        ngram_range=(1, 1),
        track_document_ids=True,
    )
    save_file(preprocessed_results, f"{output_dir}/preprocessed_results.json")
    step_start = log_step("Co-occurrence", step_start)

    print(
        "Finding cooccurring ngrams on preprocessed texts (max_cooccurrence_size=3)..."
    )
    preprocessed_results = find_cooccurring_words(
        preprocessed_texts,
        min_docs=8,
        ngram_range=(1, 1),
        max_cooccurrence_size=3,
        track_document_ids=True,
    )
    save_file(preprocessed_results, f"{output_dir}/preprocessed_results_size_3.json")
    step_start = log_step("Co-occurrence (max_cooccurrence_size=3)", step_start)

    # Using vectorizer
    # vectorizer = EntityFreeVectorizer(
    # nlp="en_core_web_sm", min_df=5, include_pos={"NOUN"}
    # )

    # Fit vocabulary and transform documents into a sparse document-term matrix
    # print(f"Fitting {len(texts)} docs...")
    # X = vectorizer.fit_transform(texts)
    # step_start = log_step("Fit & transform matrix", step_start)

    # print("Extracting vocabulary, dense counts, and saving...")
    # vectorized_vocab = vectorizer.get_feature_names_out()
    # vectorized_dense_counts = X.toarray()

    # print("Matrix shape:", X.shape)  # (n_docs, n_features)
    # print(f"Vocabulary: {len(vectorized_vocab)}")
    # print(f"Dense counts: {len(vectorized_dense_counts)}")

    # save_file(vectorized_vocab, f"{output_dir}/vectorized_vocab.json")
    # save_file(vectorized_dense_counts, f"{output_dir}/vectorized_dense_counts.json")
    # step_start = log_step("Vocabulary & dense counts export", step_start)

    # Generate joined tokens per doc
    # print("Tokenizing & computing co-occurring words...")
    # vectorized_texts = [
    #     " ".join(vectorizer.flexible_tokenize(doc))
    #     for doc in tqdm(texts, desc="Vectorizing texts", unit="doc")
    # ]
    # print("Finding cooccurring ngrams on vectorized texts...")
    # vectorized_results = find_cooccurring_words(
    #     vectorized_texts,
    #     min_docs=8,
    #     ngram_range=(1, 1),
    #     max_cooccurrence_size=3,
    #     track_document_ids=True,
    # )
    # save_file(vectorized_results, f"{output_dir}/vectorized_results.json")
    # step_start = log_step("Tokenize & vectorized co-occurrence", step_start)

    print(f"All steps complete in {time.perf_counter() - script_start:.2f}s.")
