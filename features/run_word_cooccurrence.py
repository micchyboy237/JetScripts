import os
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    import hdbscan
except ImportError:
    print(
        "Warning: hdbscan not installed. Install via 'pip install hdbscan' for clustering."
    )
    hdbscan = None
import pandas as pd
from jet.adapters.llama_cpp.classifiers.person_noun_extractor import (
    extract_person_relevant_nouns,
)
from jet.adapters.llama_cpp.config import EMBED_MODEL_LG
from jet.adapters.llama_cpp.similarity_utils import find_similar_texts_accurate
from jet.adapters.turftopic.chat import LlamaCppAnalyzer
from jet.adapters.turftopic.embed import LlamaCppEncoder
from jet.adapters.turftopic.examples.advanced.dynamic_seed_llm_expansion import (
    generate_dynamic_seeds,
)
from jet.adapters.turftopic.missav import get_missav_video_records_by_code
from jet.file.utils import save_file
from jet.wordnet.keywords.helpers import preprocess_texts
from jet.wordnet.n_grams import count_ngrams_with_texts
from jet.wordnet.word_cooccurrence import find_cooccurring_words

OUTPUT_DIR = Path(__file__).parent / "generated" / Path(__file__).stem
TITLE_WEIGHT = 0.7
DETAILS_WEIGHT = 0.3


def log_step(step_name: str, start_time: float) -> float:
    now = time.perf_counter()
    print(f"[{step_name}] Done in {now - start_time:.2f}s")
    return now


def build_document_noun_matrix(
    preprocessed_texts: list[str], filtered_nouns: list[str]
) -> np.ndarray:
    """Build a binary matrix where rows are docs and columns are filtered nouns.
    Uses token-based matching on preprocessed texts to ensure consistency
    with how filtered_nouns were extracted.
    """
    n_docs = len(preprocessed_texts)
    n_nouns = len(filtered_nouns)
    matrix = np.zeros((n_docs, n_nouns), dtype=int)
    noun_set = set(n.lower() for n in filtered_nouns)
    for i, text in enumerate(preprocessed_texts):
        tokens = set(text.split())
        for j, noun in enumerate(filtered_nouns):
            if noun.lower() in tokens:
                matrix[i, j] = 1
    return matrix


def save_topic_seeds(model, records, output_dir):
    if model is None:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    vocab = model.get_vocab()
    topics_data = []
    for i, component in enumerate(model.components_):
        top_indices = component.argsort()[-10:][::-1]
        words = vocab[top_indices]
        scores = component[top_indices]
        for word, score in zip(words, scores):
            topics_data.append({"topic_id": i, "keyword": word, "score": float(score)})
    pd.DataFrame(topics_data).to_csv(
        output_dir / "topic_keywords_with_scores.csv", index=False
    )
    dtm = model.document_topic_matrix
    assigned_topics = dtm.argmax(axis=1)
    max_scores = dtm.max(axis=1)
    docs_data = []
    for i, record in enumerate(records):
        docs_data.append(
            {
                "video_code": getattr(record, "code", i),
                "title": record.title,
                "assigned_topic_id": int(assigned_topics[i]),
                "confidence_score": float(max_scores[i]),
            }
        )
    pd.DataFrame(docs_data).to_csv(output_dir / "video_assignments.csv", index=False)
    with open(output_dir / "summary.txt", "w") as f:
        f.write("Final Refined Topics:\n")
        try:
            md_table = model.export_topics(top_k=5, format="markdown")
            f.write(md_table)
        except Exception as e:
            f.write(f"Could not export table: {e}")


def parse_args():
    import argparse

    parser = argparse.ArgumentParser(
        description="Smart Hierarchical Topic Modeling Example"
    )
    parser.add_argument(
        "code",
        nargs="?",
        default="gigl",
        type=str,
        help="Code for fetching missav videos data",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    code = args.code
    output_dir = OUTPUT_DIR / code
    shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    script_start = time.perf_counter()
    step_start = script_start

    print(f"Fetching records for code '{code}'...")
    records = get_missav_video_records_by_code(code=[code])
    texts = [f"{v.title}\n{v.details}" for v in records]
    save_file(texts, f"{output_dir}/texts.json")
    print(f"Fetched {len(texts)} documents.")
    step_start = log_step("Fetch records", step_start)

    print("Preprocessing texts...")
    preprocessed_texts = preprocess_texts(texts, ["NOUN"])
    save_file(preprocessed_texts, f"{output_dir}/preprocessed_texts.json")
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

    print("Extracting person relevant nouns...")
    limit = 50
    high_occurring_words = [o["ngram"] for o in ngrams_count[:limit]]
    person_relevant_nouns_result = extract_person_relevant_nouns(high_occurring_words)
    save_file(person_relevant_nouns_result, f"{output_dir}/person_relevant_nouns.json")
    step_start = log_step("Person relevant nouns extraction", step_start)

    print("Filtering person relevant nouns (excluding 'other' category)...")
    filtered_nouns = [
        noun.noun
        for noun in person_relevant_nouns_result.relevant_nouns
        if noun.category != "other"
    ]
    other_nouns = [
        noun.noun
        for noun in person_relevant_nouns_result.relevant_nouns
        if noun.category == "other"
    ]
    print(
        f"Filtered {len(person_relevant_nouns_result.relevant_nouns)} nouns down to {len(filtered_nouns)} non-'other' nouns."
    )
    print(f"Identified {len(other_nouns)} 'other' category nouns for isolation.")

    print("Computing filtered word co-occurrences...")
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
            "total_original": len(word_cooccurrences),
            "total_filtered": len(filtered_cooccurrences),
        },
    }
    save_file(
        filtered_cooccurrence_data, f"{output_dir}/filtered_word_cooccurrence.json"
    )
    step_start = log_step("Save filtered word co-occurrence", step_start)

    print("Finding similar words for filtered nouns...")
    filtered_nouns_similarity = find_similar_texts_accurate(
        input_texts=filtered_nouns,
        base_texts=[o["ngram"] for o in ngrams_count],
        top_n=None,
        threshold=0.65,
        model_name=EMBED_MODEL_LG,
    )
    save_file(filtered_nouns_similarity, f"{output_dir}/filtered_nouns_similarity.json")
    step_start = log_step("Filtered nouns similarity", step_start)

    print("Expanding filtered_nouns with similar texts...")
    similar_texts_set = set()
    for result_item in filtered_nouns_similarity:
        for similar_text_obj in result_item.get("similar_texts", []):
            similar_texts_set.add(similar_text_obj["text"])

    all_expanded_nouns_list = list(set(filtered_nouns) | similar_texts_set)

    print("Calculating document frequency for expanded nouns...")
    total_docs = len(preprocessed_texts)
    expanded_nouns_dict = {}
    expanded_nouns_set = set(n.lower() for n in all_expanded_nouns_list)
    noun_counts = {noun: 0 for noun in all_expanded_nouns_list}

    for p_text in preprocessed_texts:
        tokens = set(p_text.split())
        for noun in all_expanded_nouns_list:
            if noun.lower() in tokens:
                noun_counts[noun] += 1

    expanded_nouns_dict = {}
    for noun in all_expanded_nouns_list:
        count = noun_counts[noun]
        percentage = round((count / total_docs) * 100, 2) if total_docs > 0 else 0.0
        expanded_nouns_dict[noun] = {"count": count, "percentage": percentage}

    sorted_nouns = sorted(
        expanded_nouns_dict.items(), key=lambda item: (-item[1]["count"], item[0])
    )
    sorted_expanded_nouns_dict = dict(sorted_nouns)
    save_file(sorted_expanded_nouns_dict, f"{output_dir}/expanded_filtered_nouns.json")
    print(
        f"Expanded filtered_nouns from {len(filtered_nouns)} to {len(all_expanded_nouns_list)} words."
    )

    # Update filtered_nouns to be the sorted keys for consistency in later steps if needed
    filtered_nouns = list(sorted_expanded_nouns_dict.keys())

    print("Preprocessing titles and details separately for similarity analysis...")
    titles = [v.title if v.title else "" for v in records]
    details = [v.details if v.details else "" for v in records]
    preprocessed_titles = preprocess_texts(titles, ["NOUN"])
    preprocessed_details = preprocess_texts(details, ["NOUN"])
    save_file(preprocessed_titles, f"{output_dir}/preprocessed_titles.json")
    save_file(preprocessed_details, f"{output_dir}/preprocessed_details.json")

    print("Finding similar titles for filtered nouns...")
    filtered_nouns_vs_titles_similarity = find_similar_texts_accurate(
        input_texts=filtered_nouns,
        base_texts=preprocessed_titles,
        top_n=None,
        threshold=0.65,
        model_name=EMBED_MODEL_LG,
    )
    save_file(
        filtered_nouns_vs_titles_similarity,
        f"{output_dir}/filtered_nouns_vs_titles_similarity.json",
    )

    print("Finding similar details for filtered nouns...")
    filtered_nouns_vs_details_similarity = find_similar_texts_accurate(
        input_texts=filtered_nouns,
        base_texts=preprocessed_details,
        top_n=None,
        threshold=0.65,
        model_name=EMBED_MODEL_LG,
    )
    save_file(
        filtered_nouns_vs_details_similarity,
        f"{output_dir}/filtered_nouns_vs_details_similarity.json",
    )
    step_start = log_step("Preprocess titles/details & Similarity Analysis", step_start)

    print("Building document-noun score mappings from similarity results...")
    doc_noun_scores = defaultdict(dict)
    TITLE_WEIGHT = 0.7
    DETAILS_WEIGHT = 0.3

    doc_title_scores = defaultdict(dict)
    doc_detail_scores = defaultdict(dict)

    for item in filtered_nouns_vs_titles_similarity:
        noun = item["input_text"]
        for sim in item["similar_texts"]:
            doc_idx = sim["index"]
            score = sim["score"]
            if (
                noun not in doc_title_scores[doc_idx]
                or score > doc_title_scores[doc_idx][noun]
            ):
                doc_title_scores[doc_idx][noun] = score

    for item in filtered_nouns_vs_details_similarity:
        noun = item["input_text"]
        for sim in item["similar_texts"]:
            doc_idx = sim["index"]
            score = sim["score"]
            if (
                noun not in doc_detail_scores[doc_idx]
                or score > doc_detail_scores[doc_idx][noun]
            ):
                doc_detail_scores[doc_idx][noun] = score

    all_doc_indices = set(
        list(doc_title_scores.keys()) + list(doc_detail_scores.keys())
    )
    for doc_idx in all_doc_indices:
        title_nouns = doc_title_scores.get(doc_idx, {})
        detail_nouns = doc_detail_scores.get(doc_idx, {})
        all_nouns = set(list(title_nouns.keys()) + list(detail_nouns.keys()))
        for noun in all_nouns:
            t_score = title_nouns.get(noun, 0.0)
            d_score = detail_nouns.get(noun, 0.0)
            weighted_score = (t_score * TITLE_WEIGHT) + (d_score * DETAILS_WEIGHT)
            doc_noun_scores[doc_idx][noun] = weighted_score

    print("Consolidating filtered documents by top-scoring noun...")
    consolidated_documents = {}
    all_filtered_docs_list = []
    seen_indices = set()
    for doc_idx, noun_scores in doc_noun_scores.items():
        if not noun_scores:
            continue
        sorted_matched_nouns = dict(
            sorted(noun_scores.items(), key=lambda item: item[1], reverse=True)
        )
        top_noun = next(iter(sorted_matched_nouns))
        doc_info = {
            "index": doc_idx,
            "video_id": records[doc_idx].video_id,
            "genres": records[doc_idx].genres,
            "title": records[doc_idx].title
            if hasattr(records[doc_idx], "title")
            else f"Doc {doc_idx}",
            "details": records[doc_idx].details
            if hasattr(records[doc_idx], "details")
            else "",
            "preprocessed_text": preprocessed_texts[doc_idx],
            "matched_nouns": sorted_matched_nouns,
        }
        if top_noun not in consolidated_documents:
            consolidated_documents[top_noun] = []
        consolidated_documents[top_noun].append(doc_info)
        if doc_idx not in seen_indices:
            all_filtered_docs_list.append(doc_info)
            seen_indices.add(doc_idx)

    sorted_consolidated = dict(
        sorted(
            consolidated_documents.items(), key=lambda item: len(item[1]), reverse=True
        )
    )
    save_file(sorted_consolidated, f"{output_dir}/filtered_noun_documents_map.json")
    save_file(all_filtered_docs_list, f"{output_dir}/filtered_documents.json")
    step_start = log_step(
        "Save consolidated filtered documents with scores", step_start
    )

    print("Isolating documents with 'other' category nouns...")
    other_noun_docs = []
    for i, p_text in enumerate(preprocessed_texts):
        p_tokens = set(p_text.split())
        found_other = [n for n in other_nouns if n.lower() in p_tokens]
        if found_other:
            other_noun_docs.append(
                {
                    "index": i,
                    "title": records[i].title
                    if hasattr(records[i], "title")
                    else f"Doc {i}",
                    "full_text": texts[i],
                    "preprocessed_text": preprocessed_texts[i],
                    "other_nouns_found": found_other,
                }
            )
    save_file(other_noun_docs, f"{output_dir}/other_nouns_documents.json")
    print(f"Saved {len(other_noun_docs)} documents containing 'other' nouns.")
    step_start = log_step("Isolate other nouns", step_start)

    if hdbscan and filtered_nouns:
        print("Clustering documents based on shared filtered nouns using HDBSCAN...")
        doc_noun_matrix = build_document_noun_matrix(preprocessed_texts, filtered_nouns)
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=3, metric="jaccard", cluster_selection_epsilon=0.1
        )
        cluster_labels = clusterer.fit_predict(doc_noun_matrix)
        label_to_indices = defaultdict(list)
        noise_indices = []
        for i, label in enumerate(cluster_labels):
            if label == -1:
                noise_indices.append(i)
            else:
                label_to_indices[label].append(i)

        noise_docs_data = []
        for i in noise_indices:
            doc_nouns = [
                n
                for n in filtered_nouns
                if doc_noun_matrix[i, filtered_nouns.index(n)] > 0
            ]
            noise_docs_data.append(
                {
                    "index": i,
                    "filtered_nouns_found": doc_nouns,
                    "full_text": texts[i],
                    "preprocessed_text": preprocessed_texts[i],
                }
            )
        save_file(noise_docs_data, f"{output_dir}/noise_documents.json")
        print(f"Saved {len(noise_indices)} noise documents to noise_documents.json")

        cluster_details = {}
        summary_insights = []
        for label, indices in label_to_indices.items():
            cluster_docs = []
            cluster_noun_counts = defaultdict(int)
            for i in indices:
                doc_nouns = [
                    n
                    for n in filtered_nouns
                    if doc_noun_matrix[i, filtered_nouns.index(n)] > 0
                ]
                cluster_docs.append(
                    {
                        "index": i,
                        "doc_nouns": doc_nouns,
                        "full_text": texts[i],
                        "preprocessed_text": preprocessed_texts[i],
                    }
                )
                for noun in doc_nouns:
                    cluster_noun_counts[noun] += 1

            shared_nouns = []
            dominant_nouns = []
            if cluster_docs:
                shared = set(cluster_docs[0]["doc_nouns"])
                for doc in cluster_docs[1:]:
                    shared.intersection_update(doc["doc_nouns"])
                if not shared and cluster_noun_counts:
                    sorted_nouns = sorted(
                        cluster_noun_counts.items(), key=lambda x: x[1], reverse=True
                    )
                    shared = {n for n, _ in sorted_nouns[:3]}
                shared_nouns = list(shared)
                dominant_nouns = list(
                    dict(
                        sorted(
                            cluster_noun_counts.items(),
                            key=lambda x: x[1],
                            reverse=True,
                        )[:3]
                    ).keys()
                )
                if not dominant_nouns and cluster_docs[0]["doc_nouns"]:
                    dominant_nouns = [cluster_docs[0]["doc_nouns"][0]]

            cluster_id = str(label)
            cluster_details[cluster_id] = {
                "size": len(indices),
                "shared_nouns": shared_nouns,
                "dominant_nouns": dominant_nouns,
                "top_nouns_by_frequency": dict(
                    sorted(
                        cluster_noun_counts.items(), key=lambda x: x[1], reverse=True
                    )[:5]
                ),
                "documents": cluster_docs,
            }
            summary_insights.append(
                {
                    "cluster_id": cluster_id,
                    "size": len(indices),
                    "shared_nouns": shared_nouns,
                    "dominant_nouns": dominant_nouns,
                }
            )

        cluster_info = {
            "algorithm": "HDBSCAN",
            "parameters": {"min_cluster_size": 3, "metric": "jaccard"},
        }
        save_file(cluster_info, f"{output_dir}/cluster_info.json")

        clusters_dir = os.path.join(output_dir, "document_clusters")
        os.makedirs(clusters_dir, exist_ok=True)
        sorted_clusters = sorted(
            cluster_details.items(), key=lambda x: x[1]["size"], reverse=True
        )
        for rank, (cluster_id, data) in enumerate(sorted_clusters, start=1):
            cluster_size = data["size"]
            filename = f"{rank:02d}_cluster{cluster_id}_size_{cluster_size}.json"
            filepath = os.path.join(clusters_dir, filename)
            save_file(data, filepath)

        clustering_summary = {
            "total_documents": len(texts),
            "clustered_documents": sum(len(v) for v in label_to_indices.values()),
            "noise_documents": len(noise_indices),
            "num_clusters": len(cluster_details),
            "cluster_overview": sorted(
                summary_insights, key=lambda x: x["size"], reverse=True
            ),
        }
        save_file(clustering_summary, f"{output_dir}/clustering_summary.json")
        print(
            f"Found {len(cluster_details)} clusters and {len(noise_indices)} noise documents."
        )
        print(f"Individual cluster files saved to: {clusters_dir}")
        step_start = log_step("Document Clustering & Summary", step_start)
    else:
        print("Skipping clustering: hdbscan not installed or no filtered nouns found.")

    print("Generating topic seeds...")
    topic_seeds_output_dir = output_dir / "topic_seeds"
    encoder = LlamaCppEncoder()
    analyzer = LlamaCppAnalyzer(use_summaries=False)

    # Reconstruct filtered_records from all_filtered_docs_list using original indices
    filtered_records = [
        records[doc_info["index"]] for doc_info in all_filtered_docs_list
    ]
    filtered_corpus = [
        f"{r['title']}\n{r['details'] or ''}".strip() for r in all_filtered_docs_list
    ]

    print("Evaluating best initial seed from expanded nouns...")
    dynamic_seed = "person"  # Default fallback

    if sorted_expanded_nouns_dict:
        # Take the top 1 most frequent nouns as the seed phrase
        top_nouns = list(sorted_expanded_nouns_dict.keys())[:1]
        if top_nouns:
            dynamic_seed = " ".join(top_nouns)
            print(f"Dynamic seed selected: '{dynamic_seed}'")
        else:
            print("No nouns found in sorted_expanded_nouns_dict, using default.")
    else:
        print("sorted_expanded_nouns_dict is empty, using default seed.")

    # Optional: If clustering was successful, we could use the dominant nouns of the largest cluster
    # if hdbscan and cluster_details:
    #     largest_cluster_id = max(cluster_details, key=lambda k: cluster_details[k]['size'])
    #     cluster_dominant_nouns = cluster_details[largest_cluster_id]['dominant_nouns']
    #     if cluster_dominant_nouns:
    #         dynamic_seed = " ".join(cluster_dominant_nouns[:3])
    #         print(f"Using largest cluster dominant nouns as seed: '{dynamic_seed}'")

    final_model = generate_dynamic_seeds(
        corpus=filtered_corpus,
        initial_seed=dynamic_seed,
        encoder=encoder,
        analyzer=analyzer,
        n_iterations=2,
    )

    print("\n--- Final Refined Topics ---")
    final_model.print_topics()
    save_topic_seeds(final_model, filtered_records, topic_seeds_output_dir)
    step_start = log_step("Topic Seeds Generated", step_start)

    print(f"All steps complete in {time.perf_counter() - script_start:.2f}s.")
