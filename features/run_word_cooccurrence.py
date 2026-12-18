import os
import shutil

from jet.adapters.turftopic.missav import get_missav_video_records_by_code
from jet.adapters.turftopic.vectorizers.entity_free import EntityFreeVectorizer
from jet.file.utils import save_file
from jet.wordnet.keywords.helpers import preprocess_texts
from jet.wordnet.word_cooccurrence import find_cooccurring_words

if __name__ == "__main__":
    output_dir = os.path.join(
        os.path.dirname(__file__),
        "generated",
        os.path.splitext(os.path.basename(__file__))[0],
    )
    shutil.rmtree(output_dir, ignore_errors=True)

    code = "juc"
    texts = [
        f"{v.title}\n{v.details}" for v in get_missav_video_records_by_code(code=[code])
    ]

    vectorizer = EntityFreeVectorizer(
        nlp="en_core_web_sm", min_df=2, include_pos={"NOUN"}
    )

    # results = find_cooccurring_words(texts, min_docs=5, ngram_range=(1, 1))
    # save_file(results, f"{output_dir}/results.json")

    vectorized_texts = [" ".join(vectorizer.flexible_tokenize(doc)) for doc in texts]
    vectorized_results = find_cooccurring_words(texts, min_docs=5, ngram_range=(1, 1))
    save_file(vectorized_results, f"{output_dir}/vectorized_results.json")

    preprocessed_texts = preprocess_texts(texts, ["NOUN"])
    preprocessed_results = find_cooccurring_words(
        preprocessed_texts, min_docs=5, ngram_range=(1, 1)
    )
    save_file(preprocessed_results, f"{output_dir}/preprocessed_results.json")
