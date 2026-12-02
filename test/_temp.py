import logging

from jet.adapters.llama_cpp.config import EMBED_MODEL

# Import local adapters and config
from jet.adapters.turftopic.embed import LlamaCppEncoder
from sklearn.feature_extraction.text import CountVectorizer
from turftopic import ClusteringTopicModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RobustTopicModeler:
    def __init__(
        self,
        n_topics: int = 50,
        encoder_model: str = EMBED_MODEL,
        reduction_method: str = "average",
        min_topic_size: int = 10,
        feature_importance: str = "soft-c-tf-idf",
    ):
        """
        Initializes the Robust Topic Modeler using Llama.cpp embeddings.
        """
        self.n_topics = n_topics
        self.reduction_method = reduction_method
        self.min_topic_size = min_topic_size
        self.feature_importance = feature_importance

        logger.info(f"Initializing LlamaCppEncoder with model: {encoder_model}")
        self.encoder = LlamaCppEncoder(model=encoder_model)

        self.model = None
        self.embeddings = None

    def fit(self, corpus):
        """
        Fits the model with robust reclustering.
        """
        logger.info(f"Encoding {len(corpus)} documents using Llama.cpp...")
        self.embeddings = self.encoder.encode(corpus)

        logger.info(
            f"Initializing ClusteringTopicModel with target reduction to {self.n_topics} topics..."
        )

        # Define a vectorizer that keeps all terms (min_df=1) to prevent pruning errors
        vectorizer = CountVectorizer(min_df=1, max_df=1.0, stop_words="english")

        # Use UMAP for better global structure preservation (requires pip install umap-learn)
        try:
            from umap import UMAP

            dim_red = UMAP(n_components=5, metric="cosine", random_state=42)
            logger.info("Using UMAP for dimensionality reduction.")
        except ImportError:
            from sklearn.manifold import TSNE

            dim_red = TSNE(n_components=2, metric="cosine", random_state=42)
            logger.info("UMAP not found, falling back to TSNE.")

        from sklearn.cluster import HDBSCAN

        self.model = ClusteringTopicModel(
            encoder=self.encoder,
            vectorizer=vectorizer,
            dimensionality_reduction=dim_red,
            n_reduce_to=self.n_topics,
            reduction_method=self.reduction_method,
            reduction_distance_metric="cosine",
            feature_importance=self.feature_importance,
            clustering=HDBSCAN(
                min_cluster_size=self.min_topic_size, metric="euclidean"
            ),
        )

        logger.info("Fitting model and performing hierarchical reduction...")
        self.model.fit(corpus, embeddings=self.embeddings)

        logger.info("Reclustering complete.")
        return self

    def get_topics(self):
        if not self.model:
            raise Exception("Model not fitted yet.")
        return self.model.hierarchy

    def print_summary(self):
        if not self.model:
            raise Exception("Model not fitted yet.")

        top_level = self.model.hierarchy.cut(1)
        print("\n--- Top-Level Topics Summary ---")
        top_level.print_tree(top_k=5)


if __name__ == "__main__":
    # Expanded Demo Data
    demo_corpus = [
        # --- Tech & AI ---
        "Large language models are transforming software interaction.",
        "Transformer architecture achieves state-of-the-art NLP results.",
        "Generative AI can write code and create images.",
        "Prompt engineering is a critical skill for data scientists.",
        "Nvidia GPUs offer unprecedented deep learning performance.",
        "Quantum computing solves complex optimization problems.",
        "Serverless architecture simplifies infrastructure management.",
        "AI-powered cybersecurity threats are evolving rapidly.",
        "Zero-trust security protects modern cloud environments.",
        "Deepfake technology makes phishing scams more sophisticated.",
        # --- Environment & Energy ---
        "Global temperatures rise due to greenhouse gas emissions.",
        "Extreme weather events are becoming more frequent worldwide.",
        "Carbon capture technology mitigates industrial emissions.",
        "Solar panel efficiency has improved while costs dropped.",
        "Wind farms provide growing electricity in coastal regions.",
        "Electric vehicles reduce reliance on fossil fuels.",
        "Deforestation in the Amazon threatens global biodiversity.",
        "Ocean acidification harms coral reefs and marine ecosystems.",
        "Sustainable agriculture reduces soil erosion and water usage.",
        "Plastic pollution affects marine life and human health.",
        # --- Finance & Markets ---
        "Stock market rallied following positive tech earnings reports.",
        "Investors watch inflation rates and central bank decisions.",
        "Cryptocurrency prices remain volatile amid regulatory uncertainty.",
        "Bitcoin is viewed as a digital store of value by investors.",
        "DeFi platforms offer new ways to lend and borrow assets.",
        "Housing market cools as mortgage rates reach historic highs.",
        "Recession fears cause consumers to cut discretionary spending.",
        "Supply chain disruptions impact global trade and manufacturing.",
        "Gold prices surged as investors sought safe-haven assets.",
        "Venture capital funding for startups has slowed down.",
        # --- Health & Wellness ---
        "New mRNA vaccines are developed for infectious diseases.",
        "Telemedicine is standard in healthcare delivery post-pandemic.",
        "Regular exercise and balanced diet maintain long-term health.",
        "Mental health awareness leads to accessible therapy options.",
        "Mindfulness practices reduce stress and anxiety levels.",
        "Sleep hygiene is essential for cognitive function.",
        "Personalized medicine uses genetic information for treatments.",
        "Antibiotic resistance is a growing public health concern.",
        "Wearable fitness trackers monitor heart rate and activity.",
        "Plant-based diets gain popularity for health and environment.",
        # --- Outliers / Noise ---
        "The quick brown fox jumps over the lazy dog.",
        "Lorem ipsum dolor sit amet, consectetur adipiscing elit.",
        "I think the movie was okay but the ending was predictable.",
        "Can someone recommend a good pizza place in downtown?",
        "My cat keeps knocking things off the shelf.",
        "The weather today is quite unusual for this time of year.",
        "I need to buy some groceries later.",
    ] * 10  # Multiply by 10 to create a denser semantic space (470 docs)

    # Initialize and Fit
    # Increased n_reduce_to to 8 to allow more distinct themes
    modeler = RobustTopicModeler(n_topics=8, min_topic_size=5)
    modeler.fit(demo_corpus)

    # Output Results
    modeler.print_summary()

    # Accessing specific topic words
    hierarchy = modeler.get_topics()
    print("\nDetailed Hierarchy Structure:")
    print(hierarchy)
