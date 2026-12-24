import numpy as np
import umap  # Required for improved Strategy 1
from sentence_transformers import SentenceTransformer
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

# Sample input data
data = [
    {
        "title": "Machine Learning Basics",
        "details": "Introduction to supervised learning algorithms including regression and classification",
    },
    {
        "title": "Deep Learning Fundamentals",
        "details": "Neural networks, backpropagation, and deep architectures for complex pattern recognition",
    },
    {
        "title": "Natural Language Processing",
        "details": "Text analysis, tokenization, and language models for understanding human language",
    },
    {
        "title": "Computer Vision Applications",
        "details": "Image recognition, object detection, and convolutional neural networks",
    },
    {
        "title": "Data Preprocessing Techniques",
        "details": "Cleaning, normalization, and feature engineering for machine learning pipelines",
    },
    {
        "title": "Reinforcement Learning",
        "details": "Agent-based learning through rewards and penalties in dynamic environments",
    },
]

# Configuration
TITLE_WEIGHT = 0.7  # Title is more important
DETAILS_WEIGHT = 0.3

# Load embedding model once to save time
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate separate embeddings
titles = [item["title"] for item in data]
details = [item.get("details", "") for item in data]

title_embeddings = model.encode(titles)
details_embeddings = model.encode(details)

# Normalize embeddings to ensure equal scale before weighting
title_embeddings_norm = normalize(title_embeddings)
details_embeddings_norm = normalize(details_embeddings)

# Apply weights and concatenate
weighted_title = title_embeddings_norm * TITLE_WEIGHT
weighted_details = details_embeddings_norm * DETAILS_WEIGHT

# Combine into single feature matrix
combined_embeddings = np.hstack([weighted_title, weighted_details])

print("Strategy 1: Weighted Concatenation + UMAP + HDBSCAN (Improved)")
print("-" * 60)

# Option A: K-Means Clustering
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(combined_embeddings)

# Option B: UMAP + HDBSCAN (Fixes the 'noise' issue on small/high-dim data)
# Reduce dimensions to 2D or 5D to make density more meaningful
umap_model = umap.UMAP(n_components=2, random_state=42, metric="euclidean")
embeddings_2d = umap_model.fit_transform(combined_embeddings)

# Now use HDBSCAN on reduced dimensions
# min_samples=1 allows smaller clusters to form in small datasets
hdbscan = HDBSCAN(min_cluster_size=2, min_samples=1, metric="euclidean")
hdbscan_labels = hdbscan.fit_predict(embeddings_2d)

# Display results
for i, item in enumerate(data):
    print(
        f"{item['title']}: KMeans={kmeans_labels[i]}, HDBSCAN(UMAP)={hdbscan_labels[i]}"
    )


print("\nStrategy 2: Multi-View Clustering with View Weights")
print("-" * 60)


class WeightedMultiViewClustering:
    """
    Implements multi-view clustering where each view (title/details)
    has its own embedding space and learned weights.
    """

    def __init__(self, n_clusters=2, title_weight=0.7, details_weight=0.3):
        self.n_clusters = n_clusters
        self.title_weight = title_weight
        self.details_weight = details_weight
        # Reuse global model if available, else load new
        self.model = model

    def fit_predict(self, data):
        # Extract texts
        titles = [item["title"] for item in data]
        details = [item.get("details", "") for item in data]

        # Generate embeddings for each view
        title_embeds = self.model.encode(titles)
        details_embeds = self.model.encode(details)

        # Weighted combination of features directly (more efficient than similarity matrix for clustering)
        weighted_features = np.hstack(
            [title_embeds * self.title_weight, details_embeds * self.details_weight]
        )

        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(weighted_features)

        return labels


# Usage
wmc = WeightedMultiViewClustering(n_clusters=2, title_weight=0.7, details_weight=0.3)
labels = wmc.fit_predict(data)

for i, item in enumerate(data):
    print(f"{item['title']}: Cluster {labels[i]}")


print("\nStrategy 3: Distance-Based Weighted Clustering (Vectorized)")
print("-" * 60)


class WeightedDistanceClustering:
    """
    Uses custom weighted distance metric combining title and detail embeddings.
    Optimized with vectorization instead of loops.
    """

    def __init__(self, title_weight=0.7, details_weight=0.3):
        self.title_weight = title_weight
        self.details_weight = details_weight
        self.model = model

    def fit_predict(self, data, n_clusters=2):
        titles = [item["title"] for item in data]
        details = [item.get("details", "") for item in data]

        title_embeds = normalize(self.model.encode(titles))
        details_embeds = normalize(self.model.encode(details))

        # Compute cosine similarity matrices efficiently
        title_sim = cosine_similarity(title_embeds)
        details_sim = cosine_similarity(details_embeds)

        # Convert to distances (1 - sim)
        title_dist = 1 - title_sim
        details_dist = 1 - details_sim

        # Weighted combination of distance matrices
        combined_dist = (self.title_weight * title_dist) + (
            self.details_weight * details_dist
        )

        # Use agglomerative clustering with precomputed distance matrix
        agg_clustering = AgglomerativeClustering(
            n_clusters=n_clusters, metric="precomputed", linkage="average"
        )
        labels = agg_clustering.fit_predict(combined_dist)

        return labels


# Usage
wdc = WeightedDistanceClustering(title_weight=0.7, details_weight=0.3)
labels = wdc.fit_predict(data, n_clusters=2)

for i, item in enumerate(data):
    print(f"{item['title']}: Cluster {labels[i]}")


print("\nStrategy 4: Learnable Weights with Iterative Optimization")
print("-" * 60)


class AdaptiveWeightedClustering:
    """
    Learns optimal weights for title and details embeddings iteratively.
    """

    def __init__(
        self, n_clusters=2, initial_title_weight=0.5, learning_rate=0.1, n_iterations=10
    ):
        self.n_clusters = n_clusters
        self.title_weight = initial_title_weight
        self.details_weight = 1 - initial_title_weight
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.model = model

    def _compute_cluster_quality(self, embeddings, labels):
        """Compute silhouette-like score based on intra/inter cluster distances"""
        unique_labels = np.unique(labels)
        if len(unique_labels) < 2:
            return 0

        total_score = 0
        for label in unique_labels:
            mask = labels == label
            cluster_points = embeddings[mask]
            other_points = embeddings[~mask]

            if len(cluster_points) == 0 or len(other_points) == 0:
                continue

            # Intra-cluster distance (should be small)
            centroid = np.mean(cluster_points, axis=0)
            intra_dist = np.mean(np.linalg.norm(cluster_points - centroid, axis=1))

            # Inter-cluster distance (should be large)
            other_centroid = np.mean(other_points, axis=0)
            inter_dist = np.linalg.norm(centroid - other_centroid)

            if intra_dist > 1e-8:
                total_score += inter_dist / intra_dist

        return total_score

    def fit_predict(self, data):
        titles = [item["title"] for item in data]
        details = [item.get("details", "") for item in data]

        title_embeds = normalize(self.model.encode(titles))
        details_embeds = normalize(self.model.encode(details))

        best_weights = (self.title_weight, self.details_weight)
        best_score = -np.inf
        best_labels = None

        # Grid search over weight combinations
        weight_range = np.arange(0.1, 1.0, 0.1)

        for tw in weight_range:
            dw = 1 - tw

            # Create weighted embeddings
            weighted_features = np.hstack([title_embeds * tw, details_embeds * dw])

            # Cluster
            kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(weighted_features)

            # Evaluate quality
            score = self._compute_cluster_quality(weighted_features, labels)

            if score > best_score:
                best_score = score
                best_weights = (tw, dw)
                best_labels = labels

        print(
            f"Optimal weights - Title: {best_weights[0]:.2f}, Details: {best_weights[1]:.2f}"
        )
        return best_labels


# Usage
awc = AdaptiveWeightedClustering(n_clusters=2)
labels = awc.fit_predict(data)

for i, item in enumerate(data):
    print(f"{item['title']}: Cluster {labels[i]}")
