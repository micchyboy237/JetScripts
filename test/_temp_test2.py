import warnings

import numpy as np
import umap
from sentence_transformers import SentenceTransformer
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

# Suppress specific warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning, module="umap")
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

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
TITLE_WEIGHT = 0.7
DETAILS_WEIGHT = 0.3

# Load embedding model once
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate separate embeddings
titles = [item["title"] for item in data]
details = [item.get("details", "") for item in data]

title_embeddings = model.encode(titles)
details_embeddings = model.encode(details)

# Normalize and weight
title_embeddings_norm = normalize(title_embeddings)
details_embeddings_norm = normalize(details_embeddings)

weighted_title = title_embeddings_norm * TITLE_WEIGHT
weighted_details = details_embeddings_norm * DETAILS_WEIGHT
combined_embeddings = np.hstack([weighted_title, weighted_details])

print("Strategy 1: Weighted Concatenation + UMAP + HDBSCAN")
print("-" * 50)

# K-Means
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
kmeans_labels = kmeans.fit_predict(combined_embeddings)

# UMAP + HDBSCAN
umap_model = umap.UMAP(n_components=2, random_state=42, metric="euclidean")
embeddings_2d = umap_model.fit_transform(combined_embeddings)

hdbscan = HDBSCAN(min_cluster_size=2, min_samples=1, metric="euclidean")
hdbscan_labels = hdbscan.fit_predict(embeddings_2d)

for i, item in enumerate(data):
    print(f"{item['title']}: KMeans={kmeans_labels[i]}, HDBSCAN={hdbscan_labels[i]}")

print("\nStrategy 2: Multi-View Clustering")
print("-" * 50)


class WeightedMultiViewClustering:
    def __init__(self, n_clusters=2, title_weight=0.7, details_weight=0.3):
        self.n_clusters = n_clusters
        self.title_weight = title_weight
        self.details_weight = details_weight
        self.model = model

    def fit_predict(self, data):
        titles = [item["title"] for item in data]
        details = [item.get("details", "") for item in data]

        title_embeds = self.model.encode(titles)
        details_embeds = self.model.encode(details)

        weighted_features = np.hstack(
            [title_embeds * self.title_weight, details_embeds * self.details_weight]
        )

        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        return kmeans.fit_predict(weighted_features)


wmc = WeightedMultiViewClustering(n_clusters=2, title_weight=0.7, details_weight=0.3)
labels = wmc.fit_predict(data)
for i, item in enumerate(data):
    print(f"{item['title']}: Cluster {labels[i]}")

print("\nStrategy 3: Distance-Based Weighted Clustering")
print("-" * 50)


class WeightedDistanceClustering:
    def __init__(self, title_weight=0.7, details_weight=0.3):
        self.title_weight = title_weight
        self.details_weight = details_weight
        self.model = model

    def fit_predict(self, data, n_clusters=2):
        titles = [item["title"] for item in data]
        details = [item.get("details", "") for item in data]

        title_embeds = normalize(self.model.encode(titles))
        details_embeds = normalize(self.model.encode(details))

        title_dist = 1 - cosine_similarity(title_embeds)
        details_dist = 1 - cosine_similarity(details_embeds)

        combined_dist = (self.title_weight * title_dist) + (
            self.details_weight * details_dist
        )

        agg_clustering = AgglomerativeClustering(
            n_clusters=n_clusters, metric="precomputed", linkage="average"
        )
        return agg_clustering.fit_predict(combined_dist)


wdc = WeightedDistanceClustering(title_weight=0.7, details_weight=0.3)
labels = wdc.fit_predict(data, n_clusters=2)
for i, item in enumerate(data):
    print(f"{item['title']}: Cluster {labels[i]}")

print("\nStrategy 4: Learnable Weights")
print("-" * 50)


class AdaptiveWeightedClustering:
    def __init__(self, n_clusters=2):
        self.n_clusters = n_clusters
        self.model = model

    def _compute_quality(self, embeddings, labels):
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

            centroid = np.mean(cluster_points, axis=0)
            intra_dist = np.mean(np.linalg.norm(cluster_points - centroid, axis=1))
            inter_dist = np.linalg.norm(centroid - np.mean(other_points, axis=0))

            if intra_dist > 1e-8:
                total_score += inter_dist / intra_dist
        return total_score

    def fit_predict(self, data):
        titles = [item["title"] for item in data]
        details = [item.get("details", "") for item in data]

        title_embeds = normalize(self.model.encode(titles))
        details_embeds = normalize(self.model.encode(details))

        best_weights = (0.5, 0.5)
        best_score = -np.inf
        best_labels = None

        for tw in np.arange(0.1, 1.0, 0.1):
            dw = 1 - tw
            weighted_features = np.hstack([title_embeds * tw, details_embeds * dw])

            kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(weighted_features)

            score = self._compute_quality(weighted_features, labels)
            if score > best_score:
                best_score = score
                best_weights = (tw, dw)
                best_labels = labels

        print(
            f"Optimal weights - Title: {best_weights[0]:.2f}, Details: {best_weights[1]:.2f}"
        )
        return best_labels


awc = AdaptiveWeightedClustering(n_clusters=2)
labels = awc.fit_predict(data)
for i, item in enumerate(data):
    print(f"{item['title']}: Cluster {labels[i]}")
