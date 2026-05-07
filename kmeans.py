import random
import math


def euclidean(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(len(a))))


def init_centroids(data, k):
    return random.sample(data, k)


def assign_clusters(data, centroids):
    clusters = [[] for _ in centroids]
    for point in data:
        distances = [euclidean(point, c) for c in centroids]
        idx = distances.index(min(distances))
        clusters[idx].append(point)
    return clusters


def update_centroids(clusters):
    centroids = []
    for cluster in clusters:
        if not cluster:
            continue
        dim = len(cluster[0])
        centroid = [
            sum(p[i] for p in cluster) / len(cluster)
            for i in range(dim)
        ]
        centroids.append(centroid)
    return centroids


def kmeans(data, k, max_iter=100):
    centroids = init_centroids(data, k)

    for _ in range(max_iter):
        clusters = assign_clusters(data, centroids)
        new_centroids = update_centroids(clusters)

        if new_centroids == centroids:
            break

        centroids = new_centroids

    return clusters, centroids