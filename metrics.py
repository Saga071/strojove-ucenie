from kmeans import euclidean


def sse(clusters, centroids):
    error = 0
    for i, cluster in enumerate(clusters):
        for point in cluster:
            error += euclidean(point, centroids[i]) ** 2
    return error