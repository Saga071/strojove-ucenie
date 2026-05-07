import matplotlib.pyplot as plt


def plot_clusters(clusters, centroids, title="K-means"):
    for cluster in clusters:
        xs = [p[0] for p in cluster]
        ys = [p[1] for p in cluster]
        plt.scatter(xs, ys)

    cx = [c[0] for c in centroids]
    cy = [c[1] for c in centroids]
    plt.scatter(cx, cy, marker="x", s=200, c="black")

    plt.title(title)
    plt.show()