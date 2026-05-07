from data import download_uci_datasets, load_iris, load_wine, load_mall, load_iris_with_labels
from kmeans import kmeans
from metrics import sse
from visualize import plot_clusters
from mlp import MLP, train_mlp
from mlp_utils import train_val_split, plot_loss


# ==========================
# Download datasets
# ==========================

download_uci_datasets()


# ==========================
# K-MEANS EXPERIMENT
# ==========================

datasets = {
    "Iris": (load_iris(), 3),
    "Wine": (load_wine(), 3),
    "Mall": (load_mall(), 5)
}

for name, (data, k) in datasets.items():

    if not data:
        print(f"{name}: dataset is empty!")
        continue

    clusters, centroids = kmeans(data, k)

    print(f"{name} SSE:", sse(clusters, centroids))

    # Visualization only for 2D datasets
    if len(data[0]) == 2:
        plot_clusters(clusters, centroids, title=name)


# ==========================
# MLP EXPERIMENT (IRIS)
# ==========================

X, y = load_iris_with_labels()

Xtr, ytr, Xv, yv = train_val_split(X, y)

mlp = MLP(input_size=4, hidden_size=8, lr=0.01)

train_loss, val_loss = train_mlp(
    mlp,
    Xtr,
    ytr,
    Xv,
    yv,
    epochs=15
)

plot_loss(train_loss, val_loss, "MLP Iris – Train vs Validation Loss")