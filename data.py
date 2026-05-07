import os
import urllib.request

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

UCI_URLS = {
    "iris.csv":
        "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data",
    "wine.csv":
        "https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data",
}


def download_uci_datasets():
    for name, url in UCI_URLS.items():
        path = os.path.join(DATA_DIR, name)
        if not os.path.exists(path):
            print(f"Downloading {name}...")
            urllib.request.urlretrieve(url, path)
        else:
            print(f"{name} already exists")


def normalize(data):
    """Min-max normalizácia: všetky hodnoty budú v rozsahu 0–1"""
    if not data:
        return data
    mins = [min(row[i] for row in data) for i in range(len(data[0]))]
    maxs = [max(row[i] for row in data) for i in range(len(data[0]))]
    return [
        [
            (x - mins[i]) / (maxs[i] - mins[i]) if maxs[i] != mins[i] else 0.0
            for i, x in enumerate(row)
        ]
        for row in data
    ]


def load_iris():
    data = []
    with open(os.path.join(DATA_DIR, "iris.csv"), "r") as f:
        for line in f:
            row = line.strip().split(",")
            if len(row) < 5:
                continue
            try:
                data.append([
                    float(row[0]),
                    float(row[1]),
                    float(row[2]),
                    float(row[3])
                ])
            except:
                continue
    return data


def load_wine():
    data = []
    with open(os.path.join(DATA_DIR, "wine.csv"), "r") as f:
        for line in f:
            row = line.strip().split(",")
            if len(row) < 14:
                continue
            try:
                data.append([float(x) for x in row[1:]])
            except:
                continue
    return data


def load_mall():
    data = []
    with open("data/mall.csv") as f:
        next(f)
        for line in f:
            row = line.strip().split(",")
            try:
                data.append([
                    float(row[3]),  # Annual Income
                    float(row[4])   # Spending Score
                ])
            except:
                continue
    return data


def load_iris_with_labels():
    X, y = [], []
    with open("data/iris.csv") as f:
        for line in f:
            row = line.strip().split(",")
            if len(row) < 5:
                continue
            X.append([
                float(row[0]),
                float(row[1]),
                float(row[2]),
                float(row[3])
            ])
            y.append(1 if row[4] == "Iris-setosa" else 0)
    return X, y