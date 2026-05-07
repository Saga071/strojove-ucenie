import random
import matplotlib.pyplot as plt

def train_val_split(data, labels, train_ratio=0.8):
    combined = list(zip(data, labels))
    random.shuffle(combined)

    split = int(len(combined) * train_ratio)
    train = combined[:split]
    val = combined[split:]

    X_train, y_train = zip(*train)
    X_val, y_val = zip(*val)

    return list(X_train), list(y_train), list(X_val), list(y_val)


def plot_loss(train_loss, val_loss, title):
    plt.plot(train_loss, label="Train loss")
    plt.plot(val_loss, label="Validation loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()