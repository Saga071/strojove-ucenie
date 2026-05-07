import math
import random

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def sigmoid_deriv(y):
    return y * (1 - y)

def mse(y_true, y_pred):
    return (y_true - y_pred) ** 2


class MLP:
    def __init__(self, input_size, hidden_size, lr=0.01):
        self.lr = lr

        self.W1 = [[random.uniform(-0.5, 0.5) for _ in range(hidden_size)]
                   for _ in range(input_size)]
        self.b1 = [0.0] * hidden_size

        self.W2 = [random.uniform(-0.5, 0.5) for _ in range(hidden_size)]
        self.b2 = 0.0

    def forward(self, x):
        self.h = [sigmoid(sum(x[i] * self.W1[i][j] for i in range(len(x))) + self.b1[j])
                  for j in range(len(self.b1))]
        self.y = sigmoid(sum(self.h[j] * self.W2[j] for j in range(len(self.h))) + self.b2)
        return self.y

    def backward(self, x, y_true):
        error = y_true - self.y
        delta_out = error * sigmoid_deriv(self.y)

        for j in range(len(self.W2)):
            self.W2[j] += self.lr * delta_out * self.h[j]
        self.b2 += self.lr * delta_out

        for j in range(len(self.h)):
            delta_h = delta_out * self.W2[j] * sigmoid_deriv(self.h[j])
            for i in range(len(x)):
                self.W1[i][j] += self.lr * delta_h * x[i]
            self.b1[j] += self.lr * delta_h


def train_mlp(model, X_train, y_train, X_val, y_val, epochs=20):
    train_losses = []
    val_losses = []
    test_accuracies = []

    for _ in range(epochs):
        # Trénovanie
        loss_t = 0
        for x, y in zip(X_train, y_train):
            y_pred = model.forward(x)
            loss_t += mse(y, y_pred)
            model.backward(x, y)
        train_losses.append(loss_t / len(X_train))

        # Testovanie
        loss_v = 0
        correct = 0
        for x, y in zip(X_val, y_val):
            y_pred = model.forward(x)
            loss_v += mse(y, y_pred)
            if round(y_pred) == y:
                correct += 1
        val_losses.append(loss_v / len(X_val))
        test_accuracies.append(correct / len(X_val))

    return train_losses, val_losses, test_accuracies