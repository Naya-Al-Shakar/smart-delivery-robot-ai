"""
gradient_descent.py - Learning by minimising an error with Gradient Descent.

Task: predict the delivery time (minutes) of a mission from its 8 features.
Model (linear regression = one linear neuron):   y_hat = X w + b

Loss = Mean Squared Error  L(w,b) = (1/N) * sum_i (y_hat_i - y_i)^2

Gradients (derived with the chain rule):
    dL/dw = (2/N) * X^T (y_hat - y)
    dL/db = (2/N) * sum_i (y_hat_i - y_i)

Update (one step of gradient descent, learning rate eta):
    w <- w - eta * dL/dw
    b <- b - eta * dL/db

One EPOCH = one full pass over the training data. With batch GD that is one
update per epoch; with mini-batch SGD it is N/batch_size updates per epoch.
"""
import numpy as np


def mse(y_hat, y):
    return float(np.mean((y_hat - y) ** 2))


class LinearRegressionGD:
    def __init__(self, n_features, lr=0.05, seed=0):
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.lr = lr
        self.rng = np.random.default_rng(seed)

    def predict(self, X):
        return X @ self.w + self.b

    def gradients(self, X, y):
        err = self.predict(X) - y
        n = len(y)
        return (2 / n) * X.T @ err, (2 / n) * err.sum()

    def fit(self, X, y, epochs=100, batch_size=None, X_val=None, y_val=None):
        """batch_size=None -> full-batch gradient descent."""
        hist = {"train": [mse(self.predict(X), y)], "val": []}
        if X_val is not None:
            hist["val"].append(mse(self.predict(X_val), y_val))
        n = len(y)
        for ep in range(epochs):
            if batch_size is None:
                gw, gb = self.gradients(X, y)
                self.w -= self.lr * gw
                self.b -= self.lr * gb
            else:
                order = self.rng.permutation(n)
                for s in range(0, n, batch_size):
                    idx = order[s:s + batch_size]
                    gw, gb = self.gradients(X[idx], y[idx])
                    self.w -= self.lr * gw
                    self.b -= self.lr * gb
            tr = mse(self.predict(X), y)
            hist["train"].append(tr if np.isfinite(tr) else np.nan)
            if X_val is not None:
                hist["val"].append(mse(self.predict(X_val), y_val))
            if not np.isfinite(tr) or tr > 1e12:      # diverged
                break
        self.history = hist
        return self


def closed_form(X, y):
    """Normal equation (exact minimiser) - used only to CHECK gradient descent."""
    A = np.c_[X, np.ones(len(X))]
    theta = np.linalg.lstsq(A, y, rcond=None)[0]
    return theta[:-1], theta[-1]
