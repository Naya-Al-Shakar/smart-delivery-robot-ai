"""
neural_net.py - A fully-connected neural network written from scratch in NumPy,
so that every step of forward propagation and backpropagation is visible.

Architecture used for the robot (classify a mission as on time / late / very late):
    input layer  : 8 features
    hidden layer 1: 16 neurons, ReLU
    hidden layer 2: 8 neurons, ReLU
    output layer : 3 neurons, Softmax  -> probabilities of the 3 classes

Forward propagation, layer l:
    z[l] = a[l-1] W[l] + b[l]        (weighted sum)
    a[l] = g(z[l])                   (activation)
Loss: cross-entropy  L = -(1/N) sum_i log p_i,true_class

Backpropagation (chain rule, from the output back to the input):
    output layer (softmax + cross-entropy):  dz[L] = (p - Y_onehot) / N
    for l = L..1:
        dW[l] = a[l-1]^T dz[l]       (+ lambda*W[l]  for L2, + lambda*sign(W[l]) for L1)
        db[l] = sum over batch of dz[l]
        da[l-1] = dz[l] W[l]^T
        dz[l-1] = da[l-1] * g'(z[l-1])
Update: W <- W - eta * dW,  b <- b - eta * db
"""
import numpy as np

# ---------------------------------------------------------------- activations
def relu(z):
    return np.maximum(0, z)


def relu_grad(z):
    return (z > 0).astype(float)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -50, 50)))


def sigmoid_grad(z):
    s = sigmoid(z)
    return s * (1 - s)


def tanh(z):
    return np.tanh(z)


def tanh_grad(z):
    return 1 - np.tanh(z) ** 2


ACT = {"relu": (relu, relu_grad), "sigmoid": (sigmoid, sigmoid_grad), "tanh": (tanh, tanh_grad)}


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)        # numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(P, y):
    return float(-np.mean(np.log(P[np.arange(len(y)), y] + 1e-12)))


class MLP:
    def __init__(self, sizes, activation="relu", l1=0.0, l2=0.0, lr=0.05, seed=0):
        """sizes = [n_in, h1, ..., n_out]"""
        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            # He initialisation for ReLU, Xavier for tanh / sigmoid
            scale = np.sqrt(2 / n_in) if activation == "relu" else np.sqrt(1 / n_in)
            self.W.append(rng.normal(0, scale, (n_in, n_out)))
            self.b.append(np.zeros(n_out))
        self.g, self.g_grad = ACT[activation]
        self.activation = activation
        self.l1, self.l2, self.lr = l1, l2, lr
        self.rng = rng

    # ---------------------------------------------------------- forward pass
    def forward(self, X):
        """Returns output probabilities and the cache of (z, a) of every layer."""
        a = X
        cache = [(None, X)]
        for l, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            a = softmax(z) if l == len(self.W) - 1 else self.g(z)
            cache.append((z, a))
        return a, cache

    def predict_proba(self, X):
        return self.forward(X)[0]

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def penalty(self):
        return (self.l1 * sum(np.abs(W).sum() for W in self.W)
                + 0.5 * self.l2 * sum((W ** 2).sum() for W in self.W))

    def loss(self, X, y, with_penalty=False):
        L = cross_entropy(self.predict_proba(X), y)
        return L + self.penalty() if with_penalty else L

    # --------------------------------------------------------- backward pass
    def backward(self, cache, y):
        P = cache[-1][1]
        N = len(y)
        Y = np.zeros_like(P)
        Y[np.arange(N), y] = 1
        dz = (P - Y) / N                       # dL/dz at the softmax output
        dWs, dbs = [None] * len(self.W), [None] * len(self.W)
        for l in range(len(self.W) - 1, -1, -1):
            a_prev = cache[l][1]
            dW = a_prev.T @ dz
            if self.l2:
                dW += self.l2 * self.W[l]       # derivative of (l2/2)*||W||^2
            if self.l1:
                dW += self.l1 * np.sign(self.W[l])  # (sub)derivative of l1*|W|
            dWs[l], dbs[l] = dW, dz.sum(axis=0)
            if l > 0:
                da = dz @ self.W[l].T
                dz = da * self.g_grad(cache[l][0])
        return dWs, dbs

    def step(self, dWs, dbs):
        for l in range(len(self.W)):
            self.W[l] -= self.lr * dWs[l]
            self.b[l] -= self.lr * dbs[l]

    def fit(self, X, y, epochs=100, batch_size=32, X_val=None, y_val=None, verbose=False,
            keep_best=False):
        """Mini-batch gradient descent. keep_best=True -> early stopping: keep the
        weights of the epoch with the lowest validation loss."""
        best = (np.inf, None, -1)
        hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
        n = len(y)
        for ep in range(epochs):
            order = self.rng.permutation(n)
            for s in range(0, n, batch_size):
                idx = order[s:s + batch_size]
                _, cache = self.forward(X[idx])
                self.step(*self.backward(cache, y[idx]))
            hist["train_loss"].append(self.loss(X, y))
            hist["train_acc"].append(float((self.predict(X) == y).mean()))
            if X_val is not None:
                hist["val_loss"].append(self.loss(X_val, y_val))
                hist["val_acc"].append(float((self.predict(X_val) == y_val).mean()))
                if keep_best and hist["val_loss"][-1] < best[0]:
                    best = (hist["val_loss"][-1], ([W.copy() for W in self.W], [b.copy() for b in self.b]), ep)
            if verbose and (ep % 20 == 0 or ep == epochs - 1):
                print(f"epoch {ep:4d}  train loss {hist['train_loss'][-1]:.4f}"
                      + (f"  val loss {hist['val_loss'][-1]:.4f}" if X_val is not None else ""))
        if keep_best and best[1] is not None:
            self.W, self.b = best[1]
            hist["best_epoch"] = best[2] + 1
        self.history = hist
        return self


def gradient_check(net, X, y, eps=1e-5, n_checks=10, seed=0):
    """Compare backprop gradients with numerical (finite-difference) gradients.
    A relative error around 1e-7 proves the backprop code is correct."""
    rng = np.random.default_rng(seed)
    _, cache = net.forward(X)
    dWs, _ = net.backward(cache, y)
    errs = []
    for _ in range(n_checks):
        l = rng.integers(len(net.W))
        i, j = rng.integers(net.W[l].shape[0]), rng.integers(net.W[l].shape[1])
        old = net.W[l][i, j]
        net.W[l][i, j] = old + eps
        Lp = net.loss(X, y, with_penalty=True)
        net.W[l][i, j] = old - eps
        Lm = net.loss(X, y, with_penalty=True)
        net.W[l][i, j] = old
        num = (Lp - Lm) / (2 * eps)
        ana = dWs[l][i, j]
        errs.append(abs(num - ana) / max(1e-12, abs(num) + abs(ana)))
    return float(np.max(errs))


# -------------------------------------------------------------------- metrics
def confusion_matrix(y_true, y_pred, k):
    M = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        M[t, p] += 1
    return M


def classification_report(y_true, y_pred, k):
    """Accuracy and per-class precision / recall / F1 computed by hand."""
    M = confusion_matrix(y_true, y_pred, k)
    out = {"accuracy": float(np.trace(M) / M.sum()), "per_class": []}
    for c in range(k):
        tp = M[c, c]
        fp = M[:, c].sum() - tp
        fn = M[c, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out["per_class"].append(dict(precision=float(prec), recall=float(rec), f1=float(f1),
                                     support=int(M[c, :].sum())))
    out["macro_f1"] = float(np.mean([d["f1"] for d in out["per_class"]]))
    out["confusion"] = M.tolist()
    return out
