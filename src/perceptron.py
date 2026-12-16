"""
perceptron.py - The Perceptron Learning Algorithm (course notation, Chapter 6).

    features      f = (f1, ..., fn)
    weights       w = (w1, ..., wn), bias b
    score         z = w . f + b            (weighted sum)
    activation    g(z) = +1 if z >= 0 else -1   (hard threshold / step)
    prediction    y_hat = g(z)

Learning rule (only when the prediction is WRONG, i.e. y * z <= 0):
    w <- w + alpha * y * f
    b <- b + alpha * y
A positive example that was predicted negative pulls w TOWARD f; a negative
example predicted positive pushes w AWAY from f.

Averaged perceptron: same updates, but the final model is the average of all
the intermediate (w, b) -> much more stable on non-separable data.
"""
import numpy as np


class Perceptron:
    def __init__(self, n_features, alpha=1.0, averaged=False, seed=0):
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.alpha = alpha
        self.averaged = averaged
        self.rng = np.random.default_rng(seed)
        self.history = []            # (epoch, mistakes, train_acc)
        self.log = []                # first few updates written out, for the report

    def score(self, F):
        return F @ self.w + self.b

    def predict(self, F, use_avg=True):
        if self.averaged and use_avg and hasattr(self, "w_avg"):
            z = F @ self.w_avg + self.b_avg
        else:
            z = self.score(F)
        return np.where(z >= 0, 1, -1)

    def fit(self, F, y, epochs=20, shuffle=True, log_first=3):
        n = len(y)
        w_sum, b_sum, count = np.zeros_like(self.w), 0.0, 0
        for ep in range(1, epochs + 1):
            order = self.rng.permutation(n) if shuffle else np.arange(n)
            mistakes = 0
            for i in order:
                z = self.w @ F[i] + self.b
                if y[i] * z <= 0:                       # wrong (or on the boundary)
                    if len(self.log) < log_first:
                        self.log.append(dict(i=int(i), f=F[i].copy(), y=int(y[i]), z=float(z),
                                             w_before=self.w.copy(), b_before=self.b))
                    self.w = self.w + self.alpha * y[i] * F[i]
                    self.b = self.b + self.alpha * y[i]
                    if len(self.log) <= log_first and "w_after" not in self.log[-1]:
                        self.log[-1]["w_after"] = self.w.copy()
                        self.log[-1]["b_after"] = self.b
                    mistakes += 1
                w_sum += self.w
                b_sum += self.b
                count += 1
            if self.averaged:
                self.w_avg, self.b_avg = w_sum / count, b_sum / count
            acc = (self.predict(F) == y).mean()
            self.history.append((ep, mistakes, acc))
            if mistakes == 0:                           # converged (separable data)
                break
        return self
