"""
cnn.py - Convolutional Neural Network demo: the robot READS DOOR NUMBERS.

When the robot arrives in a building it must check the apartment number written
on the door before handing over the parcel. We train a small CNN (PyTorch) on
the UCI "Optical Recognition of Handwritten Digits" dataset (1,797 grey-scale
8x8 images, digits 0-9), shipped with scikit-learn as `load_digits`.

Architecture (input 1 x 8 x 8):
    Conv2d(1 -> 8, 3x3, padding 1)  + ReLU   -> 8 feature maps 8x8
    MaxPool 2x2                              -> 8 x 4 x 4
    Conv2d(8 -> 16, 3x3, padding 1) + ReLU   -> 16 x 4 x 4
    MaxPool 2x2                              -> 16 x 2 x 2
    Flatten                                  -> 64
    Linear(64 -> 32) + ReLU                  (fully connected)
    Linear(32 -> 10)  (+ Softmax inside the cross-entropy loss)
"""
import time

import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits


class DoorNumberCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.act = nn.ReLU()
        self.fc1 = nn.Linear(16 * 2 * 2, 32)
        self.fc2 = nn.Linear(32, 10)

    def features(self, x):
        """Returns the intermediate feature maps (for visualisation)."""
        c1 = self.act(self.conv1(x))
        p1 = self.pool(c1)
        c2 = self.act(self.conv2(p1))
        p2 = self.pool(c2)
        return c1, p1, c2, p2

    def forward(self, x):
        _, _, _, p2 = self.features(x)
        h = self.act(self.fc1(p2.flatten(1)))
        return self.fc2(h)


class PixelMLP(nn.Module):
    """Baseline without convolutions: flatten the 64 pixels -> 64 -> 10."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))

    def forward(self, x):
        return self.net(x)


def load_door_digits(seed=0):
    d = load_digits()
    X = (d.images / 16.0).astype(np.float32)[:, None, :, :]   # scale pixels to [0,1]
    y = d.target.astype(np.int64)
    idx = np.random.default_rng(seed).permutation(len(y))
    a, b = int(0.7 * len(y)), int(0.85 * len(y))
    sl = lambda I: (torch.tensor(X[I]), torch.tensor(y[I], dtype=torch.long))
    return sl(idx[:a]), sl(idx[a:b]), sl(idx[b:])


def train(model, train_set, val_set, epochs=40, lr=0.01, batch=64, weight_decay=0.0, seed=0):
    torch.manual_seed(seed)
    Xtr, ytr = train_set
    Xva, yva = val_set
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(ytr))
        for s in range(0, len(ytr), batch):
            idx = perm[s:s + batch]
            opt.zero_grad()                       # clear old gradients
            loss = loss_fn(model(Xtr[idx]), ytr[idx])   # forward pass + loss
            loss.backward()                       # backpropagation
            opt.step()                            # weight update
        model.eval()
        with torch.no_grad():
            for X, y, k in ((Xtr, ytr, "train"), (Xva, yva, "val")):
                out = model(X)
                hist[f"{k}_loss"].append(loss_fn(out, y).item())
                hist[f"{k}_acc"].append((out.argmax(1) == y).float().mean().item())
    hist["seconds"] = time.perf_counter() - t0
    return hist


def n_params(model):
    return sum(p.numel() for p in model.parameters())
