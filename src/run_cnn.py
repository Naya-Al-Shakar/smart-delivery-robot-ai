"""Part H - CNN demonstration (door-number reader): experiments + figures."""
import json
import os

import numpy as np
import torch
import matplotlib.pyplot as plt

from plot_style import PALETTE
from cnn import DoorNumberCNN, PixelMLP, load_door_digits, train, n_params
from neural_net import classification_report

FIG = os.environ.get("FIG_DIR", "../figures")
RES = os.environ.get("RES_DIR", "../results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)


def main(epochs=40):
    torch.manual_seed(0)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = load_door_digits()
    cnn = DoorNumberCNN()
    h_cnn = train(cnn, (Xtr, ytr), (Xva, yva), epochs=epochs)
    torch.manual_seed(0)
    mlp = PixelMLP()
    h_mlp = train(mlp, (Xtr, ytr), (Xva, yva), epochs=epochs)
    cnn.eval()
    mlp.eval()
    with torch.no_grad():
        p_cnn = cnn(Xte).argmax(1).numpy()
        p_mlp = mlp(Xte).argmax(1).numpy()
        # robustness: dirty / scratched door plates = add Gaussian noise
        noise = {}
        g = torch.Generator().manual_seed(0)
        for sd in [0.0, 0.1, 0.2, 0.3, 0.4]:
            Xn = (Xte + sd * torch.randn(Xte.shape, generator=g)).clamp(0, 1)
            noise[sd] = dict(cnn=float((cnn(Xn).argmax(1) == yte).float().mean()),
                             mlp=float((mlp(Xn).argmax(1) == yte).float().mean()))
    rep_cnn = classification_report(yte.numpy(), p_cnn, 10)
    rep_mlp = classification_report(yte.numpy(), p_mlp, 10)
    out = dict(n_train=len(ytr), n_val=len(yva), n_test=len(yte),
               cnn_params=n_params(cnn), mlp_params=n_params(mlp),
               cnn_test=rep_cnn, mlp_test=rep_mlp, noise=noise,
               cnn_seconds=h_cnn["seconds"], mlp_seconds=h_mlp["seconds"],
               cnn_final=dict(train_acc=h_cnn["train_acc"][-1], val_acc=h_cnn["val_acc"][-1]),
               mlp_final=dict(train_acc=h_mlp["train_acc"][-1], val_acc=h_mlp["val_acc"][-1]),
               shapes={"input": [1, 8, 8], "conv1": [8, 8, 8], "pool1": [8, 4, 4], "conv2": [16, 4, 4],
                       "pool2": [16, 2, 2], "flatten": [64], "fc1": [32], "output": [10]})

    # samples
    fig, axes = plt.subplots(2, 10, figsize=(13, 3))
    for k, ax in enumerate(axes.flat):
        i = int((yte == (k % 10)).nonzero()[k // 10])
        ax.imshow(Xte[i, 0], cmap="gray_r")
        ok = p_cnn[i] == yte[i].item()
        ax.set_title(f"true {yte[i].item()} | CNN {p_cnn[i]}", fontsize=8,
                     color=PALETTE["teal"] if ok else PALETTE["red"])
        ax.axis("off")
    fig.suptitle("Door-number images (8x8 pixels) and CNN predictions on the test set", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG}/20_cnn_samples.png")
    plt.close(fig)

    # filters + feature maps
    x = Xte[:1]
    with torch.no_grad():
        c1, p1, c2, p2 = cnn.features(x)
    fig, axes = plt.subplots(4, 9, figsize=(13, 6.2))
    for ax in axes.flat:
        ax.axis("off")
    axes[0, 0].imshow(x[0, 0], cmap="gray_r")
    axes[0, 0].set_title(f"input (digit {yte[0].item()})", fontsize=8)
    W1 = cnn.conv1.weight.detach()[:, 0]
    for k in range(8):
        axes[0, k + 1].imshow(W1[k], cmap="RdBu_r")
        axes[0, k + 1].set_title(f"filter {k + 1} (3x3)", fontsize=8)
        axes[1, k + 1].imshow(c1[0, k], cmap="viridis")
        axes[1, k + 1].set_title(f"conv1 map {k + 1} (8x8)", fontsize=8)
        axes[2, k + 1].imshow(p1[0, k], cmap="viridis")
        axes[2, k + 1].set_title(f"pool1 map {k + 1} (4x4)", fontsize=8)
        axes[3, k + 1].imshow(c2[0, k], cmap="viridis")
        axes[3, k + 1].set_title(f"conv2 map {k + 1} (4x4)", fontsize=8)
    for r, t in enumerate(["learned filters", "after conv + ReLU", "after 2x2 max-pool", "2nd conv layer"]):
        axes[r, 0].text(0.0, 0.5, t, fontsize=9, fontweight="bold", transform=axes[r, 0].transAxes,
                        ha="left") if r > 0 else None
    fig.suptitle("What the CNN computes: filters -> feature maps -> pooled maps", fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG}/21_cnn_feature_maps.png")
    plt.close(fig)

    # training curves + confusion + noise
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    axes[0].plot(h_cnn["train_loss"], color=PALETTE["teal"], lw=2, label="CNN train")
    axes[0].plot(h_cnn["val_loss"], color=PALETTE["teal"], lw=2, ls="--", label="CNN validation")
    axes[0].plot(h_mlp["train_loss"], color=PALETTE["orange"], lw=2, label="pixel-MLP train")
    axes[0].plot(h_mlp["val_loss"], color=PALETTE["orange"], lw=2, ls="--", label="pixel-MLP validation")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("epoch")
    axes[0].set_title("Cross-entropy loss")
    axes[0].legend(fontsize=8)
    M = np.array(rep_cnn["confusion"])
    axes[1].imshow(M, cmap="Blues")
    for i in range(10):
        for j in range(10):
            if M[i, j]:
                axes[1].text(j, i, M[i, j], ha="center", va="center", fontsize=8,
                             color="white" if M[i, j] > M.max() / 2 else "black")
    axes[1].set_xticks(range(10))
    axes[1].set_yticks(range(10))
    axes[1].set_xlabel("predicted digit")
    axes[1].set_ylabel("true digit")
    axes[1].grid(False)
    axes[1].set_title(f"CNN confusion matrix (test acc {rep_cnn['accuracy']:.3f})")
    sds = list(noise)
    axes[2].plot(sds, [noise[s]["cnn"] for s in sds], marker="o", color=PALETTE["teal"], lw=2, label="CNN")
    axes[2].plot(sds, [noise[s]["mlp"] for s in sds], marker="s", color=PALETTE["orange"], lw=2, label="pixel-MLP")
    axes[2].set_xlabel("noise std added to the image (dirty plate)")
    axes[2].set_ylabel("test accuracy")
    axes[2].set_title("Robustness to noisy door plates")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(f"{FIG}/22_cnn_results.png")
    plt.close(fig)

    json.dump(out, open(f"{RES}/cnn_results.json", "w"), indent=1, default=float)
    return out


if __name__ == "__main__":
    o = main()
    print({k: v for k, v in o.items() if k not in ("cnn_test", "mlp_test")})
    print(o["cnn_test"]["accuracy"], o["cnn_test"]["macro_f1"], o["mlp_test"]["accuracy"], o["mlp_test"]["macro_f1"])
