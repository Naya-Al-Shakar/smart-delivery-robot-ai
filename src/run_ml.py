"""Parts E, F, G, I - dataset, Perceptron, Gradient Descent, Neural Network,
Regularization: experiments + figures."""
import json
import os
import time

import numpy as np
import matplotlib.pyplot as plt

from plot_style import PALETTE
from dataset import (build_dataset, load_csv, to_arrays, split, Standardizer, FEATURES, STATUS_NAMES)
from perceptron import Perceptron
from gradient_descent import LinearRegressionGD, closed_form, mse
from neural_net import MLP, gradient_check, classification_report, sigmoid

FIG = os.environ.get("FIG_DIR", "../figures")
RES = os.environ.get("RES_DIR", "../results")
DATA = os.environ.get("DATA_DIR", "../data")
for d in (FIG, RES, DATA):
    os.makedirs(d, exist_ok=True)
CLS_COLORS = [PALETTE["teal"], PALETTE["gold"], PALETTE["red"]]


def plot_confusion(ax, M, labels, title):
    M = np.array(M)
    ax.imshow(M, cmap="Blues")
    for i in range(len(M)):
        for j in range(len(M)):
            ax.text(j, i, M[i, j], ha="center", va="center",
                    color="white" if M[i, j] > M.max() / 2 else "black", fontsize=11)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    ax.grid(False)


def main():
    out = {}
    csv_path = f"{DATA}/delivery_missions.csv"
    if not os.path.exists(csv_path):
        build_dataset(n=3000, path=csv_path)
    rows = load_csv(csv_path)
    X, y_time, y_bin, y_cls = to_arrays(rows)
    tr, va, te = split(len(X))
    sc = Standardizer().fit(X[tr])
    Xs = sc.transform(X)
    out["dataset"] = dict(n=len(X), n_train=len(tr), n_val=len(va), n_test=len(te), features=FEATURES,
                          class_counts=np.bincount(y_cls).tolist(), on_time_rate=float((y_bin == 1).mean()),
                          mean=X.mean(0).round(3).tolist(), std=X.std(0).round(3).tolist(),
                          min=X.min(0).tolist(), max=X.max(0).tolist(),
                          time_mean=float(y_time.mean()), time_std=float(y_time.std()),
                          example_rows=rows[:5])

    # ------------------------------------------------------------ dataset figure
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    cnt = np.bincount(y_cls)
    b = axes[0].bar(STATUS_NAMES, cnt, color=CLS_COLORS)
    axes[0].bar_label(b)
    axes[0].set_title("Mission outcome (3,000 simulated missions)")
    axes[0].grid(axis="x", visible=False)
    axes[1].hist(y_time, bins=40, color=PALETTE["teal"], alpha=0.85)
    axes[1].set_xlabel("delivery time (min)")
    axes[1].set_title("Delivery time distribution")
    low = X[:, 4] < 35
    d = np.array([float(r["delay_min"]) for r in rows])
    axes[2].scatter(X[~low, 0], d[~low], s=6, alpha=0.4, color=PALETTE["sky"], label="battery >= 35%")
    axes[2].scatter(X[low, 0], d[low], s=6, alpha=0.5, color=PALETTE["orange"], label="battery < 35%")
    axes[2].axhline(0, color="#333", lw=0.8)
    axes[2].axhline(5, color=PALETTE["red"], lw=0.8, ls="--")
    axes[2].set_xlabel("route distance (cells)")
    axes[2].set_ylabel("delay vs promise (min)")
    axes[2].set_title("Non-linear effect: long trip + low battery")
    axes[2].legend(markerscale=3)
    fig.tight_layout()
    fig.savefig(f"{FIG}/11_dataset.png")
    plt.close(fig)

    corr = np.corrcoef(np.c_[X, y_time].T)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    labs = FEATURES + ["delivery_time"]
    ax.set_xticks(range(len(labs)), labs, rotation=60, ha="right")
    ax.set_yticks(range(len(labs)), labs)
    for i in range(len(labs)):
        for j in range(len(labs)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.grid(False)
    ax.set_title("Correlation between features and delivery time")
    fig.colorbar(im, fraction=0.04)
    fig.tight_layout()
    fig.savefig(f"{FIG}/12_correlation.png")
    plt.close(fig)
    out["dataset"]["corr_with_time"] = dict(zip(FEATURES, corr[-1, :-1].round(3).tolist()))

    # ------------------------------------------------------------ PERCEPTRON
    # (a) 2-feature version to SEE the line
    pair = [FEATURES.index("congested_cells"), FEATURES.index("package_kg")]
    p2 = Perceptron(2, alpha=1.0, seed=1).fit(Xs[tr][:, pair], y_bin[tr], epochs=15, log_first=3)
    p2a = Perceptron(2, alpha=1.0, averaged=True, seed=1).fit(Xs[tr][:, pair], y_bin[tr], epochs=15)
    # (b) all 8 features
    p8 = Perceptron(8, alpha=1.0, seed=0).fit(Xs[tr], y_bin[tr], epochs=30)
    p8a = Perceptron(8, alpha=1.0, averaged=True, seed=0).fit(Xs[tr], y_bin[tr], epochs=30)
    acc = lambda m, F, y: float((m.predict(F) == y).mean())
    out["perceptron"] = dict(
        pair=[FEATURES[i] for i in pair],
        two_feat=dict(w=p2.w.tolist(), b=p2.b, val_acc=acc(p2, Xs[va][:, pair], y_bin[va]),
                      avg_w=p2a.w_avg.tolist(), avg_b=float(p2a.b_avg),
                      avg_val_acc=acc(p2a, Xs[va][:, pair], y_bin[va])),
        log=[dict(i=e["i"], f=e["f"].round(3).tolist(), y=e["y"], z=round(e["z"], 3),
                  w_before=e["w_before"].round(3).tolist(), b_before=e["b_before"],
                  w_after=e["w_after"].round(3).tolist(), b_after=e["b_after"]) for e in p2.log],
        raw_example=[{k: rows[tr[e["i"]]][k] for k in ["congested_cells", "package_kg", "on_time"]}
                     for e in p2.log],
        scaler_mu=sc.mu[pair].round(3).tolist(), scaler_sd=sc.sd[pair].round(3).tolist(),
        full=dict(w=p8.w.round(3).tolist(), b=p8.b, history=p8.history,
                  val_acc=acc(p8, Xs[va], y_bin[va]), test_acc=acc(p8, Xs[te], y_bin[te]),
                  avg_w=p8a.w_avg.round(3).tolist(), avg_b=float(p8a.b_avg), avg_history=p8a.history,
                  avg_val_acc=acc(p8a, Xs[va], y_bin[va]), avg_test_acc=acc(p8a, Xs[te], y_bin[te]),
                  test_report=classification_report((y_bin[te] == 1).astype(int),
                                                     (p8a.predict(Xs[te]) == 1).astype(int), 2)))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    F = Xs[tr][:, pair]
    sel = np.random.default_rng(0).choice(len(F), 700, replace=False)
    jit = np.random.default_rng(1).normal(0, 0.04, (700, 2))
    for lab, c, name in [(1, PALETTE["teal"], "on time (+1)"), (-1, PALETTE["red"], "late (-1)")]:
        m = y_bin[tr][sel] == lab
        ax.scatter(F[sel][m, 0] + jit[m, 0], F[sel][m, 1] + jit[m, 1], s=10, alpha=0.5, color=c, label=name)
    xx = np.linspace(F[:, 0].min(), F[:, 0].max(), 50)
    for w, b_, c, lab in [(p2.w, p2.b, PALETTE["navy"], "perceptron (last w)"),
                          (p2a.w_avg, p2a.b_avg, PALETTE["orange"], "averaged perceptron")]:
        if abs(w[1]) > 1e-9:
            ax.plot(xx, -(w[0] * xx + b_) / w[1], color=c, lw=2.2, label=lab)
    ax.set_ylim(F[:, 1].min() - 0.3, F[:, 1].max() + 0.3)
    ax.set_xlabel("congested cells on route (standardised)")
    ax.set_ylabel("package weight (standardised)")
    ax.set_title("2-feature perceptron: decision boundary w.f + b = 0")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4)
    ax = axes[1]
    ax.plot([h[0] for h in p8.history], [h[1] for h in p8.history], marker="o", color=PALETTE["navy"],
            label="mistakes (updates) per epoch")
    ax.set_xlabel("epoch")
    ax.set_ylabel("number of weight updates")
    ax2 = ax.twinx()
    ax2.plot([h[0] for h in p8.history], [h[2] for h in p8.history], color=PALETTE["orange"], ls="--",
             label="train accuracy (last w)")
    ax2.plot([h[0] for h in p8a.history], [h[2] for h in p8a.history], color=PALETTE["teal"],
             label="train accuracy (averaged)")
    ax2.set_ylabel("accuracy")
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    ax.set_title("8-feature perceptron: never reaches 0 mistakes (data not separable)")
    fig.tight_layout()
    fig.savefig(f"{FIG}/13_perceptron.png")
    plt.close(fig)

    # ------------------------------------------------------------ GRADIENT DESCENT
    w_cf, b_cf = closed_form(Xs[tr], y_time[tr])
    eig = np.linalg.eigvalsh(2 * Xs[tr].T @ Xs[tr] / len(tr))
    lrs = [0.001, 0.01, 0.1, 0.5, 0.6]
    gd = {}
    for lr in lrs:
        m = LinearRegressionGD(8, lr=lr).fit(Xs[tr], y_time[tr], epochs=100, X_val=Xs[va], y_val=y_time[va])
        gd[lr] = m
    best = gd[0.1]
    sgd = LinearRegressionGD(8, lr=0.01, seed=0).fit(Xs[tr], y_time[tr], epochs=100, batch_size=32,
                                                    X_val=Xs[va], y_val=y_time[va])
    out["gd"] = dict(
        closed_form=dict(w=w_cf.round(3).tolist(), b=float(b_cf), val_mse=mse(Xs[va] @ w_cf + b_cf, y_time[va])),
        lr_critical=float(2 / eig.max()), lambda_max=float(eig.max()),
        runs={str(lr): dict(final_train=float(gd[lr].history["train"][-1]),
                             epochs_run=len(gd[lr].history["train"]) - 1,
                             first=[float(v) for v in gd[lr].history["train"][:6]])
              for lr in lrs},
        best=dict(lr=0.1, w=best.w.round(3).tolist(), b=float(best.b),
                  train_mse=float(best.history["train"][-1]), val_mse=float(best.history["val"][-1]),
                  test_mse=mse(best.predict(Xs[te]), y_time[te]),
                  test_mae=float(np.mean(np.abs(best.predict(Xs[te]) - y_time[te]))),
                  test_r2=float(1 - np.sum((best.predict(Xs[te]) - y_time[te]) ** 2)
                                / np.sum((y_time[te] - y_time[te].mean()) ** 2))),
        sgd=dict(lr=0.01, batch=32, train_mse=float(sgd.history["train"][-1]),
                 curve=[float(v) for v in sgd.history["train"][:11]]),
        initial_loss=float(gd[0.1].history["train"][0]))
    # one GD step by hand on 3 examples (report)
    Xh = Xs[tr][:3, :2]
    yh = y_time[tr][:3]
    err = (Xh @ np.zeros(2) + 0) - yh
    gw = (2 / 3) * Xh.T @ err
    gb = (2 / 3) * err.sum()
    out["gd"]["hand_step"] = dict(X=Xh.round(3).tolist(), y=yh.tolist(), grad_w=gw.round(3).tolist(),
                                  grad_b=round(float(gb), 3), lr=0.1,
                                  w_new=(-0.1 * gw).round(3).tolist(), b_new=round(float(-0.1 * gb), 3),
                                  loss_before=float(np.mean(err ** 2)))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    cols = [PALETTE["grey"], PALETTE["sky"], PALETTE["teal"], PALETTE["gold"], PALETTE["red"]]
    for lr, c in zip(lrs, cols):
        h = gd[lr].history["train"]
        axes[0].plot(range(len(h)), h, color=c, lw=2, label=f"eta = {lr}")
    axes[0].set_yscale("log")
    axes[0].set_ylim(5, 1e5)
    axes[0].axhline(mse(Xs[tr] @ w_cf + b_cf, y_time[tr]), ls=":", color="#333", lw=1, label="minimum (normal eq.)")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("training MSE (log scale)")
    axes[0].set_title("Effect of the learning rate")
    axes[0].legend(fontsize=8)
    axes[1].plot(best.history["train"], color=PALETTE["teal"], lw=2, label="training loss")
    axes[1].plot(best.history["val"], color=PALETTE["orange"], lw=2, ls="--", label="validation loss")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("MSE (min^2)")
    axes[1].set_title("Loss curve, eta = 0.1 (batch GD)")
    axes[1].legend()
    axes[1].set_ylim(0, 60)
    axes[2].plot(gd[0.01].history["train"], color=PALETTE["sky"], lw=2, label="batch GD, eta=0.01 (1 update/epoch)")
    axes[2].plot(sgd.history["train"], color=PALETTE["purple"], lw=2,
                 label=f"mini-batch SGD, eta=0.01 ({int(np.ceil(len(tr) / 32))} updates/epoch)")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("epoch")
    axes[2].set_title("Batch vs mini-batch gradient descent")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/14_gradient_descent.png")
    plt.close(fig)

    pred = best.predict(Xs[te])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(y_time[te], pred, s=8, alpha=0.5, color=PALETTE["teal"])
    lim = [0, y_time.max()]
    axes[0].plot(lim, lim, color=PALETTE["red"], lw=1)
    axes[0].set_xlabel("true delivery time (min)")
    axes[0].set_ylabel("predicted (min)")
    axes[0].set_title(f"Test set: R^2 = {out['gd']['best']['test_r2']:.3f}")
    order = np.argsort(np.abs(best.w))[::-1]
    axes[1].barh([FEATURES[i] for i in order][::-1], best.w[order][::-1],
                 color=[PALETTE["teal"] if v > 0 else PALETTE["red"] for v in best.w[order][::-1]])
    axes[1].set_title("Learned weights (minutes per 1 std of feature)")
    fig.tight_layout()
    fig.savefig(f"{FIG}/15_gd_predictions.png")
    plt.close(fig)

    # ------------------------------------------------------------ NEURAL NETWORK
    # hand-worked forward + backward pass on a tiny 2-2-1 sigmoid net (for the report)
    f = np.array([1.0, 0.5])
    W1 = np.array([[0.4, -0.3], [0.2, 0.6]])
    b1 = np.array([0.0, 0.1])
    W2 = np.array([0.7, -0.5])
    b2 = 0.05
    y_t = 1.0
    z1 = f @ W1 + b1
    a1 = sigmoid(z1)
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)
    L = 0.5 * (a2 - y_t) ** 2
    d2 = (a2 - y_t) * a2 * (1 - a2)
    dW2 = d2 * a1
    d1 = d2 * W2 * a1 * (1 - a1)
    dW1 = np.outer(f, d1)
    out["hand_backprop"] = dict(f=f.tolist(), W1=W1.tolist(), b1=b1.tolist(), W2=W2.tolist(), b2=b2,
                                y=y_t, z1=z1.round(4).tolist(), a1=a1.round(4).tolist(),
                                z2=round(float(z2), 4), a2=round(float(a2), 4), L=round(float(L), 5),
                                delta2=round(float(d2), 5), dW2=dW2.round(5).tolist(),
                                delta1=d1.round(5).tolist(), dW1=dW1.round(5).tolist(),
                                W2_new=(W2 - 1.0 * dW2).round(4).tolist(),
                                W1_new=(W1 - 1.0 * dW1).round(4).tolist(), lr=1.0,
                                a2_after=round(float(sigmoid(sigmoid(f @ (W1 - dW1) + b1 - d1) @ (W2 - dW2) + b2 - d2)), 4))

    t0 = time.perf_counter()
    net = MLP([8, 16, 8, 3], "relu", lr=0.05, seed=0)
    out["gradient_check_rel_error"] = gradient_check(MLP([8, 16, 8, 3], "relu", l2=0.01, seed=3),
                                                     Xs[tr][:64], y_cls[tr][:64])
    net.fit(Xs[tr], y_cls[tr], epochs=200, batch_size=32, X_val=Xs[va], y_val=y_cls[va], keep_best=True)
    nn_time = time.perf_counter() - t0
    soft = MLP([8, 3], "relu", lr=0.05, seed=0).fit(Xs[tr], y_cls[tr], epochs=200, batch_size=32,
                                                   X_val=Xs[va], y_val=y_cls[va], keep_best=True)
    acts = {}
    for a in ["relu", "tanh", "sigmoid"]:
        acts[a] = MLP([8, 16, 8, 3], a, lr=0.05, seed=0).fit(Xs[tr], y_cls[tr], epochs=200, batch_size=32,
                                                           X_val=Xs[va], y_val=y_cls[va])
    rep_nn = classification_report(y_cls[te], net.predict(Xs[te]), 3)
    rep_soft = classification_report(y_cls[te], soft.predict(Xs[te]), 3)
    # PyTorch replica of the same network (same architecture, same optimiser) - cross-check
    import torch
    from torch import nn
    torch.manual_seed(0)
    tnet = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU(), nn.Linear(8, 3))
    opt = torch.optim.SGD(tnet.parameters(), lr=0.05)
    lossf = nn.CrossEntropyLoss()
    Xt, yt_ = torch.tensor(Xs[tr], dtype=torch.float32), torch.tensor(y_cls[tr], dtype=torch.long)
    g = torch.Generator().manual_seed(0)
    best_t = (9e9, None)
    for ep in range(200):
        perm = torch.randperm(len(yt_), generator=g)
        for s in range(0, len(yt_), 32):
            idx = perm[s:s + 32]
            opt.zero_grad()
            loss = lossf(tnet(Xt[idx]), yt_[idx])
            loss.backward()
            opt.step()
        with torch.no_grad():
            vl = lossf(tnet(torch.tensor(Xs[va], dtype=torch.float32)), torch.tensor(y_cls[va], dtype=torch.long)).item()
        if vl < best_t[0]:
            best_t = (vl, {k: v.clone() for k, v in tnet.state_dict().items()})
    tnet.load_state_dict(best_t[1])
    with torch.no_grad():
        torch_pred = tnet(torch.tensor(Xs[te], dtype=torch.float32)).argmax(1).numpy()
    out["nn"] = dict(architecture="8 -> 16 (ReLU) -> 8 (ReLU) -> 3 (Softmax)",
                     n_params=int(sum(W.size + b.size for W, b in zip(net.W, net.b))),
                     best_epoch=net.history["best_epoch"], train_seconds=nn_time,
                     test=rep_nn, softmax_regression_test=rep_soft,
                     pytorch_replica_test_acc=float((torch_pred == y_cls[te]).mean()),
                     activations={a: dict(final_val_acc=m.history["val_acc"][-1],
                                          best_val_acc=max(m.history["val_acc"]),
                                          min_val_loss=min(m.history["val_loss"]),
                                          final_val_loss=m.history["val_loss"][-1])
                                  for a, m in acts.items()},
                     val_acc=float((net.predict(Xs[va]) == y_cls[va]).mean()),
                     train_acc=float((net.predict(Xs[tr]) == y_cls[tr]).mean()))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.1))
    h = net.history
    axes[0].plot(h["train_loss"], color=PALETTE["teal"], lw=2, label="training")
    axes[0].plot(h["val_loss"], color=PALETTE["orange"], lw=2, ls="--", label="validation")
    axes[0].axvline(h["best_epoch"], color="#333", ls=":", lw=1, label=f"best epoch ({h['best_epoch']})")
    axes[0].set_title("Cross-entropy loss (8-16-8-3, ReLU)")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[1].plot(h["train_acc"], color=PALETTE["teal"], lw=2, label="training")
    axes[1].plot(h["val_acc"], color=PALETTE["orange"], lw=2, ls="--", label="validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    for a, c in zip(["relu", "tanh", "sigmoid"], [PALETTE["teal"], PALETTE["purple"], PALETTE["gold"]]):
        axes[2].plot(acts[a].history["val_loss"], color=c, lw=2, label=a)
    axes[2].set_title("Validation loss by hidden activation")
    axes[2].set_xlabel("epoch")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(f"{FIG}/17_nn_training.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    plot_confusion(axes[0], rep_soft["confusion"], STATUS_NAMES,
                   f"Softmax regression (no hidden layer)\naccuracy {rep_soft['accuracy']:.3f}")
    plot_confusion(axes[1], rep_nn["confusion"], STATUS_NAMES,
                   f"Neural network 8-16-8-3\naccuracy {rep_nn['accuracy']:.3f}")
    fig.tight_layout()
    fig.savefig(f"{FIG}/18_nn_confusion.png")
    plt.close(fig)

    # ------------------------------------------------------------ REGULARIZATION
    small = tr[:200]
    configs = [("No regularization", 0, 0), ("L2 (lambda=0.03)", 0, 0.03), ("L1 (lambda=0.003)", 0.003, 0)]
    regs = {}
    for name, l1, l2 in configs:
        m = MLP([8, 128, 128, 3], "relu", lr=0.05, l1=l1, l2=l2, seed=0).fit(
            Xs[small], y_cls[small], epochs=400, batch_size=32, X_val=Xs[va], y_val=y_cls[va])
        regs[name] = m
    sweep_l = [0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
    sweep = []
    for lam in sweep_l:
        m = MLP([8, 128, 128, 3], "relu", lr=0.05, l2=lam, seed=0).fit(
            Xs[small], y_cls[small], epochs=400, batch_size=32)
        sweep.append(dict(lam=lam, train_acc=float((m.predict(Xs[small]) == y_cls[small]).mean()),
                          val_acc=float((m.predict(Xs[va]) == y_cls[va]).mean()),
                          train_loss=m.loss(Xs[small], y_cls[small]), val_loss=m.loss(Xs[va], y_cls[va])))
    out["regularization"] = dict(
        setup="200 training missions, network 8-128-128-3 (17,795 parameters), 400 epochs, lr 0.05",
        results={n: dict(train_acc=float((m.predict(Xs[small]) == y_cls[small]).mean()),
                         val_acc=float((m.predict(Xs[va]) == y_cls[va]).mean()),
                         test_acc=float((m.predict(Xs[te]) == y_cls[te]).mean()),
                         train_loss=m.history["train_loss"][-1], val_loss=m.history["val_loss"][-1],
                         min_val_loss=min(m.history["val_loss"]),
                         epoch_min_val=int(np.argmin(m.history["val_loss"]) + 1),
                         near_zero_weights=float(np.mean(np.concatenate([np.abs(W).ravel() for W in m.W]) < 1e-3)),
                         weight_l2_norm=float(np.sqrt(sum((W ** 2).sum() for W in m.W))))
                 for n, m in regs.items()},
        sweep=sweep)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for (n, m), c in zip(regs.items(), [PALETTE["red"], PALETTE["teal"], PALETTE["purple"]]):
        axes[0].plot(m.history["train_loss"], color=c, lw=1.8, label=f"{n} - train")
        axes[0].plot(m.history["val_loss"], color=c, lw=1.8, ls="--", label=f"{n} - validation")
    axes[0].set_ylim(0, 2)
    axes[0].set_xlabel("epoch")
    axes[0].set_title("Train (solid) vs validation (dashed) loss")
    axes[0].legend(fontsize=7)
    lam_lab = [str(l) for l in sweep_l]
    axes[1].plot(lam_lab, [s["train_acc"] for s in sweep], marker="o", color=PALETTE["teal"], lw=2, label="training accuracy")
    axes[1].plot(lam_lab, [s["val_acc"] for s in sweep], marker="s", color=PALETTE["orange"], lw=2, label="validation accuracy")
    axes[1].set_xlabel("L2 strength lambda")
    axes[1].set_title("Overfitting (left) -> good fit -> underfitting (right)")
    axes[1].legend()
    ibest = int(np.argmax([s["val_acc"] for s in sweep]))
    axes[1].annotate("best generalisation", (ibest, sweep[ibest]["val_acc"]), xytext=(ibest - 2.5, 0.55),
                     arrowprops=dict(arrowstyle="->"))
    for (n, m), c in zip(regs.items(), [PALETTE["red"], PALETTE["teal"], PALETTE["purple"]]):
        w = np.concatenate([W.ravel() for W in m.W[1:2]])
        axes[2].hist(w, bins=80, range=(-0.6, 0.6), histtype="step", lw=1.8, color=c, label=n)
    axes[2].set_yscale("log")
    axes[2].set_xlabel("weight value (hidden layer 2)")
    axes[2].set_title("Weight distribution: L2 shrinks, L1 zeros out")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/19_regularization.png")
    plt.close(fig)

    json.dump(out, open(f"{RES}/ml_results.json", "w"), indent=1, default=float)
    return out


if __name__ == "__main__":
    o = main()
    for k in ["perceptron", "gd", "nn", "regularization", "hand_backprop"]:
        v = dict(o[k])
        if k == "perceptron":
            v["full"] = {kk: vv for kk, vv in v["full"].items() if "history" not in kk}
        print(k, json.dumps(v, indent=0, default=float)[:2500])
    print("gradcheck", o["gradient_check_rel_error"])
