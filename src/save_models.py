"""
save_models.py - Train the FINAL models once and save them in ../models/ so they
can be reused without retraining (e.g. during the oral demo).

Saved files
    standardizer.npz          mean / std of the 8 features (fitted on the training set)
    perceptron_averaged.npz   averaged perceptron: on time (+1) vs late (-1)
    linear_regression_gd.npz  linear model trained by gradient descent (delivery time, min)
    delivery_nn.npz           NumPy neural network 8-16-8-3 (on time / late / very late)
    delivery_nn_l2_small.npz  8-128-128-3 trained on 200 missions with L2 (lambda = 0.03)
    door_cnn.pt               PyTorch CNN that reads door numbers (state_dict)
    pixel_mlp.pt              PyTorch fully-connected baseline for door numbers (state_dict)
    models_info.json          hyper-parameters and test scores of every saved model

Usage:  cd src && python save_models.py          (about 20 s)
        then see load_models() / demo() below for how to reuse them.
"""
import json
import os

import numpy as np
import torch

from dataset import load_csv, to_arrays, split, Standardizer, FEATURES, STATUS_NAMES
from perceptron import Perceptron
from gradient_descent import LinearRegressionGD
from neural_net import MLP
from cnn import DoorNumberCNN, PixelMLP, load_door_digits, train

MOD = os.environ.get("MODEL_DIR", "../models")
DATA = os.environ.get("DATA_DIR", "../data")


def save_mlp(net, path):
    """Store every weight matrix W0, W1, ... and bias b0, b1, ... plus the settings."""
    arrays = {f"W{l}": W for l, W in enumerate(net.W)}
    arrays.update({f"b{l}": b for l, b in enumerate(net.b)})
    np.savez(path, activation=net.activation, sizes=np.array([net.W[0].shape[0]] + [W.shape[1] for W in net.W]),
             **arrays)


def load_mlp(path):
    d = np.load(path)
    sizes = d["sizes"].tolist()
    net = MLP(sizes, str(d["activation"]))
    net.W = [d[f"W{l}"] for l in range(len(sizes) - 1)]
    net.b = [d[f"b{l}"] for l in range(len(sizes) - 1)]
    return net


def main():
    os.makedirs(MOD, exist_ok=True)
    info = {}
    rows = load_csv(f"{DATA}/delivery_missions.csv")
    X, y_time, y_bin, y_cls = to_arrays(rows)
    tr, va, te = split(len(X))
    sc = Standardizer().fit(X[tr])
    Xs = sc.transform(X)
    np.savez(f"{MOD}/standardizer.npz", mean=sc.mu, std=sc.sd, features=np.array(FEATURES))

    # averaged perceptron
    p = Perceptron(8, alpha=1.0, averaged=True, seed=0).fit(Xs[tr], y_bin[tr], epochs=30)
    np.savez(f"{MOD}/perceptron_averaged.npz", w=p.w_avg, b=p.b_avg)
    info["perceptron_averaged"] = dict(task="on time (+1) vs late (-1)", epochs=30, alpha=1.0,
                                       test_accuracy=float((p.predict(Xs[te]) == y_bin[te]).mean()))

    # linear regression by gradient descent
    g = LinearRegressionGD(8, lr=0.1).fit(Xs[tr], y_time[tr], epochs=100)
    np.savez(f"{MOD}/linear_regression_gd.npz", w=g.w, b=g.b)
    info["linear_regression_gd"] = dict(task="delivery time (minutes)", lr=0.1, epochs=100,
                                        test_mae_min=float(np.mean(np.abs(g.predict(Xs[te]) - y_time[te]))))

    # neural network 8-16-8-3
    net = MLP([8, 16, 8, 3], "relu", lr=0.05, seed=0).fit(Xs[tr], y_cls[tr], epochs=200, batch_size=32,
                                                         X_val=Xs[va], y_val=y_cls[va], keep_best=True)
    save_mlp(net, f"{MOD}/delivery_nn.npz")
    info["delivery_nn"] = dict(task="status: " + " / ".join(STATUS_NAMES), architecture="8-16-8-3 ReLU/Softmax",
                               lr=0.05, batch=32, epochs=200, best_epoch=net.history["best_epoch"],
                               test_accuracy=float((net.predict(Xs[te]) == y_cls[te]).mean()))

    # regularized big network (the L2 model of the regularization experiment)
    small = tr[:200]
    big = MLP([8, 128, 128, 3], "relu", lr=0.05, l2=0.03, seed=0).fit(Xs[small], y_cls[small], epochs=400, batch_size=32)
    save_mlp(big, f"{MOD}/delivery_nn_l2_small.npz")
    info["delivery_nn_l2_small"] = dict(task="status, trained on 200 missions", architecture="8-128-128-3",
                                        l2=0.03, epochs=400,
                                        test_accuracy=float((big.predict(Xs[te]) == y_cls[te]).mean()))

    # CNN and pixel MLP (PyTorch)
    torch.manual_seed(0)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = load_door_digits()
    cnn = DoorNumberCNN()
    train(cnn, (Xtr, ytr), (Xva, yva), epochs=40)
    torch.save(cnn.state_dict(), f"{MOD}/door_cnn.pt")
    torch.manual_seed(0)
    mlp = PixelMLP()
    train(mlp, (Xtr, ytr), (Xva, yva), epochs=40)
    torch.save(mlp.state_dict(), f"{MOD}/pixel_mlp.pt")
    cnn.eval()
    mlp.eval()
    with torch.no_grad():
        info["door_cnn"] = dict(task="door digit 0-9", optimiser="Adam lr 0.01", epochs=40,
                                test_accuracy=float((cnn(Xte).argmax(1) == yte).float().mean()))
        info["pixel_mlp"] = dict(task="door digit 0-9 (baseline)", optimiser="Adam lr 0.01", epochs=40,
                                 test_accuracy=float((mlp(Xte).argmax(1) == yte).float().mean()))
    json.dump(info, open(f"{MOD}/models_info.json", "w"), indent=1)
    return info


def load_models():
    """Load every saved model. Returns a dictionary of ready-to-use objects."""
    sc = np.load(f"{MOD}/standardizer.npz")
    per = np.load(f"{MOD}/perceptron_averaged.npz")
    lin = np.load(f"{MOD}/linear_regression_gd.npz")
    cnn = DoorNumberCNN()
    cnn.load_state_dict(torch.load(f"{MOD}/door_cnn.pt"))
    cnn.eval()
    return dict(mean=sc["mean"], std=sc["std"], perc_w=per["w"], perc_b=float(per["b"]),
                lin_w=lin["w"], lin_b=float(lin["b"]), nn=load_mlp(f"{MOD}/delivery_nn.npz"), cnn=cnn)


def demo():
    """Predict one new mission with the saved models (no training)."""
    m = load_models()
    # distance, congested, turns, kg, battery %, rain mm/h, crowd, hour
    mission = np.array([[30, 2, 12, 8.0, 25.0, 5.0, 0.6, 18]])
    f = (mission - m["mean"]) / m["std"]                    # same standardisation as in training
    on_time = "on time" if (f @ m["perc_w"] + m["perc_b"])[0] >= 0 else "late"
    minutes = float((f @ m["lin_w"] + m["lin_b"])[0])
    probs = m["nn"].predict_proba(f)[0]
    print(f"perceptron: {on_time} | GD regression: {minutes:.1f} min | neural net: "
          + ", ".join(f"{n} {p:.2f}" for n, p in zip(STATUS_NAMES, probs)))


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
    demo()
