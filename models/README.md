# Saved trained models

Created by `src/save_models.py` (also step 7 of `src/run_all.py`). All seeds are fixed, so re-running it gives the same models.

| File | Format | Model | Test score |
|---|---|---|---|
| standardizer.npz | NumPy | mean and std of the 8 features (training set) | - |
| perceptron_averaged.npz | NumPy (w, b) | averaged perceptron, on time vs late | 86.2 % accuracy |
| linear_regression_gd.npz | NumPy (w, b) | linear regression by gradient descent, delivery time | MAE 2.55 min |
| delivery_nn.npz | NumPy (W0..W2, b0..b2, sizes, activation) | neural network 8-16-8-3 | 80.9 % accuracy |
| delivery_nn_l2_small.npz | NumPy | 8-128-128-3, 200 missions, L2 = 0.03 | 78.0 % accuracy |
| door_cnn.pt | PyTorch state_dict | door-number CNN | 97.8 % accuracy (separate run, see note) |
| pixel_mlp.pt | PyTorch state_dict | fully-connected baseline | 98.1 % accuracy |
| models_info.json | JSON | hyper-parameters and test scores | |

**About the two CNN scores.** The report, the notebook and `results/cnn_results.json` give the CNN 97.0 % (262 of 270 test images): that is the run made by `run_cnn.py`. The saved `door_cnn.pt` was trained in a separate run by `save_models.py`, with exactly the same settings and seed, and scores 97.8 % (264 of 270). The difference (2 images) comes from PyTorch training not being bit-for-bit reproducible across runs and computers; the NumPy models are exactly reproducible and match the report. The plain network scores 98.1 % in both runs.

Reuse without retraining (from `src/`):
```
import save_models
m = save_models.load_models()   # dictionary of ready-to-use models
save_models.demo()              # predicts one new mission
```
