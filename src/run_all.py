"""Run the WHOLE project end to end: dataset -> search -> games -> ML -> CNN.
Usage:  cd src && python run_all.py      (about 1-2 minutes on a laptop CPU)
Figures go to ../figures, numeric results (JSON) to ../results, data to ../data,
trained models to ../models."""
import os
import time

import diagrams
import run_search
import run_adversarial
import run_ml
import run_cnn
import save_models
from dataset import build_dataset

if __name__ == "__main__":
    t0 = time.time()
    os.makedirs("../data", exist_ok=True)
    if not os.path.exists("../data/delivery_missions.csv"):
        print("[1/7] Collecting the dataset (3,000 simulated missions)...")
        build_dataset(n=3000, path="../data/delivery_missions.csv")
    print("[2/7] Diagrams...")
    diagrams.main()
    print("[3/7] Search algorithms (BFS, DFS, UCS, A*, multi-delivery)...")
    run_search.main()
    print("[4/7] Adversarial search (Minimax, Alpha-Beta, Expectimax)...")
    run_adversarial.main()
    print("[5/7] Perceptron, Gradient Descent, Neural Network, Regularization...")
    run_ml.main()
    print("[6/7] CNN door-number reader...")
    run_cnn.main()
    print("[7/7] Saving the final trained models to ../models ...")
    save_models.main()
    print(f"Done in {time.time() - t0:.0f} s. See ../figures and ../results.")
