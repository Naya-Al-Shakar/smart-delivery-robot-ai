# Smart Delivery Robot AI

**How should a sidewalk delivery robot get a parcel to the right door, cheaply, safely and on time?**

An end-to-end AI system for a last-mile delivery robot, built in Python. It plans routes through a city, decides how to act around a rival robot and pedestrians, predicts whether a delivery will be late, and reads the apartment number on the door. Search, the perceptron, gradient descent and neural networks are coded from scratch in NumPy; the CNN uses PyTorch.

![System architecture](figures/00_system_architecture.png)

## Key results

| Task | Best method | Result |
|---|---|---|
| Route planning | A* (Manhattan heuristic) | Cheapest route on **100% of 60 random cities**, with 3.7x less work than UCS |
| Several parcels | A* (MST heuristic) | Optimal tour, 270 states expanded vs 829 for UCS |
| Against a rival robot | Alpha-Beta | Delivered every time; **84% fewer nodes** than Minimax at depth 8, same decisions |
| Among pedestrians | Expectimax | Delivered in 98.7% of games (Minimax: 38%) |
| On time or late? | Averaged perceptron | 86.2% accuracy (baseline 55.1%) |
| Delivery time | Linear regression by gradient descent | Mean error 2.55 min, R^2 = 0.868 |
| Delay class | Neural network 8-16-8-3 | **80.9% accuracy** (linear model 75.1%) |
| Overfitting | L2 regularization | Test accuracy 71.1% to 78.0% |
| Door digits | CNN (PyTorch) | **97.0% accuracy** with fewer weights than a plain network |

![Search paths](figures/02_search_paths.png)

## Project contents
| Deliverable | File |
|---|---|
| Technical report (Word) | `report/Smart_Delivery_Robot_Report.docx` |
| Explained, executed notebook | `Smart_Delivery_Robot.ipynb` |
| Python source code | `src/` |
| Interactive demo: play against the robot, compare the search algorithms | `src/play.py` (see below) |
| Dataset + data dictionary | `data/` |
| Figures (25) and numeric results | `figures/`, `results/` |
| Saved trained models (perceptron, GD, neural nets, CNN) | `models/` (see `models/README.md`) |

## Run
```
pip install -r requirements.txt
cd src
python run_all.py          # about 1-2 minutes; regenerates figures/, results/ and models/
```
or open the notebook from this folder and "Run all".

PyTorch results (the CNN and the PyTorch cross-check of the network) can differ slightly from one computer to another; the NumPy results are exactly reproducible.

## Play with the robot
```
cd src
python play.py                  # you are the rival O: block the robot R before it reaches the door G
python play.py --ai expectimax  # the robot assumes you move at random (watch it walk into you)
python play.py --depth 6        # Alpha-Beta at depth 6: the horizon effect, the robot hesitates
python play.py route            # BFS, DFS, UCS and A* side by side on the city map
python play.py route --random 7 # same on a random 20 x 20 city
```
Keys in race mode: `w` up, `a` left, `s` down, `d` right, `x` stay, `q` quit (then Enter). Before each move the robot prints the value its search gave to each of its moves. Alpha-Beta searches 12 plies by default (under 0.25 s per move); Minimax and Expectimax, which do not prune, search 6. See report Section 5.2.

## Map of the assignment
| Assignment section | Report section | Code |
|---|---|---|
| A Problem formulation | 1, 2.1 | - |
| B Agent & PEAS | 2.2 | `grid_world.py` |
| C Search (BFS, DFS, UCS, A*) | 2.3, 3.1, 5.1 | `search.py`, `run_search.py`, `play.py route` |
| D Minimax, Alpha-Beta (+ Expectimax) | 3.2, 5.2 | `adversarial.py`, `run_adversarial.py`, `play.py` |
| E Perceptron | 3.3, 4.1, 5.3 | `dataset.py`, `perceptron.py` |
| F Gradient descent | 3.4, 5.3 | `gradient_descent.py` |
| G Neural network, backprop | 3.5, 5.4 | `neural_net.py` |
| H CNN | 3.6, 5.4 | `cnn.py`, `run_cnn.py` |
| I Regularization | 3.7, 5.5 | `neural_net.py`, `run_ml.py` |
| Results and interpretation | 5.6, 6 | `results/` |

## Tools

Python · NumPy · PyTorch · scikit-learn · Matplotlib

---
*Naya Al Shakar · Artificial Intelligence final project · BSc Mathematics, Data Science track, Saint Joseph University of Beirut (USJ) · Dec 2026*
