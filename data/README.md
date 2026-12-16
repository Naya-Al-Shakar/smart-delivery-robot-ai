# Dataset: Delivery Missions (simulated)

`delivery_missions.csv`: 3,000 delivery missions collected with the project's own simulator (`src/dataset.py`, seed 42).
For each mission the route is planned with A* on one of 25 random 24x24 cities, the conditions are drawn at random,
and the real travel time is simulated with a physical model (see Section 4.1 of the report). Re-create it with
`python -c "from dataset import build_dataset; build_dataset(path='../data/delivery_missions.csv')"` from `src/`.

| Column | Type | Meaning |
|---|---|---|
| mission_id, map_id | int | identifiers |
| distance_cells | int | route length found by A* (1 cell = 50 m) |
| congested_cells | int | congested cells on the route |
| n_turns | int | changes of direction on the route |
| package_kg | float | parcel weight |
| battery_pct | float | battery at departure (%) |
| rain_mm_h | float | rain intensity |
| crowd_density | float | pedestrian density 0-1 |
| hour | int | hour of the day (7-22) |
| promised_min | float | time promised to the customer = 0.6 x distance + 4 |
| delivery_time_min | float | simulated real delivery time (regression target) |
| delay_min | float | delivery_time - promised |
| on_time | +1 / -1 | perceptron target |
| status | 0/1/2 | on time / late (<= 5 min) / very late (> 5 min), neural-network target |

The CNN part uses the UCI "Optical Recognition of Handwritten Digits" dataset (1,797 images, 8x8),
loaded with `sklearn.datasets.load_digits()` (source: https://archive.ics.uci.edu/dataset/80).
