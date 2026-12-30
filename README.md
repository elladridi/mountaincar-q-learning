# MountainCar Q-Learning

A tabular Q-learning agent for Gymnasium's `MountainCar-v0` environment. The experiment studies how state discretization and the discount factor affect success and episode length.

## Results from the original notebook

Each trained configuration was evaluated on 100 test starts for each of three training seeds. Higher return is better. Each environment step gives a reward of −1.

| Policy | Position × velocity bins | Discount γ | Mean steps | Success rate |
|---|---:|---:|---:|---:|
| Uniform random | — | — | 200.00 | 0% |
| Reference | 12 × 12 | 0.99 | 152.61 | 100% |
| Finer grid | 20 × 20 | 0.99 | 151.05 | 100% |
| Lower discount | 12 × 12 | 0.55 | 165.11 | 91% |

The finer grid saved 1.56 steps on average. Results varied across seeds, and neither grid reached the reference paper's −110 mean-return benchmark. These runs do not establish convergence.

## Repository guide

- `MountainCar_Q_Learning.ipynb` — original notebook with explanations, plots, and saved results.
- `mountaincar.py` — command-line training and evaluation runner.
- `test_mountaincar.py` — checks for discretization, Q-updates, and a short training run.
- `MountainCar_Report.pdf` — original academic report.

## Run the command-line experiment

Use Python 3.11 or 3.12 in a virtual environment.

```bash
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS/Linux. Then install and test.

```bash
python -m pip install -r requirements.txt
python -m unittest discover
```

For a quick smoke run:

```bash
python mountaincar.py --episodes 20 --checkpoint 10 --seeds 202 --test-episodes 5 --output results-smoke
```

For the full training budget:

```bash
python mountaincar.py --output results
```

The default run trains three configurations with three seeds for 6,000 episodes each. It may take a while. The runner saves selected Q-tables, training history, per-run metrics, test episodes, and settings in the output directory. The notebook also evaluates a random baseline and generates a replay.

## Run the notebook

```bash
python -m pip install -r requirements-notebook.txt
python -m jupyterlab
```

Open `MountainCar_Q_Learning.ipynb` and run the cells in order. The notebook records package versions and exports `MountainCar_results.zip`. Its installation cell pins Gymnasium 1.4.0. The saved notebook results used NumPy 2.4.6 and pandas 2.2.3. The command-line runner uses the same experiment design with its own output format.

## Method

The agent bins continuous position and velocity into a two-dimensional grid and stores one value per action in a Q-table. Training uses epsilon-greedy exploration and decaying learning and exploration rates. Every 1,000 episodes, a greedy policy is evaluated on 25 validation starts. The best checkpoint is tested on 100 separate starts. Time-limit truncations bootstrap the next-state value, while terminal goals do not.

## References

- Chavali et al. (2022), [Modelling a Reinforcement Learning Agent For Mountain Car Problem Using Q-Learning With Tabular Discretization](https://doi.org/10.1109/MysuruCon55714.2022.9972352).
- Farama Foundation, [MountainCar documentation](https://gymnasium.farama.org/environments/classic_control/mountain_car/).

## Academic team

4DAS 1 — Souhaib Bouallegui, Youssef Kaddech, Abubaker Almokhtar, Aymen Alnsiri, Ella Dridi, and Jed Chihi.

