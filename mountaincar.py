"""Train and evaluate tabular Q-learning on Gymnasium MountainCar-v0.

Run `python mountaincar.py --help` for experiment options. Selected policies,
training histories, test metrics, and settings are saved to the output folder.
"""

import argparse
import csv
import json
from pathlib import Path

import gymnasium as gym
import numpy as np


CONFIGS = {"reference": (12, 0.99), "finer": (20, 0.99), "lower_discount": (12, 0.55)}


class Encoder:
    """Map continuous position and velocity to indices in a square Q-table."""

    def __init__(self, bins, low, high):
        if bins < 2:
            raise ValueError("bins must be at least 2")
        self.edges = [np.linspace(lo, hi, bins + 1)[1:-1] for lo, hi in zip(low, high)]

    def __call__(self, observation):
        return tuple(int(np.digitize(value, edges)) for value, edges in zip(observation, self.edges))


def update(q, state, action, reward, next_state, terminated, alpha, gamma):
    """Bootstrap through time limits, but never through a terminal goal."""
    target = reward if terminated else reward + gamma * q[next_state].max()
    index = (*state, action)
    q[index] += alpha * (target - q[index])


def evaluate(q, encoder, starts):
    """Evaluate a frozen greedy policy on fixed initial-state seeds."""
    records = []
    env = gym.make("MountainCar-v0")
    try:
        for seed in starts:
            obs, _ = env.reset(seed=seed)
            total = 0.0
            while True:
                action = int(q[encoder(obs)].argmax())
                obs, reward, terminated, truncated, _ = env.step(action)
                total += reward
                if terminated or truncated:
                    records.append({"start": seed, "return": total, "success": bool(terminated)})
                    break
    finally:
        env.close()
    return records


def train(bins, gamma, seed, episodes, checkpoint, validation_starts):
    """Train with decaying exploration and select by mean validation return."""
    env = gym.make("MountainCar-v0")
    encoder = Encoder(bins, env.observation_space.low, env.observation_space.high)
    q = np.zeros((bins, bins, env.action_space.n))
    rng = np.random.default_rng(seed + 1)
    best_score, best_q, best_episode = -np.inf, None, 0
    history = []
    try:
        for episode in range(episodes):
            fraction = episode / max(episodes - 1, 1)
            alpha = 0.30 - 0.27 * fraction
            epsilon = max(0.02, 0.60 - 0.58 * fraction / 0.75)
            obs, _ = env.reset(seed=seed if episode == 0 else None)
            state = encoder(obs)
            total = 0.0
            while True:
                action = int(rng.integers(q.shape[-1])) if rng.random() < epsilon else int(q[state].argmax())
                obs, reward, terminated, truncated, _ = env.step(action)
                next_state = encoder(obs)
                update(q, state, action, reward, next_state, terminated, alpha, gamma)
                total += reward
                state = next_state
                if terminated or truncated:
                    history.append({"episode": episode + 1, "return": total, "success": bool(terminated)})
                    break
            if (episode + 1) % checkpoint == 0 or episode + 1 == episodes:
                results = evaluate(q, encoder, validation_starts)
                score = float(np.mean([row["return"] for row in results]))
                if score > best_score:
                    best_score, best_q, best_episode = score, q.copy(), episode + 1
    finally:
        env.close()
    return best_q, best_episode, best_score, history


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=6000)
    parser.add_argument("--checkpoint", type=int, default=1000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[202, 303, 404])
    parser.add_argument("--test-episodes", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if min(args.episodes, args.checkpoint, args.test_episodes) < 1 or args.test_episodes > 29958:
        parser.error("episodes and checkpoint must be positive; test starts must not overlap validation")
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("training seeds must be distinct nonnegative integers")
    validation = range(30000, 30025)
    starts = range(42, 42 + args.test_episodes)
    args.output.mkdir(parents=True, exist_ok=True)
    env = gym.make("MountainCar-v0")
    low, high = env.observation_space.low.copy(), env.observation_space.high.copy()
    env.close()
    policies, summary, tests, histories = {}, [], [], []
    for label, (bins, gamma) in CONFIGS.items():
        encoder = Encoder(bins, low, high)
        for seed in args.seeds:
            q, episode, score, history = train(bins, gamma, seed, args.episodes, args.checkpoint, validation)
            key = f"{label}_{seed}"
            policies[key] = q
            results = evaluate(q, encoder, starts)
            summary.append({"setting": label, "seed": seed, "selected_episode": episode,
                            "validation_return": score, "test_return": np.mean([r["return"] for r in results]),
                            "success_rate": np.mean([r["success"] for r in results])})
            tests.extend(dict(setting=label, seed=seed, **row) for row in results)
            histories.extend(dict(setting=label, seed=seed, **row) for row in history)
            print(f"{key}: selected episode {episode}, success {summary[-1]['success_rate']:.1%}")
    np.savez_compressed(args.output / "policies.npz", **policies)
    for name, rows in [("per_run", summary), ("test", tests), ("training", histories)]:
        write_csv(args.output / f"{name}.csv", rows)
    settings = dict(configs=CONFIGS, episodes=args.episodes, checkpoint=args.checkpoint,
                    seeds=args.seeds, validation_starts=list(validation), test_starts=list(starts),
                    gymnasium=gym.__version__, numpy=np.__version__)
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
