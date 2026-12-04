import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from src.parallel_rollout import (
    initialize_worker,
    evaluate_candidate
)


def main():

    workers = 6
    num_tracks = 100
    max_frames = 1000

    vae_checkpoint = "models/vae/best.pt"
    rnn_checkpoint = "models/mdn_rnn_expanded/best.pt"

    output_dir = Path("results/controller")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate evaluation seeds outside the training seed range.
    rng = np.random.default_rng(2027)

    seeds = rng.choice(
        1000000,
        size=num_tracks,
        replace=False
    ) + 1000000000

    seeds = seeds.tolist()

    checkpoints = {
        "best": "models/controller/best.npz",
        "latest": "models/controller/latest.npz"
    }

    results = {}
    start = time.perf_counter()

    ctx = mp.get_context("spawn")

    with ctx.Pool(
        processes=workers,
        initializer=initialize_worker,
        initargs=(vae_checkpoint, rnn_checkpoint)
    ) as pool:

        for name, checkpoint in checkpoints.items():

            parameters = np.load(checkpoint)["parameters"]

            tasks = [
                (parameters, [seed], max_frames)
                for seed in seeds
            ]

            print(f"\nEvaluating {name} Controller...")

            rewards = []

            for i, reward in enumerate(
                pool.imap(evaluate_candidate, tasks),
                start=1
            ):

                rewards.append(float(reward))

                if i % 10 == 0:
                    print(
                        f"{i}/{num_tracks} completed | "
                        f"Mean reward: {np.mean(rewards):.2f}",
                        flush=True
                    )

            results[name] = {
                "checkpoint": checkpoint,
                "num_tracks": num_tracks,
                "mean_reward": float(np.mean(rewards)),
                "std_reward": float(np.std(rewards)),
                "median_reward": float(np.median(rewards)),
                "min_reward": float(np.min(rewards)),
                "max_reward": float(np.max(rewards)),
                "rewards_above_900": int(
                    np.sum(np.array(rewards) >= 900)
                ),
                "rewards": rewards
            }

    selected = max(
        results,
        key=lambda name: results[name]["mean_reward"]
    )

    summary = {
        "seeds": seeds,
        "max_frames": max_frames,
        "controllers": results,
        "selected_controller": selected,
        "elapsed_seconds": time.perf_counter() - start
    }

    with open(output_dir / "evaluation.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nCONTROLLER EVALUATION")
    print("-" * 50)

    for name, result in results.items():

        print(f"\n{name.upper()} CONTROLLER")
        print(f"Mean:   {result['mean_reward']:.2f}")
        print(f"Std:    {result['std_reward']:.2f}")
        print(f"Median: {result['median_reward']:.2f}")
        print(f"Min:    {result['min_reward']:.2f}")
        print(f"Max:    {result['max_reward']:.2f}")
        print(f"Scores >= 900: {result['rewards_above_900']}/{num_tracks}")

    print(f"\nSelected Controller: {selected}")
    print(f"Elapsed: {summary['elapsed_seconds']:.2f}s")


if __name__ == "__main__":
    main()