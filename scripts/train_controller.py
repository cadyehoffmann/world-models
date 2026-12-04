import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import cma
import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.controller import Controller
from src.parallel_rollout import (
    initialize_worker,
    evaluate_candidate
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--population", type=int, default=32)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--rollouts", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=1000)
    parser.add_argument("--sigma", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--benchmark", action="store_true")

    parser.add_argument(
        "--vae-checkpoint",
        default="models/vae/best.pt"
    )

    parser.add_argument(
        "--rnn-checkpoint",
        default="models/mdn_rnn_expanded/best.pt"
    )

    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    controller = Controller()

    generations = 2 if args.benchmark else args.generations

    model_dir = Path("models/controller")
    results_dir = Path("results/controller")

    if not args.benchmark:

        model_dir.mkdir(parents=True, exist_ok=True)
        results_dir.mkdir(parents=True, exist_ok=True)

        with open(results_dir / "config.json", "w") as f:
            json.dump(vars(args), f, indent=2)

    optimizer = cma.CMAEvolutionStrategy(
        np.zeros(controller.num_params),
        args.sigma,
        {
            "popsize": args.population,
            "seed": args.seed,
            "verbose": -9
        }
    )

    history = []
    best_reward = -np.inf

    print("\nCONTROLLER TRAINING")
    print("-" * 45)
    print("Parameters:", controller.num_params)
    print("Workers:", args.workers)
    print("Population:", args.population)
    print("Rollouts per candidate:", args.rollouts)
    print("Generations:", generations)
    print("Benchmark:", args.benchmark)

    start = time.perf_counter()

    context = mp.get_context("spawn")

    with context.Pool(
        processes=args.workers,
        initializer=initialize_worker,
        initargs=(
            args.vae_checkpoint,
            args.rnn_checkpoint
        )
    ) as pool:

        for generation in range(1, generations + 1):

            generation_start = time.perf_counter()

            candidates = optimizer.ask()

            # Same tracks for every candidate within
            # a generation; new tracks each generation.
            seeds = rng.integers(
                100000,
                1000000000,
                size=args.rollouts
            ).tolist()

            tasks = [
                (parameters, seeds, args.max_frames)
                for parameters in candidates
            ]

            rewards = np.asarray(
                pool.map(evaluate_candidate, tasks)
            )

            # CMA-ES minimizes, so negate rewards.
            optimizer.tell(
                candidates,
                (-rewards).tolist()
            )

            best_index = int(np.argmax(rewards))
            generation_best = float(rewards[best_index])

            improved = generation_best > best_reward

            if improved:

                best_reward = generation_best

                if not args.benchmark:

                    np.savez(
                        model_dir / "best.npz",
                        parameters=candidates[best_index],
                        reward=best_reward,
                        generation=generation,
                        seeds=seeds
                    )

            elapsed = (
                time.perf_counter() - generation_start
            )

            history.append({
                "generation": generation,
                "mean_reward": float(rewards.mean()),
                "std_reward": float(rewards.std()),
                "generation_best": generation_best,
                "best_reward": best_reward,
                "sigma": float(optimizer.sigma),
                "seconds": elapsed,
                "seeds": seeds
            })

            if not args.benchmark:

                np.savez(
                    model_dir / "latest.npz",
                    parameters=optimizer.mean,
                    generation=generation
                )

                with open(
                    results_dir / "history.json", "w"
                ) as f:
                    json.dump(history, f, indent=2)

            print(f"\nGENERATION {generation}/{generations}")
            print(f"Mean reward: {rewards.mean():.2f}")
            print(f"Generation best: {generation_best:.2f}")
            print(f"Best observed reward: {best_reward:.2f}")
            print(f"Sigma: {optimizer.sigma:.5f}")
            print(f"Duration: {elapsed:.2f}s")

            if improved:
                print("New best candidate")

    elapsed = time.perf_counter() - start

    mean_generation_time = np.mean([
        row["seconds"] for row in history
    ])

    print("\nBENCHMARK COMPLETE" if args.benchmark
          else "\nTRAINING COMPLETE")

    print(f"Elapsed minutes: {elapsed / 60:.2f}")
    print(f"Mean generation time: {mean_generation_time:.2f}s")

    if args.benchmark:

        estimated_hours = (
            mean_generation_time
            * args.generations / 3600
        )

        print(
            f"Estimated full training: "
            f"{estimated_hours:.2f} hours"
        )

        print("No checkpoints saved.")

    else:

        print(f"Best observed reward: {best_reward:.2f}")
        print("Results:", results_dir)


if __name__ == "__main__":
    main()