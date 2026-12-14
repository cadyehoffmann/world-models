"""Optimize the Controller entirely inside the learned dream with CMA-ES.

Unlike scripts/train_controller.py, no physics simulation is used during
optimization. Each candidate is scored by rolling out the frozen MDN-RNN (M)
autoregressively from recorded initial latent states, with rewards and
crash terminations predicted by the reward head
(scripts/train_dream_reward_model.py). V is never called during training: the
Controller sees only the latent z and hidden state h, so no frames need
decoding.

All candidates x rollouts are simulated as one batch, so a generation is a
single sequence of max_frames batched M steps.

Optionally, the current CMA-ES mean is checked in the real environment every
few generations (diagnostic only, never used for selection), and the final
checkpoints are evaluated on the same 100 held-out tracks as
scripts/evaluate_controller.py so the result is directly comparable with the
reality-trained Controller.

Example:
    python scripts/train_dream_reward_model.py
    python scripts/train_controller_dream.py
    python scripts/train_controller_dream.py --benchmark       # timing only
"""

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import cma
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.controller import Controller
from src.mdn_rnn import MDNRNN
from src.parallel_rollout import initialize_worker, evaluate_candidate
from src.dream_reward_model import CRASH_REWARD, STEP_COST, load_reward_model


def get_device(name):

    if name != "auto":
        return torch.device(name)

    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rnn(path, device):

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    rnn = MDNRNN()
    rnn.load_state_dict(checkpoint["model_state_dict"])
    rnn.to(device).eval()
    rnn.requires_grad_(False)

    return rnn


def sample_mdn(logits, means, log_stds, temperature):
    """Batched version of MDNRNN.sample_next's sampling step.

    logits, means, log_stds: (B, 32, 5) for a single time step.
    """

    batch, latent_dim, mixtures = logits.shape

    probabilities = F.softmax(logits / temperature, dim=-1)

    indices = torch.multinomial(
        probabilities.reshape(-1, mixtures), num_samples=1
    ).reshape(batch, latent_dim, 1)

    selected_means = torch.gather(means, -1, indices).squeeze(-1)
    selected_stds = (
        torch.exp(torch.gather(log_stds, -1, indices).squeeze(-1))
        * math.sqrt(temperature)
    )

    return selected_means + selected_stds * torch.randn_like(selected_means)


def controller_actions(z, h, weights, biases):
    """Batched src.controller.Controller.act.

    z: (B, 32), h: (B, 256), weights: (B, 288, 3), biases: (B, 3).
    """

    features = torch.cat([z, h], dim=-1).unsqueeze(1)

    u = torch.tanh(
        torch.bmm(features, weights).squeeze(1) + biases
    )

    steer = u[:, 0]
    gas = (u[:, 1] + 1.0) / 2.0
    brake = u[:, 2].clamp(0.0, 1.0)

    return torch.stack([steer, gas, brake], dim=-1)


@torch.no_grad()
def dream_rollouts(
    rnn,
    reward_model,
    candidates,
    initial_mu,
    initial_logvar,
    rollouts,
    max_frames,
    temperature,
    termination,
    device
):
    """Score every candidate with `rollouts` dreams each.

    Every candidate starts from the same `rollouts` initial states
    (the dream analogue of sharing track seeds within a generation).

    Returns per-candidate mean dream return and mean survival.
    """

    controller = Controller()

    parameters = torch.as_tensor(
        np.asarray(candidates), dtype=torch.float32, device=device
    )

    population = parameters.shape[0]
    batch = population * rollouts

    split = controller.input_dim * controller.action_dim

    weights = parameters[:, :split].reshape(
        population, controller.input_dim, controller.action_dim
    )
    biases = parameters[:, split:]

    # Candidate-major layout: row c * rollouts + r is candidate c, dream r.
    candidate_index = torch.arange(
        population, device=device
    ).repeat_interleave(rollouts)

    weights = weights[candidate_index]
    biases = biases[candidate_index]

    start_index = torch.randint(
        len(initial_mu), (rollouts,), device=device
    ).repeat(population)

    mu = initial_mu[start_index]
    logvar = initial_logvar[start_index]

    z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    hidden = rnn.initial_state(batch)

    total_reward = torch.zeros(batch, device=device)

    # "expected": probability of not having crashed yet.
    # "sample":   1 while alive, 0 after a sampled crash.
    alive = torch.ones(batch, device=device)

    for _ in range(max_frames):

        action = controller_actions(z, hidden[0][0], weights, biases)

        logits, means, log_stds, hidden = rnn(
            z.unsqueeze(1), action.unsqueeze(1), hidden
        )

        progress, crash_logit = reward_model(z, action, hidden[0][0])

        # True tile progress is never negative.
        progress = progress.clamp(min=0.0)
        crash_probability = torch.sigmoid(crash_logit)

        if termination == "expected":

            step_reward = (
                (1.0 - crash_probability) * (progress - STEP_COST)
                + crash_probability * CRASH_REWARD
            )

            total_reward += alive * step_reward
            alive = alive * (1.0 - crash_probability)

        else:

            crashed = torch.rand_like(crash_probability) < crash_probability

            step_reward = torch.where(
                crashed,
                torch.full_like(progress, CRASH_REWARD),
                progress - STEP_COST
            )

            total_reward += alive * step_reward
            alive = alive * (~crashed).float()

            if not bool(alive.any()):
                break

        z = sample_mdn(
            logits[:, -1], means[:, -1], log_stds[:, -1], temperature
        )

    total_reward = total_reward.reshape(population, rollouts)
    alive = alive.reshape(population, rollouts)

    return (
        total_reward.mean(dim=1).cpu().numpy(),
        alive.mean(dim=1).cpu().numpy()
    )


def evaluate_in_reality(pool, parameters, seeds, max_frames):

    tasks = [(parameters, [seed], max_frames) for seed in seeds]

    return [float(r) for r in pool.map(evaluate_candidate, tasks)]


def summarize(rewards):

    rewards = np.asarray(rewards)

    return {
        "mean_reward": float(rewards.mean()),
        "std_reward": float(rewards.std()),
        "median_reward": float(np.median(rewards)),
        "min_reward": float(rewards.min()),
        "max_reward": float(rewards.max()),
        "rewards_above_900": int(np.sum(rewards >= 900)),
        "rewards": rewards.tolist()
    }


def main():

    parser = argparse.ArgumentParser()

    # Optimization (defaults follow the original paper's population of 64
    # and 16 rollouts per candidate; dreams are cheap enough to afford it).
    parser.add_argument("--population", type=int, default=64)
    parser.add_argument("--rollouts", type=int, default=16)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--max-frames", type=int, default=1000)
    parser.add_argument("--sigma", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)

    # Dream.
    parser.add_argument(
        "--temperature", type=float, default=1.0,
        help="MDN sampling temperature. Values above 1 make the dream "
             "harder to exploit (the paper used 1.15 for VizDoom)."
    )
    parser.add_argument(
        "--termination", choices=["expected", "sample"], default="expected",
        help="expected: weight rewards by predicted survival probability; "
             "sample: draw crash events from the predicted probability."
    )

    # Models and data.
    parser.add_argument("--rnn-checkpoint", default="models/mdn_rnn_expanded/best.pt")
    parser.add_argument("--vae-checkpoint", default="models/vae/best.pt")
    parser.add_argument("--reward-checkpoint", default="models/dream_reward_model/best.pt")
    parser.add_argument("--initial-z", default="data/series/initial_z.npz")
    parser.add_argument("--model-dir", default="models/controller_dream")
    parser.add_argument("--results-dir", default="results/controller_dream")
    parser.add_argument("--device", default="auto")

    # Reality checks (diagnostic only; never used for selection).
    parser.add_argument(
        "--reality-every", type=int, default=10,
        help="Evaluate the CMA-ES mean in the real environment every N "
             "generations (0 disables)."
    )
    parser.add_argument("--reality-rollouts", type=int, default=12)
    parser.add_argument(
        "--final-eval-tracks", type=int, default=100,
        help="Held-out tracks for the final evaluation, using the same seeds "
             "as scripts/evaluate_controller.py (0 disables)."
    )
    parser.add_argument("--workers", type=int, default=6)

    parser.add_argument("--benchmark", action="store_true")

    args = parser.parse_args()

    device = get_device(args.device)

    if args.temperature <= 0:
        raise ValueError("Temperature must be positive")

    rnn = load_rnn(args.rnn_checkpoint, device)
    reward_model, reward_checkpoint = load_reward_model(
        args.reward_checkpoint, device
    )

    rnn_sha256 = file_sha256(args.rnn_checkpoint)

    if reward_checkpoint.get("rnn_checkpoint_sha256") != rnn_sha256:
        raise ValueError(
            "The reward model was trained on a different Memory checkpoint "
            f"({reward_checkpoint.get('rnn_checkpoint')}). Retrain it with "
            f"--rnn-checkpoint {args.rnn_checkpoint}."
        )

    with np.load(args.initial_z, allow_pickle=False) as data:
        initial_mu = torch.from_numpy(data["mu"].astype(np.float32)).to(device)
        initial_logvar = torch.from_numpy(
            data["logvar"].astype(np.float32)
        ).to(device)

    controller = Controller()

    generations = 2 if args.benchmark else args.generations

    reality_every = 0 if args.benchmark else args.reality_every
    final_eval_tracks = 0 if args.benchmark else args.final_eval_tracks

    model_dir = Path(args.model_dir)
    results_dir = Path(args.results_dir)

    if not args.benchmark:

        model_dir.mkdir(parents=True, exist_ok=True)
        results_dir.mkdir(parents=True, exist_ok=True)

        with open(results_dir / "config.json", "w") as f:
            json.dump({
                **vars(args),
                "device": str(device),
                "rnn_checkpoint_sha256": rnn_sha256,
                "initial_states": len(initial_mu)
            }, f, indent=2)

    optimizer = cma.CMAEvolutionStrategy(
        np.zeros(controller.num_params),
        args.sigma,
        {"popsize": args.population, "seed": args.seed, "verbose": -9}
    )

    # Fixed reality-check tracks, so the curve is comparable across
    # generations. Drawn from the training seed range, disjoint from the
    # held-out evaluation seeds (>= 1e9).
    reality_seeds = np.random.default_rng(args.seed + 1).integers(
        100000, 1000000000, size=args.reality_rollouts
    ).tolist()

    print("\nDREAM CONTROLLER TRAINING")
    print("-" * 45)
    print("Device:", device)
    print("Parameters:", controller.num_params)
    print("Population:", args.population)
    print("Dreams per candidate:", args.rollouts)
    print("Parallel dreams per generation:", args.population * args.rollouts)
    print("Generations:", generations)
    print("Temperature:", args.temperature)
    print("Termination:", args.termination)
    print("Initial states:", len(initial_mu))
    print("Reality check every:", reality_every or "disabled")
    print("Benchmark:", args.benchmark)

    pool = None

    if reality_every > 0 or final_eval_tracks > 0:

        pool = mp.get_context("spawn").Pool(
            processes=args.workers,
            initializer=initialize_worker,
            initargs=(args.vae_checkpoint, args.rnn_checkpoint)
        )

    history = []
    best_dream_reward = -np.inf
    start = time.perf_counter()

    try:

        for generation in range(1, generations + 1):

            generation_start = time.perf_counter()

            candidates = optimizer.ask()

            torch.manual_seed(args.seed * 100003 + generation)

            rewards, survival = dream_rollouts(
                rnn,
                reward_model,
                candidates,
                initial_mu,
                initial_logvar,
                args.rollouts,
                args.max_frames,
                args.temperature,
                args.termination,
                device
            )

            # CMA-ES minimizes, so negate rewards.
            optimizer.tell(candidates, (-rewards).tolist())

            best_index = int(np.argmax(rewards))
            generation_best = float(rewards[best_index])

            improved = generation_best > best_dream_reward

            if improved:

                best_dream_reward = generation_best

                if not args.benchmark:
                    np.savez(
                        model_dir / "best.npz",
                        parameters=candidates[best_index],
                        dream_reward=best_dream_reward,
                        generation=generation
                    )

            dream_seconds = time.perf_counter() - generation_start

            row = {
                "generation": generation,
                "mean_dream_reward": float(rewards.mean()),
                "std_dream_reward": float(rewards.std()),
                "generation_best_dream": generation_best,
                "best_dream_reward": best_dream_reward,
                "mean_survival": float(survival.mean()),
                "sigma": float(optimizer.sigma),
                "dream_seconds": dream_seconds
            }

            if reality_every > 0 and (
                generation % reality_every == 0 or generation == generations
            ):

                reality_rewards = evaluate_in_reality(
                    pool, optimizer.mean, reality_seeds, args.max_frames
                )

                row["reality_mean_reward"] = float(np.mean(reality_rewards))
                row["reality_std_reward"] = float(np.std(reality_rewards))

            history.append(row)

            if not args.benchmark:

                np.savez(
                    model_dir / "latest.npz",
                    parameters=optimizer.mean,
                    generation=generation
                )

                with open(results_dir / "history.json", "w") as f:
                    json.dump(history, f, indent=2)

            print(f"\nGENERATION {generation}/{generations}")
            print(f"Mean dream reward: {rewards.mean():.2f}")
            print(f"Generation best (dream): {generation_best:.2f}")
            print(f"Mean dream survival: {survival.mean():.3f}")
            print(f"Sigma: {optimizer.sigma:.5f}")
            print(f"Dream time: {dream_seconds:.2f}s")

            if "reality_mean_reward" in row:
                print(
                    f"Reality check (CMA-ES mean, {len(reality_seeds)} "
                    f"tracks): {row['reality_mean_reward']:.2f} "
                    f"± {row['reality_std_reward']:.2f}"
                )

            if improved:
                print("New best dream candidate")

        elapsed = time.perf_counter() - start

        mean_generation_time = np.mean([
            row["dream_seconds"] for row in history
        ])

        print("\nBENCHMARK COMPLETE" if args.benchmark else "\nTRAINING COMPLETE")
        print(f"Elapsed minutes: {elapsed / 60:.2f}")
        print(f"Mean dream time per generation: {mean_generation_time:.2f}s")

        if args.benchmark:
            print(
                "Estimated full training (dream only): "
                f"{mean_generation_time * args.generations / 60:.1f} minutes"
            )
            print("No checkpoints saved.")
            return

        if final_eval_tracks > 0:

            # Same seed construction as scripts/evaluate_controller.py.
            eval_rng = np.random.default_rng(2027)

            eval_seeds = (
                eval_rng.choice(1000000, size=final_eval_tracks, replace=False)
                + 1000000000
            ).tolist()

            checkpoints = {
                "best": model_dir / "best.npz",
                "latest": model_dir / "latest.npz"
            }

            results = {}
            eval_start = time.perf_counter()

            for name, checkpoint in checkpoints.items():

                print(f"\nEvaluating {name} dream Controller in reality...")

                parameters = np.load(checkpoint)["parameters"]

                results[name] = {
                    "checkpoint": str(checkpoint),
                    "num_tracks": final_eval_tracks,
                    **summarize(evaluate_in_reality(
                        pool, parameters, eval_seeds, args.max_frames
                    ))
                }

            summary = {
                "seeds": eval_seeds,
                "max_frames": args.max_frames,
                "controllers": results,
                "elapsed_seconds": time.perf_counter() - eval_start
            }

            with open(results_dir / "evaluation.json", "w") as f:
                json.dump(summary, f, indent=2)

            print("\nDREAM CONTROLLER EVALUATION (REALITY)")
            print("-" * 50)

            for name, result in results.items():
                print(f"\n{name.upper()} CONTROLLER")
                print(f"Mean:   {result['mean_reward']:.2f}")
                print(f"Std:    {result['std_reward']:.2f}")
                print(f"Median: {result['median_reward']:.2f}")
                print(f"Min:    {result['min_reward']:.2f}")
                print(f"Max:    {result['max_reward']:.2f}")
                print(
                    f"Scores >= 900: {result['rewards_above_900']}"
                    f"/{final_eval_tracks}"
                )

            reference = Path("results/controller/evaluation.json")

            if reference.exists() and final_eval_tracks == 100:

                with open(reference) as f:
                    reality_trained = json.load(f)

                selected = reality_trained["selected_controller"]
                score = reality_trained["controllers"][selected]["mean_reward"]

                print(
                    f"\nReality-trained Controller ({selected}) on the same "
                    f"tracks: {score:.2f}"
                )

        print("\nResults:", results_dir)

    finally:

        if pool is not None:
            pool.close()
            pool.join()


if __name__ == "__main__":
    main()
