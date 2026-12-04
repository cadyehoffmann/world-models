
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path
from collections import Counter

import numpy as np
from tqdm import tqdm

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.carracing_v0.car_racing import CarRacing
from src.preprocessing import preprocess_observation
from src.policies import (
    TrackFollowingPolicy,
    RecoveryPolicy,
    ExtremeManeuverPolicy
)
from scripts.collect_rollouts import RandomPolicy


POLICY_COUNTS = {
    "smooth": 2293,
    "noisy": 2007,
    "random": 1700,
    "recovery": 1500,
    "extreme": 500
}


def collect_episode(task):

    seed, policy_name, max_frames, output = task

    path = Path(output) / f"episode_{seed:08d}.npz"

    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if (
                data["seed"].item() != seed
                or data["policy"].item() != policy_name
            ):
                raise ValueError(f"Existing file mismatch: {path}")

            return (
                policy_name,
                len(data["obs"]),
                float(data["reward"].sum()),
                True
            )

    rng = np.random.default_rng(seed)
    env = CarRacing()

    try:

        obs, _ = env.reset(seed=seed)
        noise = 0.0

        if policy_name == "smooth":
            policy = TrackFollowingPolicy(env, rng)

        elif policy_name == "noisy":
            noise = rng.uniform(0.3, 1.5)
            policy = TrackFollowingPolicy(env, rng, noise=noise)

        elif policy_name == "random":
            policy = RandomPolicy(rng)

        elif policy_name == "recovery":
            policy = RecoveryPolicy(env, rng)

        elif policy_name == "extreme":
            policy = ExtremeManeuverPolicy(env, rng)

        else:
            raise ValueError(f"Unknown policy: {policy_name}")

        observations = []
        actions = []
        rewards = []
        dones = []

        for _ in range(max_frames):

            action = policy.sample()

            observations.append(
                preprocess_observation(obs)
            )

            obs, reward, terminated, truncated, _ = (
                env.step(action)
            )

            done = terminated or truncated

            actions.append(action)
            rewards.append(reward)
            dones.append(done)

            if done:
                break

        episode = {
            "obs": np.asarray(observations, dtype=np.uint8),
            "action": np.asarray(actions, dtype=np.float32),
            "reward": np.asarray(rewards, dtype=np.float32),
            "done": np.asarray(dones, dtype=np.bool_),
            "seed": np.int64(seed),
            "policy": np.str_(policy_name),
            "noise": np.float32(noise)
        }

        temporary = path.with_suffix(".tmp.npz")

        np.savez_compressed(temporary, **episode)
        temporary.replace(path)

        return (
            policy_name,
            len(observations),
            float(np.sum(rewards)),
            False
        )

    finally:
        env.close()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-frames", type=int, default=1000)
    parser.add_argument("--benchmark", action="store_true")

    args = parser.parse_args()

    if args.benchmark:

        counts = {
            name: 10 for name in POLICY_COUNTS
        }

        output = Path("data/record_expanded_test")
        start_seed = 20000

    else:

        counts = POLICY_COUNTS
        output = Path("data/record_expanded")
        start_seed = 12000

    output.mkdir(parents=True, exist_ok=True)

    # Deterministic assignment of policies to seeds
    policies = [
        name
        for name, count in counts.items()
        for _ in range(count)
    ]

    rng = np.random.default_rng(42)
    rng.shuffle(policies)

    tasks = [
        (
            start_seed + i,
            name,
            args.max_frames,
            str(output)
        )
        for i, name in enumerate(policies)
    ]

    completed = Counter()
    total_frames = 0
    new_frames = 0
    skipped = 0
    rewards = []

    start = time.perf_counter()

    context = mp.get_context("spawn")

    with context.Pool(args.workers) as pool:

        progress = tqdm(
            pool.imap_unordered(
                collect_episode, tasks, chunksize=1
            ),
            total=len(tasks),
            desc="Collecting episodes"
        )

        for policy, frames, reward, existing in progress:

            completed[policy] += 1
            total_frames += frames
            rewards.append(reward)

            if existing:
                skipped += 1
            else:
                new_frames += frames

            elapsed = time.perf_counter() - start

            progress.set_postfix(
                frames=f"{total_frames:,}",
                fps=f"{new_frames / elapsed:.1f}",
                skipped=skipped
            )

    elapsed = time.perf_counter() - start

    print("\nCollection complete")
    print(f"Workers: {args.workers}")
    print(f"Episodes: {sum(completed.values()):,}")
    print(f"Existing episodes: {skipped:,}")
    print(f"Total frames: {total_frames:,}")
    print(f"Elapsed: {elapsed:.2f} seconds")
    print(f"Collection FPS: {new_frames / elapsed:.1f}")
    print(f"Mean reward: {np.mean(rewards):.2f}")
    print(f"Saved to: {output}")

    print("\nPolicy breakdown")

    for name in POLICY_COUNTS:
        print(f"{name}: {completed[name]:,}")


if __name__ == "__main__":
    main()
