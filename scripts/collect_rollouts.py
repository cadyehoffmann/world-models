
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.carracing_v0.car_racing import CarRacing
from src.preprocessing import preprocess_observation
from src.policies import TrackFollowingPolicy


class RandomPolicy:
    def __init__(self, rng):
        self.rng = rng
        self.action = np.zeros(3, dtype=np.float32)
        self.remaining = 0

    def sample(self):
        if self.remaining <= 0:
            steer = self.rng.uniform(-1.0, 1.0)
            gas = self.rng.uniform(0.2, 1.0)

            brake = (
                self.rng.uniform(0.1, 0.5)
                if self.rng.random() < 0.1
                else 0.0
            )

            self.action = np.array(
                [steer, gas, brake],
                dtype=np.float32
            )

            self.remaining = int(
                self.rng.integers(5, 26)
            )

        self.remaining -= 1

        return self.action.copy()


def collect_episode(env, seed, max_frames):
    rng = np.random.default_rng(seed)

    obs, _ = env.reset(seed=seed)

    policy_choice = rng.random()
    noise = 0.0

    # 60% smooth track-following
    if policy_choice < 0.60:
        policy = TrackFollowingPolicy(
            env, rng, noise=0.0
        )
        policy_name = "smooth"

    # 25% noisy track-following
    elif policy_choice < 0.85:
        noise = rng.uniform(0.3, 1.5)

        policy = TrackFollowingPolicy(
            env, rng, noise=noise
        )
        policy_name = "noisy"

    # 15% random exploration
    else:
        policy = RandomPolicy(rng)
        policy_name = "random"

    observations = []
    actions = []
    rewards = []
    dones = []

    for step in range(max_frames):
        action = policy.sample()

        observations.append(
            preprocess_observation(obs)
        )

        next_obs, reward, terminated, truncated, _ = (
            env.step(action)
        )

        done = terminated or truncated

        actions.append(action)
        rewards.append(reward)
        dones.append(done)

        obs = next_obs

        if done:
            break

    return {
        "obs": np.asarray(
            observations, dtype=np.uint8
        ),
        "action": np.asarray(
            actions, dtype=np.float32
        ),
        "reward": np.asarray(
            rewards, dtype=np.float32
        ),
        "done": np.asarray(
            dones, dtype=np.bool_
        ),
        "seed": np.int64(seed),
        "policy": np.str_(policy_name),
        "noise": np.float32(noise)
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes", type=int, default=20
    )

    parser.add_argument(
        "--max-frames", type=int, default=1000
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--output", type=str, default="data/record"
    )

    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    env = CarRacing()

    total_frames = 0
    episode_rewards = []

    policy_counts = {
        "smooth": 0,
        "noisy": 0,
        "random": 0
    }

    policy_rewards = {
        "smooth": [],
        "noisy": [],
        "random": []
    }

    start = time.perf_counter()

    try:
        progress = tqdm(
            range(args.episodes),
            desc="Collecting episodes"
        )

        for i in progress:
            seed = args.seed + i

            episode = collect_episode(
                env, seed, args.max_frames
            )

            np.savez_compressed(
                output / f"episode_{seed:08d}.npz",
                **episode
            )

            frames = len(episode["obs"])
            reward = episode["reward"].sum()
            policy_name = episode["policy"].item()

            total_frames += frames
            episode_rewards.append(reward)

            policy_counts[policy_name] += 1
            policy_rewards[policy_name].append(reward)

            elapsed = time.perf_counter() - start

            progress.set_postfix(
                policy=policy_name,
                frames=total_frames,
                fps=f"{total_frames / elapsed:.1f}",
                reward=f"{reward:.1f}"
            )

    finally:
        env.close()

    elapsed = time.perf_counter() - start

    print("\nCollection complete")
    print(f"Episodes: {args.episodes}")
    print(f"Total frames: {total_frames:,}")
    print(f"Elapsed: {elapsed:.2f} seconds")
    print(f"Collection FPS: {total_frames / elapsed:.1f}")
    print(f"Mean reward: {np.mean(episode_rewards):.2f}")
    print(f"Saved to: {output}")

    print("\nPolicy breakdown")
    print("-" * 50)

    for policy_name, count in policy_counts.items():
        percentage = 100 * count / args.episodes

        print(f"\nPolicy: {policy_name}")
        print(f"Episodes: {count} ({percentage:.1f}%)")

        if count > 0:
            rewards = policy_rewards[policy_name]

            print(f"Mean reward: {np.mean(rewards):.2f}")
            print(f"Min reward: {np.min(rewards):.2f}")
            print(f"Max reward: {np.max(rewards):.2f}")


if __name__ == "__main__":
    main()
