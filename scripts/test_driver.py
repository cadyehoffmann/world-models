
import argparse
import sys
from pathlib import Path

import numpy as np
import pygame

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.carracing_v0.car_racing import CarRacing
from src.policies import TrackFollowingPolicy


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--noise", type=float, default=0.0
    )

    args = parser.parse_args()

    pygame.init()

    screen = pygame.display.set_mode((700, 700))
    clock = pygame.time.Clock()

    env = CarRacing()

    seed = args.seed
    running = True
    paused = False

    def reset(seed):
        env.reset(seed=seed)

        return TrackFollowingPolicy(
            env,
            np.random.default_rng(seed),
            noise=args.noise
        )

    policy = reset(seed)

    total_reward = 0.0
    steps = 0
    finished = False

    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False

                    elif event.key == pygame.K_SPACE:
                        paused = not paused

                    elif event.key in (
                        pygame.K_r, pygame.K_n
                    ):
                        if event.key == pygame.K_n:
                            seed += 1

                        policy = reset(seed)
                        total_reward = 0.0
                        steps = 0
                        finished = False
                        paused = False

            if not paused and not finished:
                action = policy.sample()

                _, reward, terminated, truncated, _ = (
                    env.step(action)
                )

                total_reward += reward
                steps += 1

                finished = terminated or truncated

            frame = env.render(
                width=700,
                height=700,
                antialias=1
            )

            surface = pygame.surfarray.make_surface(
                np.transpose(frame, (1, 0, 2))
            )

            screen.blit(surface, (0, 0))

            status = (
                "FINISHED" if finished
                else "PAUSED" if paused
                else "DRIVING"
            )

            pygame.display.set_caption(
                f"{status} | Seed {seed} | "
                f"Step {steps} | "
                f"Reward {total_reward:.1f} | "
                f"Noise {args.noise}"
            )

            pygame.display.flip()
            clock.tick(50)

    finally:
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
