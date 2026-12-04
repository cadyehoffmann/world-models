
import argparse
import sys
from pathlib import Path

import numpy as np
import pygame

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.carracing_v0.car_racing import CarRacing
from src.policies import (
    RecoveryPolicy,
    ExtremeManeuverPolicy
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--policy",
        choices=["recovery", "extreme"],
        default="recovery"
    )

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    pygame.init()

    screen = pygame.display.set_mode((700, 760))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 18)

    env = CarRacing()

    seed = args.seed

    def reset():

        env.reset(seed=seed)
        rng = np.random.default_rng(seed)

        if args.policy == "recovery":
            return RecoveryPolicy(env, rng)

        return ExtremeManeuverPolicy(env, rng)

    policy = reset()
    reward = 0.0
    steps = 0
    paused = False
    running = True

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

                    elif event.key in [pygame.K_r, pygame.K_n]:

                        if event.key == pygame.K_n:
                            seed += 1

                        policy = reset()
                        reward = 0.0
                        steps = 0

            if not running:
                break

            if not paused:

                action = policy.sample()

                _, r, terminated, truncated, _ = (
                    env.step(action)
                )

                reward += r
                steps += 1

                if terminated or truncated or steps >= 1000:

                    seed += 1
                    policy = reset()
                    reward = 0.0
                    steps = 0

            image = env.render(
                width=700,
                height=700,
                antialias=2
            )

            surface = pygame.surfarray.make_surface(
                np.ascontiguousarray(
                    image.transpose(1, 0, 2)
                )
            )

            screen.fill((20, 22, 27))
            screen.blit(surface, (0, 0))

            phase = (
                policy.phase
                if args.policy == "recovery"
                else policy.maneuver
            )

            lines = [
                f"{args.policy.upper()} | {phase} | Seed {seed}",
                f"Reward: {reward:.1f} | Time: {steps / 50:.1f}s"
                " | Space: pause | R: reset | N: next"
            ]

            for i, line in enumerate(lines):

                screen.blit(
                    font.render(line, True, (235, 235, 235)),
                    (10, 708 + i * 24)
                )

            pygame.display.flip()
            clock.tick(50)

    finally:

        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
