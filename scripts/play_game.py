
import sys
from pathlib import Path

import numpy as np
import pygame

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.carracing_v0.car_racing import CarRacing


def main():
    pygame.init()

    width, height = 800, 800

    screen = pygame.display.set_mode(
        (width, height)
    )

    pygame.display.set_caption(
        "World Models — CarRacing"
    )

    clock = pygame.time.Clock()

    env = CarRacing()

    seed = 42
    obs, info = env.reset(seed=seed)

    running = True
    paused = False
    finished = False
    total_reward = 0.0
    steps = 0

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

                elif event.key == pygame.K_SPACE:
                    paused = not paused

                elif event.key == pygame.K_r:
                    obs, info = env.reset(seed=seed)
                    total_reward = 0.0
                    steps = 0
                    finished = False

                elif event.key == pygame.K_n:
                    seed += 1
                    obs, info = env.reset(seed=seed)
                    total_reward = 0.0
                    steps = 0
                    finished = False

                elif event.key == pygame.K_s:
                    from PIL import Image

                    Image.fromarray(obs).save(
                        f"results/observation_{steps}.png"
                    )

                    Image.fromarray(
                        env.render(960, 960, 2)
                    ).save(
                        f"results/game_{steps}.png"
                    )

                    print(f"Saved frame {steps}")

        if not running:
            break

        keys = pygame.key.get_pressed()

        steer = (
            float(keys[pygame.K_RIGHT])
            - float(keys[pygame.K_LEFT])
        )

        gas = 0.6 if keys[pygame.K_UP] else 0.0
        brake = 0.8 if keys[pygame.K_DOWN] else 0.0

        action = np.array(
            [steer, gas, brake],
            dtype=np.float32
        )

        if not paused and not finished:
            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += reward
            steps += 1

            finished = terminated or truncated

        frame = env.render(
            width=width,
            height=height,
            antialias=1
        )

        surface = pygame.surfarray.make_surface(
            frame.transpose(1, 0, 2)
        )

        screen.blit(surface, (0, 0))

        font = pygame.font.Font(None, 24)

        status = (
            f"Seed: {seed} | "
            f"Step: {steps} | "
            f"FPS: {clock.get_fps():.1f}"
        )

        if paused:
            status += " | PAUSED"

        if finished:
            status += " | FINISHED — Press R"

        label = font.render(
            status, True, (255, 255, 255)
        )

        screen.blit(label, (12, 12))

        pygame.display.flip()
        clock.tick(50)

    env.close()
    pygame.quit()


if __name__ == "__main__":
    main()
