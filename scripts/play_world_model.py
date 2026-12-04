
import argparse
import sys
from pathlib import Path

import numpy as np
import pygame
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.carracing_v0.car_racing import CarRacing
from src.dream_env import DreamEnvironment


FPS = 50
PANEL_SIZE = 540
PADDING = 20
GAP = 16

WIDTH = PANEL_SIZE * 2 + PADDING * 2 + GAP
HEIGHT = 800

BACKGROUND = (20, 22, 27)
PANEL_BACKGROUND = (30, 33, 40)
TEXT = (235, 237, 242)
MUTED = (155, 161, 173)
BLUE = (108, 165, 220)
PURPLE = (176, 151, 220)
GREEN = (113, 191, 145)


class WorldModelApp:

    def __init__(self, seed=42, temperature=0.8):

        pygame.init()

        self.screen = pygame.display.set_mode(
            (WIDTH, HEIGHT)
        )

        pygame.display.set_caption(
            "World Models | Reality vs. Imagination"
        )

        self.clock = pygame.time.Clock()

        self.font = pygame.font.SysFont(
            "Arial", 17
        )

        self.small_font = pygame.font.SysFont(
            "Arial", 14
        )

        self.title_font = pygame.font.SysFont(
            "Arial", 27, bold=True
        )

        self.heading_font = pygame.font.SysFont(
            "Arial", 20, bold=True
        )

        self.seed = seed
        self.mode = "synchronized"
        self.paused = False
        self.single_step = False
        self.running = True

        self.env = CarRacing()

        self.dream = DreamEnvironment(
            temperature=temperature
        )

        self.action = np.zeros(
            3, dtype=np.float32
        )

        self.reset()

    def reset(self):

        self.obs, _ = self.env.reset(
            seed=self.seed
        )

        self.real_z = self.dream.encode(
            self.obs
        )

        self.real_hidden = (
            self.dream.rnn.initial_state(1)
        )

        self.real_steps = 0
        self.real_reward = 0.0
        self.real_done = False

        self.action = np.zeros(
            3, dtype=np.float32
        )

        self.real_image = self.env.render(
            width=PANEL_SIZE,
            height=PANEL_SIZE,
            antialias=2
        )

        self.synchronize()

    def synchronize(self):

        self.dream_image = self.dream.reset(
            latent=self.real_z,
            hidden=self.real_hidden
        )

    def reset_dream(self):

        self.dream_image = self.dream.reset()

    def get_action(self):

        keys = pygame.key.get_pressed()

        steer = 0.0
        gas = 0.0
        brake = 0.0

        if keys[pygame.K_LEFT]:
            steer -= 1.0

        if keys[pygame.K_RIGHT]:
            steer += 1.0

        if keys[pygame.K_UP]:
            gas = 0.6

        if keys[pygame.K_DOWN]:
            brake = 0.8

        return np.array(
            [steer, gas, brake],
            dtype=np.float32
        )

    def handle_events(self):

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                self.running = False

            elif event.type == pygame.KEYDOWN:

                key = event.key

                if key == pygame.K_ESCAPE:
                    self.running = False

                elif key == pygame.K_SPACE:
                    self.paused = not self.paused

                elif key == pygame.K_f:
                    if self.paused:
                        self.single_step = True

                elif key == pygame.K_1:
                    self.mode = "reality"

                elif key == pygame.K_2:
                    self.mode = "dream"

                elif key == pygame.K_3:
                    self.mode = "synchronized"

                elif key == pygame.K_r:
                    self.reset()

                elif key == pygame.K_n:
                    self.seed += 1
                    self.reset()

                elif key == pygame.K_s:
                    self.synchronize()

                elif key == pygame.K_d:
                    self.reset_dream()

                elif key in (
                    pygame.K_MINUS,
                    pygame.K_KP_MINUS
                ):

                    temperature = max(
                        0.1,
                        self.dream.temperature - 0.05
                    )

                    self.dream.set_temperature(
                        round(temperature, 2)
                    )

                elif key in (
                    pygame.K_EQUALS,
                    pygame.K_PLUS,
                    pygame.K_KP_PLUS
                ):

                    temperature = min(
                        2.0,
                        self.dream.temperature + 0.05
                    )

                    self.dream.set_temperature(
                        round(temperature, 2)
                    )

    @torch.inference_mode()
    def step_reality(self, action):

        if self.real_done:
            return

        # Update recurrent memory using the current
        # real latent and action before advancing
        # the physics environment.
        self.real_hidden = self.dream.advance_memory(
            self.real_z,
            action,
            self.real_hidden
        )

        obs, reward, terminated, truncated, _ = (
            self.env.step(action)
        )

        self.obs = obs

        self.real_z = self.dream.encode(
            self.obs
        )

        self.real_reward += float(reward)
        self.real_steps += 1

        self.real_done = (
            terminated or truncated
        )

        self.real_image = self.env.render(
            width=PANEL_SIZE,
            height=PANEL_SIZE,
            antialias=2
        )

    def step_dream(self, action):

        self.dream_image = self.dream.step(
            action
        )

    def update(self):

        if self.paused and not self.single_step:
            return

        self.action = self.get_action()

        if self.mode in (
            "reality",
            "synchronized"
        ):
            self.step_reality(self.action)

        if self.mode in (
            "dream",
            "synchronized"
        ):
            self.step_dream(self.action)

        self.single_step = False

    def draw_text(
        self,
        text,
        position,
        color=TEXT,
        font=None
    ):

        if font is None:
            font = self.font

        surface = font.render(
            str(text), True, color
        )

        self.screen.blit(
            surface, position
        )

    def draw_right_text(
        self,
        text,
        right,
        y,
        color=TEXT,
        font=None
    ):

        if font is None:
            font = self.font

        surface = font.render(
            str(text), True, color
        )

        self.screen.blit(
            surface,
            (right - surface.get_width(), y)
        )

    def draw_image(self, image, x, y):

        surface = pygame.surfarray.make_surface(
            np.ascontiguousarray(
                image.transpose(1, 0, 2)
            )
        )

        if surface.get_size() != (
            PANEL_SIZE, PANEL_SIZE
        ):

            surface = pygame.transform.smoothscale(
                surface,
                (PANEL_SIZE, PANEL_SIZE)
            )

        self.screen.blit(
            surface, (x, y)
        )

    def draw_panel(
        self,
        x,
        title,
        subtitle,
        image,
        color,
        active
    ):

        y = 100

        self.draw_text(
            title,
            (x, 62),
            color,
            self.heading_font
        )

        self.draw_right_text(
            subtitle,
            x + PANEL_SIZE,
            68,
            MUTED,
            self.small_font
        )

        self.draw_image(
            image, x, y
        )

        border_color = (
            color if active else (65, 68, 77)
        )

        pygame.draw.rect(
            self.screen,
            border_color,
            (
                x - 2,
                y - 2,
                PANEL_SIZE + 4,
                PANEL_SIZE + 4
            ),
            width=2,
            border_radius=3
        )

        if not active:

            overlay = pygame.Surface(
                (PANEL_SIZE, PANEL_SIZE),
                pygame.SRCALPHA
            )

            overlay.fill(
                (0, 0, 0, 75)
            )

            self.screen.blit(
                overlay, (x, y)
            )

            self.draw_text(
                "FROZEN",
                (x + 12, y + 12),
                TEXT,
                self.heading_font
            )

    def draw_action_bar(
        self,
        x,
        y,
        label,
        value,
        color,
        signed=False
    ):

        bar_width = 125
        bar_height = 8

        self.draw_text(
            f"{label}: {value:+.2f}"
            if signed
            else f"{label}: {value:.2f}",
            (x, y),
            TEXT,
            self.small_font
        )

        bar_y = y + 22

        pygame.draw.rect(
            self.screen,
            (54, 58, 68),
            (
                x,
                bar_y,
                bar_width,
                bar_height
            ),
            border_radius=4
        )

        if signed:

            center = x + bar_width // 2

            length = int(
                abs(value) * bar_width / 2
            )

            start = (
                center - length
                if value < 0
                else center
            )

            if length > 0:

                pygame.draw.rect(
                    self.screen,
                    color,
                    (
                        start,
                        bar_y,
                        length,
                        bar_height
                    ),
                    border_radius=3
                )

            pygame.draw.line(
                self.screen,
                MUTED,
                (center, bar_y - 2),
                (center, bar_y + bar_height + 2)
            )

        else:

            length = int(
                value * bar_width
            )

            if length > 0:

                pygame.draw.rect(
                    self.screen,
                    color,
                    (
                        x,
                        bar_y,
                        length,
                        bar_height
                    ),
                    border_radius=4
                )

    def draw(self):

        self.screen.fill(BACKGROUND)

        left_x = PADDING

        right_x = (
            PADDING + PANEL_SIZE + GAP
        )

        self.draw_text(
            "Reality vs. Imagination",
            (PADDING, 12),
            TEXT,
            self.title_font
        )

        status = (
            "PAUSED"
            if self.paused
            else "RUNNING"
        )

        self.draw_right_text(
            f"{status}  |  "
            f"{self.clock.get_fps():.1f} FPS  |  "
            f"Track {self.seed}",
            WIDTH - PADDING,
            22,
            MUTED
        )

        reality_active = (
            self.mode in (
                "reality", "synchronized"
            )
            and not self.real_done
        )

        dream_active = self.mode in (
            "dream", "synchronized"
        )

        self.draw_panel(
            left_x,
            "Reality",
            "Box2D physics",
            self.real_image,
            BLUE,
            reality_active
        )

        self.draw_panel(
            right_x,
            "Imagination",
            "VAE + MDN-RNN",
            self.dream_image,
            PURPLE,
            dream_active
        )

        stats_y = 650

        self.draw_text(
            f"Reward: {self.real_reward:.1f}",
            (left_x, stats_y),
            BLUE
        )

        self.draw_right_text(
            f"Time: {self.real_steps / FPS:.2f}s",
            left_x + PANEL_SIZE,
            stats_y,
            MUTED
        )

        self.draw_text(
            f"Temperature: {self.dream.temperature:.2f}",
            (right_x, stats_y),
            PURPLE
        )

        self.draw_right_text(
            f"Dream: {self.dream.steps / FPS:.2f}s",
            right_x + PANEL_SIZE,
            stats_y,
            MUTED
        )

        pygame.draw.line(
            self.screen,
            (55, 59, 68),
            (PADDING, 682),
            (WIDTH - PADDING, 682)
        )

        self.draw_action_bar(
            PADDING,
            692,
            "Steering",
            float(self.action[0]),
            BLUE,
            signed=True
        )

        self.draw_action_bar(
            PADDING + 155,
            692,
            "Throttle",
            float(self.action[1]),
            GREEN
        )

        self.draw_action_bar(
            PADDING + 310,
            692,
            "Brake",
            float(self.action[2]),
            (220, 115, 115)
        )

        self.draw_right_text(
            f"Mode: {self.mode.capitalize()}",
            WIDTH - PADDING,
            698,
            TEXT,
            self.heading_font
        )

        self.draw_text(
            "Arrows Drive   |   "
            "1 Reality   2 Dream   3 Both   |   "
            "Space Pause   F Step",
            (PADDING, 746),
            MUTED,
            self.small_font
        )

        self.draw_text(
            "S Resynchronize   D Random dream   "
            "R Restart   N New track   "
            "- / + Temperature   Esc Exit",
            (PADDING, 770),
            MUTED,
            self.small_font
        )

        pygame.display.flip()

    def run(self):

        try:

            while self.running:

                self.handle_events()

                if not self.running:
                    break

                self.update()
                self.draw()

                self.clock.tick(FPS)

        finally:

            self.env.close()
            pygame.quit()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8
    )

    args = parser.parse_args()

    if not np.isfinite(args.temperature):
        raise ValueError(
            "Temperature must be finite"
        )

    if args.temperature <= 0:
        raise ValueError(
            "Temperature must be positive"
        )

    app = WorldModelApp(
        seed=args.seed,
        temperature=args.temperature
    )

    app.run()


if __name__ == "__main__":
    main()
