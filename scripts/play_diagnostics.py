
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
from src.prediction import predict_next
from src.preprocessing import preprocess_observation


FPS = 50
SIZE = 330
WIDTH = 1100
HEIGHT = 850

BACKGROUND = (20, 22, 27)
PANEL = (31, 34, 41)
TEXT = (235, 237, 242)
MUTED = (155, 161, 173)
BLUE = (108, 165, 220)
GREEN = (113, 191, 145)
ORANGE = (222, 173, 104)
PURPLE = (176, 151, 220)


class DiagnosticsApp:

    def __init__(self, seed=42):

        pygame.init()

        self.screen = pygame.display.set_mode(
            (WIDTH, HEIGHT)
        )

        pygame.display.set_caption(
            "World Models | Live Diagnostics"
        )

        self.clock = pygame.time.Clock()

        self.font = pygame.font.SysFont(
            "Arial", 17
        )

        self.small = pygame.font.SysFont(
            "Arial", 14
        )

        self.heading = pygame.font.SysFont(
            "Arial", 20, bold=True
        )

        self.title = pygame.font.SysFont(
            "Arial", 27, bold=True
        )

        self.env = CarRacing()

        self.model = DreamEnvironment(
            rnn_checkpoint="models/mdn_rnn_expanded/best.pt",
            temperature=0.8
        )

        self.seed = seed
        self.method = "stochastic"
        self.sample_encoding = True

        self.paused = True
        self.single_step = False
        self.running = True
        self.dragging_slider = False

        self.buttons = []

        self.slider_rect = pygame.Rect(
            736, 344, 324, 8
        )

        self.reset()

    @torch.inference_mode()
    def decode(self, z):

        image = self.model.vae.decode(z)[0]

        return (
            image.permute(1, 2, 0)
            .clamp(0, 1)
            .mul(255)
            .round()
            .to(torch.uint8)
            .cpu()
            .numpy()
        )

    @torch.inference_mode()
    def reset(self):

        self.obs, _ = self.env.reset(
            seed=self.seed
        )

        self.real_z = self.model.encode(
            self.obs,
            sample=self.sample_encoding
        )

        self.real_hidden = (
            self.model.rnn.initial_state(1)
        )

        self.real_steps = 0
        self.reward = 0.0
        self.done = False

        self.action = np.zeros(
            3, dtype=np.float32
        )

        self.reconstruction = self.decode(
            self.real_z
        )

        self.prediction = (
            self.reconstruction.copy()
        )

        self.prediction_valid = False

        self.real_image = self.env.render(
            width=SIZE,
            height=SIZE,
            antialias=2
        )

        self.synchronize()

    def synchronize(self):

        self.dream_z = self.real_z.clone()

        self.dream_hidden = tuple(
            state.clone()
            for state in self.real_hidden
        )

        self.dream_image = self.decode(
            self.dream_z
        )

        self.dream_steps = 0

    def set_method(self, method):

        self.method = method
        self.synchronize()

    def toggle_encoding(self):

        self.sample_encoding = (
            not self.sample_encoding
        )

        # Reset the episode so the recurrent
        # history uses one consistent encoding mode.
        self.reset()

    def get_action(self):

        keys = pygame.key.get_pressed()

        steer = (
            float(keys[pygame.K_RIGHT])
            - float(keys[pygame.K_LEFT])
        )

        gas = (
            0.6 if keys[pygame.K_UP] else 0.0
        )

        brake = (
            0.8 if keys[pygame.K_DOWN] else 0.0
        )

        return np.array(
            [steer, gas, brake],
            dtype=np.float32
        )

    @torch.inference_mode()
    def step(self):

        if self.done:
            self.paused = True
            return

        self.action = self.get_action()

        action = torch.as_tensor(
            self.action,
            dtype=torch.float32,
            device=self.model.device
        ).reshape(1, 3)

        # One-step prediction from the actual
        # current latent and actual recurrent state.
        predicted_z, next_real_hidden = predict_next(
            self.model.rnn,
            self.real_z,
            action,
            self.real_hidden,
            temperature=self.model.temperature,
            method=self.method
        )

        # Independent autoregressive prediction.
        self.dream_z, self.dream_hidden = predict_next(
            self.model.rnn,
            self.dream_z,
            action,
            self.dream_hidden,
            temperature=self.model.temperature,
            method=self.method
        )

        # Advance the actual physics environment.
        obs, reward, terminated, truncated, _ = (
            self.env.step(self.action)
        )

        self.obs = obs

        self.real_hidden = next_real_hidden

        self.real_z = self.model.encode(
            self.obs,
            sample=self.sample_encoding
        )

        self.reward += float(reward)

        self.real_steps += 1
        self.dream_steps += 1

        self.done = terminated or truncated

        # All four panels now represent the
        # same next timestep.
        self.real_image = self.env.render(
            width=SIZE,
            height=SIZE,
            antialias=2
        )

        self.reconstruction = self.decode(
            self.real_z
        )

        self.prediction = self.decode(
            predicted_z
        )

        self.prediction_valid = True

        self.dream_image = self.decode(
            self.dream_z
        )

        if self.done:
            self.paused = True

    def image_rmse(self, first, second):

        first = first.astype(np.float32) / 255.0
        second = second.astype(np.float32) / 255.0

        return float(
            np.sqrt(
                np.mean((first - second) ** 2)
            )
        )

    def set_temperature_from_mouse(self, x):

        fraction = np.clip(
            (x - self.slider_rect.x)
            / self.slider_rect.width,
            0.0,
            1.0
        )

        temperature = 0.1 + fraction * 1.9

        self.model.set_temperature(
            round(float(temperature), 2)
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

                elif key == pygame.K_s:
                    self.synchronize()

                elif key == pygame.K_r:
                    self.reset()

                elif key == pygame.K_n:
                    self.seed += 1
                    self.reset()

                elif key == pygame.K_1:
                    self.set_method("stochastic")

                elif key == pygame.K_2:
                    self.set_method("component_mean")

                elif key == pygame.K_3:
                    self.set_method("mixture_mean")

                elif key == pygame.K_e:
                    self.toggle_encoding()

            elif event.type == pygame.MOUSEBUTTONDOWN:

                if event.button == 1:

                    slider_hitbox = (
                        self.slider_rect.inflate(
                            16, 24
                        )
                    )

                    if slider_hitbox.collidepoint(
                        event.pos
                    ):

                        self.dragging_slider = True

                        self.set_temperature_from_mouse(
                            event.pos[0]
                        )

                    else:

                        for rect, callback in self.buttons:

                            if rect.collidepoint(
                                event.pos
                            ):

                                callback()
                                break

            elif event.type == pygame.MOUSEBUTTONUP:

                if event.button == 1:
                    self.dragging_slider = False

            elif event.type == pygame.MOUSEMOTION:

                if self.dragging_slider:

                    self.set_temperature_from_mouse(
                        event.pos[0]
                    )

    def text(
        self,
        value,
        x,
        y,
        color=TEXT,
        font=None
    ):

        if font is None:
            font = self.font

        surface = font.render(
            str(value), True, color
        )

        self.screen.blit(
            surface, (x, y)
        )

    def button(
        self,
        label,
        x,
        y,
        width,
        height,
        callback,
        active=False
    ):

        rect = pygame.Rect(
            x, y, width, height
        )

        hovered = rect.collidepoint(
            pygame.mouse.get_pos()
        )

        color = (
            (72, 62, 99)
            if active
            else (49, 53, 64)
            if hovered
            else PANEL
        )

        pygame.draw.rect(
            self.screen,
            color,
            rect,
            border_radius=6
        )

        pygame.draw.rect(
            self.screen,
            PURPLE if active else (65, 69, 80),
            rect,
            width=1,
            border_radius=6
        )

        label_surface = self.small.render(
            label, True, TEXT
        )

        self.screen.blit(
            label_surface,
            label_surface.get_rect(
                center=rect.center
            )
        )

        self.buttons.append(
            (rect, callback)
        )

    def draw_panel(
        self,
        image,
        title,
        subtitle,
        x,
        y,
        color
    ):

        self.text(
            title, x, y,
            color, self.heading
        )

        self.text(
            subtitle, x, y + 24,
            MUTED, self.small
        )

        surface = pygame.surfarray.make_surface(
            np.ascontiguousarray(
                image.transpose(1, 0, 2)
            )
        )

        if surface.get_size() != (SIZE, SIZE):

            surface = pygame.transform.smoothscale(
                surface,
                (SIZE, SIZE)
            )

        self.screen.blit(
            surface,
            (x, y + 44)
        )

        pygame.draw.rect(
            self.screen,
            color,
            (
                x - 1,
                y + 43,
                SIZE + 2,
                SIZE + 2
            ),
            width=1
        )

    def draw_slider(self):

        self.text(
            f"Temperature: {self.model.temperature:.2f}",
            736, 310,
            TEXT, self.heading
        )

        pygame.draw.rect(
            self.screen,
            (57, 61, 72),
            self.slider_rect,
            border_radius=4
        )

        fraction = np.clip(
            (self.model.temperature - 0.1) / 1.9,
            0.0,
            1.0
        )

        knob_x = int(
            self.slider_rect.x
            + fraction * self.slider_rect.width
        )

        fill = pygame.Rect(
            self.slider_rect.x,
            self.slider_rect.y,
            knob_x - self.slider_rect.x,
            self.slider_rect.height
        )

        pygame.draw.rect(
            self.screen,
            PURPLE,
            fill,
            border_radius=4
        )

        pygame.draw.circle(
            self.screen,
            TEXT,
            (knob_x, self.slider_rect.centery),
            9
        )

        self.text(
            "0.1  Low randomness",
            736, 363,
            MUTED, self.small
        )

        self.text(
            "2.0  High",
            1000, 363,
            MUTED, self.small
        )

    def toggle_pause(self):

        self.paused = not self.paused

    def new_track(self):

        self.seed += 1
        self.reset()

    def request_step(self):

        self.paused = True
        self.single_step = True

    def draw_controls(self):

        x = 736
        w = 324

        self.text(
            "Simulation controls",
            x, 68,
            TEXT, self.heading
        )

        self.button(
            "Resume" if self.paused else "Pause",
            x, 100, 156, 34,
            self.toggle_pause
        )

        self.button(
            "Single step",
            x + 168, 100, 156, 34,
            self.request_step
        )

        self.button(
            "Resynchronize dream",
            x, 142, w, 34,
            self.synchronize
        )

        self.button(
            "Restart track",
            x, 184, 156, 34,
            self.reset
        )

        self.button(
            "New track",
            x + 168, 184, 156, 34,
            self.new_track
        )

        self.text(
            "VAE encoding",
            x, 236,
            TEXT, self.heading
        )

        self.button(
            "Sampled posterior"
            if self.sample_encoding
            else "Posterior mean",
            x, 264, w, 34,
            self.toggle_encoding,
            active=True
        )

        self.draw_slider()

        self.text(
            "Prediction method",
            x, 402,
            TEXT, self.heading
        )

        methods = [
            ("Stochastic sampling", "stochastic"),
            ("Component mean", "component_mean"),
            ("Mixture mean", "mixture_mean")
        ]

        for i, (label, method) in enumerate(methods):

            self.button(
                label,
                x, 434 + i * 42,
                w, 34,
                lambda m=method: self.set_method(m),
                active=self.method == method
            )

        self.text(
            "Live diagnostics",
            x, 578,
            TEXT, self.heading
        )

        actual = preprocess_observation(
            self.obs
        )

        reconstruction_error = self.image_rmse(
            actual,
            self.reconstruction
        )

        one_step_error = self.image_rmse(
            actual,
            self.prediction
        )

        dream_error = self.image_rmse(
            actual,
            self.dream_image
        )

        one_step_label = (
            f"{one_step_error:.4f}"
            if self.prediction_valid
            else "N/A"
        )

        diagnostics = [
            (
                "Reconstruction RMSE",
                f"{reconstruction_error:.4f}",
                GREEN
            ),
            (
                "One-step RMSE",
                one_step_label,
                ORANGE
            ),
            (
                "Dream RMSE",
                f"{dream_error:.4f}",
                PURPLE
            ),
            (
                "Dream age",
                f"{self.dream_steps / FPS:.2f} s",
                TEXT
            ),
            (
                "Reality reward",
                f"{self.reward:.1f}",
                BLUE
            ),
            (
                "Simulation FPS",
                f"{self.clock.get_fps():.1f}",
                TEXT
            )
        ]

        for i, (label, value, color) in enumerate(
            diagnostics
        ):

            y = 612 + i * 25

            self.text(
                label, x, y,
                MUTED, self.small
            )

            surface = self.font.render(
                value, True, color
            )

            self.screen.blit(
                surface,
                (1060 - surface.get_width(), y)
            )

        self.text(
            "Arrows: drive  |  Space: pause",
            x, 785,
            MUTED, self.small
        )

        self.text(
            "S: sync  |  F: step  |  Esc: exit",
            x, 806,
            MUTED, self.small
        )

    def draw(self):

        self.screen.fill(BACKGROUND)

        self.buttons = []

        self.text(
            "World Model Diagnostics",
            20, 12,
            TEXT, self.title
        )

        status = (
            "EPISODE ENDED"
            if self.done
            else "PAUSED"
            if self.paused
            else "RUNNING"
        )

        self.text(
            f"{status}  |  Track {self.seed}",
            736, 22,
            MUTED, self.small
        )

        self.draw_panel(
            self.real_image,
            "Reality",
            "Actual Box2D environment",
            20, 56, BLUE
        )

        self.draw_panel(
            self.reconstruction,
            "VAE Reconstruction",
            "Decoded actual latent",
            370, 56, GREEN
        )

        self.draw_panel(
            self.prediction,
            "One-Step Prediction",
            "Prediction from actual history",
            20, 448, ORANGE
        )

        self.draw_panel(
            self.dream_image,
            "Autoregressive Dream",
            "Prediction from generated history",
            370, 448, PURPLE
        )

        pygame.draw.line(
            self.screen,
            (55, 59, 68),
            (718, 60),
            (718, HEIGHT - 20)
        )

        self.draw_controls()

        pygame.display.flip()

    def run(self):

        try:

            while self.running:

                self.handle_events()

                if not self.running:
                    break

                if not self.paused or self.single_step:

                    self.step()
                    self.single_step = False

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

    args = parser.parse_args()

    app = DiagnosticsApp(seed=args.seed)
    app.run()


if __name__ == "__main__":
    main()
