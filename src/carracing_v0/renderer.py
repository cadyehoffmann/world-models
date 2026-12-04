
import math

import numpy as np
import pygame


class Renderer:
    WORLD_WIDTH = 1200
    WORLD_HEIGHT = 1000

    SCALE = 6.0
    PLAYFIELD = 2000 / SCALE
    ZOOM = 2.7

    GRASS = (91, 166, 91)
    GRASS_ALT = (101, 180, 101)

    def __init__(self, width=96, height=96, antialias=1):
        self.width = width
        self.height = height
        self.antialias = antialias

        self.render_width = width * antialias
        self.render_height = height * antialias

        self.surface = pygame.Surface(
            (self.render_width, self.render_height)
        )

        self.sx = self.render_width / self.WORLD_WIDTH
        self.sy = self.render_height / self.WORLD_HEIGHT

        self.zoom = 1.0
        self.angle = 0.0
        self.tx = 0.0
        self.ty = 0.0

        self._cached_track = None
        self._road_geometry = []

        self._grass_geometry = self.build_grass()

    def build_grass(self):
        geometry = []
        k = self.PLAYFIELD / 20

        for x in range(-20, 20, 2):
            for y in range(-20, 20, 2):
                geometry.append([
                    (k*x + k, k*y),
                    (k*x, k*y),
                    (k*x, k*y + k),
                    (k*x + k, k*y + k)
                ])

        return geometry

    @staticmethod
    def rgb(color):
        return tuple(
            max(0, min(255, round(float(c) * 255)))
            for c in color[:3]
        )

    def update_camera(self, env):
        self.zoom = (
            0.1 * self.SCALE * max(1 - env.t, 0)
            + self.ZOOM * self.SCALE * min(env.t, 1)
        )

        x, y = env.car.hull.position
        velocity = env.car.hull.linearVelocity

        self.angle = -env.car.hull.angle

        if np.linalg.norm(velocity) > 0.5:
            self.angle = math.atan2(
                velocity[0], velocity[1]
            )

        self.cos_angle = math.cos(self.angle)
        self.sin_angle = math.sin(self.angle)

        self.tx = self.WORLD_WIDTH / 2 - self.zoom * (
            x * self.cos_angle - y * self.sin_angle
        )

        self.ty = self.WORLD_HEIGHT / 4 - self.zoom * (
            x * self.sin_angle + y * self.cos_angle
        )

    def transform(self, point):
        x, y = point

        px = self.zoom * (
            x * self.cos_angle - y * self.sin_angle
        ) + self.tx

        py = self.zoom * (
            x * self.sin_angle + y * self.cos_angle
        ) + self.ty

        return (
            round(px * self.sx),
            round((self.WORLD_HEIGHT - py) * self.sy)
        )

    def polygon_visible(self, points):
        xs, ys = zip(*points)

        return not (
            max(xs) < 0
            or min(xs) >= self.render_width
            or max(ys) < 0
            or min(ys) >= self.render_height
        )

    def draw_polygon_rgb(self, vertices, color):
        points = [self.transform(v) for v in vertices]

        if self.polygon_visible(points):
            pygame.draw.polygon(
                self.surface, color, points
            )

    def draw_polygon(self, vertices, color):
        self.draw_polygon_rgb(
            vertices, self.rgb(color)
        )

    def draw_polyline(self, vertices, color, linewidth=1):
        points = [self.transform(v) for v in vertices]

        if len(points) >= 2:
            pygame.draw.lines(
                self.surface,
                self.rgb(color),
                False,
                points,
                max(1, round(linewidth * self.sx))
            )

    def draw_background(self):
        self.surface.fill(self.GRASS)

        for polygon in self._grass_geometry:
            self.draw_polygon_rgb(
                polygon, self.GRASS_ALT
            )

    def draw_road(self, env):
        if self._cached_track is not env.road_poly:
            self._cached_track = env.road_poly

            self._road_geometry = [
                (tuple(vertices), color)
                for vertices, color in env.road_poly
            ]

        for vertices, color in self._road_geometry:
            self.draw_polygon(vertices, color)

    def render(self, env, dashboard=False, particles=False):
        self.update_camera(env)

        self.draw_background()
        self.draw_road(env)

        env.car.draw(
            self,
            draw_particles=particles
        )

        if dashboard:
            self.draw_dashboard(env)

        surface = self.surface

        if self.antialias > 1:
            surface = pygame.transform.smoothscale(
                surface,
                (self.width, self.height)
            )

        return pygame.surfarray.array3d(
            surface
        ).transpose(1, 0, 2).copy()

    def draw_dashboard(self, env):
        if not pygame.font.get_init():
            pygame.font.init()

        h = max(12, round(self.render_height * 0.09))

        pygame.draw.rect(
            self.surface,
            (20, 24, 28),
            (0, self.render_height - h,
             self.render_width, h)
        )

        speed = np.linalg.norm(
            env.car.hull.linearVelocity
        )

        font = pygame.font.Font(
            None, max(10, round(h * 0.65))
        )

        label = font.render(
            f"Score: {env.reward:.0f}    Speed: {speed:.1f}",
            True,
            (240, 240, 240)
        )

        self.surface.blit(
            label,
            (8, self.render_height - h + h // 5)
        )
