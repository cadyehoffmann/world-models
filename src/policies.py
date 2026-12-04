
import numpy as np


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class TrackFollowingPolicy:
    def __init__(self, env, rng, noise=0.0):
        self.env = env
        self.rng = rng
        self.noise = noise

        self.track = np.asarray(
            [(p[2], p[3]) for p in env.track],
            dtype=np.float32
        )

        self.noise_state = 0.0

    def sample(self):
        hull = self.env.car.hull

        position = np.asarray(
            hull.position, dtype=np.float32
        )

        velocity = np.asarray(
            hull.linearVelocity, dtype=np.float32
        )

        speed = np.linalg.norm(velocity)

        distances = np.linalg.norm(
            self.track - position, axis=1
        )

        nearest = int(np.argmin(distances))

        lookahead = int(
            np.clip(3 + speed / 12, 3, 8)
        )

        target_index = (
            nearest + lookahead
        ) % len(self.track)

        target = self.track[target_index]

        direction = target - position

        target_heading = np.arctan2(
            direction[1], direction[0]
        )

        car_heading = hull.angle + np.pi / 2

        heading_error = wrap_angle(
            target_heading - car_heading
        )

        steer = -2.5 * heading_error

        target_speed = np.clip(
            32.0 - 20.0 * abs(heading_error),
            10.0,
            32.0
        )

        speed_error = target_speed - speed

        gas = np.clip(
            0.08 * speed_error, 0.0, 1.0
        )

        brake = np.clip(
            -0.05 * speed_error, 0.0, 0.6
        )

        if self.noise > 0:
            self.noise_state = (
                0.95 * self.noise_state
                + 0.05 * self.rng.normal()
            )

            steer += self.noise * self.noise_state

            gas += self.rng.normal(
                0.0, self.noise * 0.05
            )

        return np.array(
            [
                np.clip(steer, -1.0, 1.0),
                np.clip(gas, 0.0, 1.0),
                np.clip(brake, 0.0, 1.0)
            ],
            dtype=np.float32
        )

class RecoveryPolicy:

    def __init__(self, env, rng):

        self.rng = rng
        self.follower = TrackFollowingPolicy(env, rng)

        self.phase = "normal"
        self.remaining = int(rng.integers(100, 251))
        self.direction = 1.0

    def sample(self):

        if self.remaining <= 0:

            if self.phase == "normal":

                self.phase = "departure"
                self.direction = float(
                    self.rng.choice([-1, 1])
                )
                self.remaining = int(
                    self.rng.integers(25, 76)
                )

            elif self.phase == "departure":

                self.phase = "recovery"
                self.remaining = int(
                    self.rng.integers(150, 301)
                )

            else:

                self.phase = "normal"
                self.remaining = int(
                    self.rng.integers(100, 251)
                )

        self.remaining -= 1

        if self.phase == "departure":

            return np.array(
                [self.direction, 0.6, 0.0],
                dtype=np.float32
            )

        return self.follower.sample()



class ExtremeManeuverPolicy:

    def __init__(self, env, rng):

        self.rng = rng
        self.follower = TrackFollowingPolicy(env, rng)

        self.maneuver = "normal"
        self.remaining = int(rng.integers(75, 151))

    def sample(self):

        if self.remaining <= 0:

            if self.maneuver == "normal":

                self.maneuver = self.rng.choice([
                    "hard_left",
                    "hard_right",
                    "brake",
                    "accelerate",
                    "coast",
                    "alternating"
                ])

                self.remaining = int(
                    self.rng.integers(15, 61)
                )

            else:

                self.maneuver = "normal"

                self.remaining = int(
                    self.rng.integers(100, 251)
                )

        self.remaining -= 1

        if self.maneuver == "normal":
            return self.follower.sample()

        if self.maneuver == "hard_left":
            action = [-1.0, 0.6, 0.0]

        elif self.maneuver == "hard_right":
            action = [1.0, 0.6, 0.0]

        elif self.maneuver == "brake":
            action = [0.0, 0.0, 0.8]

        elif self.maneuver == "accelerate":
            action = [0.0, 1.0, 0.0]

        elif self.maneuver == "coast":
            action = [0.0, 0.0, 0.0]

        else:
            direction = (
                1.0 if (self.remaining // 10) % 2 == 0
                else -1.0
            )
            action = [direction, 0.6, 0.0]

        return np.array(action, dtype=np.float32)
