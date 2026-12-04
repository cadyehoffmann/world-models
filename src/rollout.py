import numpy as np
import torch

from src.carracing_v0.car_racing import CarRacing
from src.controller import Controller


@torch.inference_mode()
def evaluate_rollout(
    model,
    parameters,
    seed,
    max_frames=1000
):

    controller = Controller()
    controller.set_parameters(parameters)

    env = CarRacing()

    try:
        observation, _ = env.reset(seed=seed)

        hidden = model.rnn.initial_state(1)

        total_reward = 0.0
        steps = 0

        for _ in range(max_frames):

            z = model.encode(observation)

            h = hidden[0]

            action = controller.act(
                z.cpu().numpy(),
                h.cpu().numpy()
            )

            action_tensor = torch.as_tensor(
                action,
                dtype=torch.float32,
                device=model.device
            ).reshape(1, 1, 3)

            _, _, _, hidden = model.rnn(
                z.reshape(1, 1, 32),
                action_tensor,
                hidden
            )

            observation, reward, terminated, truncated, _ = (
                env.step(action)
            )

            total_reward += reward
            steps += 1

            if terminated or truncated:
                break

        return {
            "reward": float(total_reward),
            "steps": steps
        }

    finally:
        env.close()