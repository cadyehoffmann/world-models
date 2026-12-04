import torch

from src.dream_env import DreamEnvironment
from src.rollout import evaluate_rollout


_model = None


def initialize_worker(vae_checkpoint, rnn_checkpoint):

    global _model

    torch.set_num_threads(1)

    _model = DreamEnvironment(
        vae_checkpoint=vae_checkpoint,
        rnn_checkpoint=rnn_checkpoint,
        device=torch.device("cpu")
    )


def evaluate_candidate(task):

    parameters, seeds, max_frames = task

    rewards = []

    for seed in seeds:

        torch.manual_seed(seed)

        result = evaluate_rollout(
            _model,
            parameters,
            seed=seed,
            max_frames=max_frames
        )

        rewards.append(result["reward"])

    return sum(rewards) / len(rewards)