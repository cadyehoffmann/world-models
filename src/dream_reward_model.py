"""Reward and termination prediction for dream-based Controller training.

The MDN-RNN (M) predicts only the next latent state; it has no reward or
termination head. To optimize the Controller entirely inside the dream, this
module adds a separate head trained on top of the frozen M.

CarRacing-v0 rewards (see src/carracing_v0/car_racing.py):

    step_reward = (1000 / N) * new_tiles - 0.1      ordinary step
    step_reward = -100, done = True                 car leaves the playfield
    done = True                                     every tile visited

The head therefore predicts two quantities for each transition
(z_t, a_t) -> h_{t+1}:

    progress = step_reward + 0.1   (tile reward; 0 when no new tile is visited)
    crash    = probability that the car leaves the playfield on this step

The dream reward is reconstructed as progress - 0.1, with a -100 penalty
for crashes. Lap completion is not modelled as a termination: once every
tile is visited no further progress reward is available, so continuing the
dream only adds the constant -0.1 step cost.

Features are [z_t, a_t, h_{t+1}], where h_{t+1} is the LSTM output after
consuming (z_t, a_t). Every one of these is available during a dream step.
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


STEP_COST = 0.1
CRASH_REWARD = -100.0

# Off-playfield steps store exactly -100; ordinary steps are >= -0.1.
CRASH_THRESHOLD = -50.0


class RewardModel(nn.Module):

    def __init__(
        self,
        latent_dim=32,
        action_dim=3,
        hidden_dim=256,
        mlp_dim=128
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.mlp_dim = mlp_dim

        input_dim = latent_dim + action_dim + hidden_dim

        self.network = nn.Sequential(
            nn.Linear(input_dim, mlp_dim),
            nn.ReLU(),
            nn.Linear(mlp_dim, mlp_dim),
            nn.ReLU(),
            nn.Linear(mlp_dim, 2)
        )

    def forward(self, z, action, rnn_output):
        # Any leading shape; the last dimension is features.
        features = torch.cat(
            [z, action, rnn_output], dim=-1
        )

        output = self.network(features)

        progress = output[..., 0]
        crash_logit = output[..., 1]

        return progress, crash_logit

    def config(self):

        return {
            "latent_dim": self.latent_dim,
            "action_dim": self.action_dim,
            "hidden_dim": self.hidden_dim,
            "mlp_dim": self.mlp_dim
        }


def reward_targets(reward, done):
    """Split recorded step rewards into progress and crash targets."""

    crash = done & (reward < CRASH_THRESHOLD)
    progress = reward + STEP_COST

    return progress, crash


def load_reward_model(path, device):

    checkpoint = torch.load(
        path, map_location="cpu", weights_only=False
    )

    model = RewardModel(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    model.requires_grad_(False)

    return model, checkpoint


class RewardSequenceDataset(Dataset):
    """Encoded episodes with rewards and termination flags."""

    def __init__(self, data_dir="data/series_combined", split="train"):

        if split not in ("train", "val"):
            raise ValueError("Split must be train or val")

        self.data_dir = Path(data_dir)

        with open(self.data_dir / "metadata.json") as f:
            metadata = json.load(f)

        self.files = [
            self.data_dir / name
            for name in metadata[f"{split}_files"]
        ]

        if not self.files:
            raise ValueError(f"No episodes in {split} split")

        for file in self.files:
            if not file.exists():
                raise FileNotFoundError(file)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):

        with np.load(self.files[index], allow_pickle=False) as episode:

            mu = torch.from_numpy(episode["mu"].astype(np.float32))
            logvar = torch.from_numpy(episode["logvar"].astype(np.float32))
            action = torch.from_numpy(episode["action"].astype(np.float32))
            reward = torch.from_numpy(episode["reward"].astype(np.float32))
            done = torch.from_numpy(episode["done"].astype(bool))

        if not (
            len(mu) == len(logvar) == len(action)
            == len(reward) == len(done)
        ):
            raise ValueError(f"Sequence mismatch: {self.files[index]}")

        return mu, logvar, action, reward, done

    def label_counts(self):
        """Count frames and crash events without loading latents."""

        frames = 0
        crashes = 0

        for file in self.files:

            with np.load(file, allow_pickle=False) as episode:
                reward = episode["reward"]
                done = episode["done"]

            frames += len(reward)
            crashes += int(np.sum(done & (reward < CRASH_THRESHOLD)))

        return frames, crashes


def collate_reward_sequences(batch):

    mu, logvar, action, reward, done = zip(*batch)

    lengths = torch.tensor([len(x) for x in mu], dtype=torch.long)

    mask = (
        torch.arange(int(lengths.max())).unsqueeze(0)
        < lengths.unsqueeze(1)
    )

    return (
        pad_sequence(mu, batch_first=True),
        pad_sequence(logvar, batch_first=True),
        pad_sequence(action, batch_first=True),
        pad_sequence(reward, batch_first=True),
        pad_sequence(done, batch_first=True),
        mask
    )
