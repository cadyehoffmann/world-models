
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class LatentSequenceDataset(Dataset):

    def __init__(self, data_dir="data/series", split="train"):

        self.data_dir = Path(data_dir)
        self.split = split

        if split not in ("train", "val"):
            raise ValueError("Split must be train or val")

        with open(self.data_dir / "metadata.json") as f:
            self.metadata = json.load(f)

        filenames = self.metadata[f"{split}_files"]

        self.files = [
            self.data_dir / name
            for name in filenames
        ]

        if not self.files:
            raise ValueError(f"No episodes in {split} split")

        for file in self.files:
            if not file.exists():
                raise FileNotFoundError(file)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):

        with np.load(
            self.files[index],
            allow_pickle=False
        ) as episode:

            mu = torch.from_numpy(
                episode["mu"].astype(np.float32)
            )

            logvar = torch.from_numpy(
                episode["logvar"].astype(np.float32)
            )

            action = torch.from_numpy(
                episode["action"].astype(np.float32)
            )

        if not len(mu) == len(logvar) == len(action):
            raise ValueError(
                f"Sequence mismatch: {self.files[index]}"
            )

        return mu, logvar, action


def sample_latents(mu, logvar):

    std = torch.exp(0.5 * logvar)
    epsilon = torch.randn_like(std)

    return mu + std * epsilon


def prepare_sequences(mu, logvar, action):

    z = sample_latents(mu, logvar)

    z_input = z[:, :-1]
    action_input = action[:, :-1]
    target = z[:, 1:]

    return z_input, action_input, target


def collate_sequences(batch):

    from torch.nn.utils.rnn import pad_sequence

    means, logvars, actions = zip(*batch)

    lengths = torch.tensor(
        [len(mu) for mu in means],
        dtype=torch.long
    )

    mu = pad_sequence(means, batch_first=True)
    logvar = pad_sequence(logvars, batch_first=True)
    action = pad_sequence(actions, batch_first=True)

    mask = (
        torch.arange(mu.shape[1] - 1).unsqueeze(0)
        < (lengths - 1).unsqueeze(1)
    )

    return mu, logvar, action, mask