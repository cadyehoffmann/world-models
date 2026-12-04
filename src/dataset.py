
from pathlib import Path
from collections import OrderedDict
import math

import numpy as np
import torch
from torch.utils.data import Dataset


def split_episodes(
    data_dir,
    val_fraction=0.1,
    seed=42
):
    files = sorted(
        Path(data_dir).glob("episode_*.npz")
    )

    if len(files) < 2:
        raise ValueError(
            "At least two episodes are required."
        )

    rng = np.random.default_rng(seed)
    rng.shuffle(files)

    n_val = max(
        1, int(len(files) * val_fraction)
    )

    val_files = files[:n_val]
    train_files = files[n_val:]

    return train_files, val_files


class FrameDataset(Dataset):
    def __init__(
        self,
        files,
        frame_stride=5,
        cache_size=4
    ):
        self.files = list(files)
        self.frame_stride = frame_stride
        self.cache_size = cache_size

        self.cache = OrderedDict()
        self.index = []

        for file_idx, file in enumerate(self.files):
            with np.load(file) as data:
                n_frames = len(data["action"])

            for frame_idx in range(
                0, n_frames, frame_stride
            ):
                self.index.append(
                    (file_idx, frame_idx)
                )

    def __len__(self):
        return len(self.index)

    def load_episode(self, file_idx):
        if file_idx in self.cache:
            self.cache.move_to_end(file_idx)
            return self.cache[file_idx]

        with np.load(self.files[file_idx]) as data:
            observations = data["obs"]

        self.cache[file_idx] = observations

        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)

        return observations

    def __getitem__(self, idx):
        file_idx, frame_idx = self.index[idx]

        observations = self.load_episode(file_idx)

        frame = observations[frame_idx].copy()

        # HWC -> CHW
        frame = torch.from_numpy(frame)
        frame = frame.permute(2, 0, 1)

        # Normalize pixels to [0, 1]
        frame = frame.float() / 255.0

        return frame


class EpisodeBatchSampler:
    def __init__(
        self,
        dataset,
        batch_size=100,
        episodes_per_group=4,
        shuffle=True,
        seed=42
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.episodes_per_group = episodes_per_group
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

        self.episode_indices = [
            [] for _ in dataset.files
        ]

        for idx, (file_idx, _) in enumerate(
            dataset.index
        ):
            self.episode_indices[file_idx].append(idx)

    def __iter__(self):
        episode_order = np.arange(
            len(self.episode_indices)
        )

        if self.shuffle:
            self.rng.shuffle(episode_order)

        for start in range(
            0,
            len(episode_order),
            self.episodes_per_group
        ):
            group = episode_order[
                start:start + self.episodes_per_group
            ]

            indices = []

            for episode_idx in group:
                indices.extend(
                    self.episode_indices[episode_idx]
                )

            if self.shuffle:
                self.rng.shuffle(indices)

            for i in range(
                0, len(indices), self.batch_size
            ):
                yield indices[i:i + self.batch_size]

    def __len__(self):
        total = 0

        for start in range(
            0,
            len(self.episode_indices),
            self.episodes_per_group
        ):
            group = self.episode_indices[
                start:start + self.episodes_per_group
            ]

            n_frames = sum(len(g) for g in group)

            total += math.ceil(
                n_frames / self.batch_size
            )

        return total
