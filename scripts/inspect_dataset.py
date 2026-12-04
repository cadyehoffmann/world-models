
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt


files = sorted(
    Path("data/test_mixed").glob("*.npz")
)

rng = np.random.default_rng(42)

groups = defaultdict(list)

for file in files:
    with np.load(file) as data:
        policy = data["policy"].item()
        groups[policy].append(file)

selected = []

for policy in ["smooth", "noisy", "random"]:
    chosen = rng.choice(
        groups[policy],
        size=3,
        replace=False
    )

    selected.extend(chosen)

fig, axes = plt.subplots(
    9, 10, figsize=(11, 8)
)

colors = {
    "smooth": "#3676b5",
    "noisy": "#c58a24",
    "random": "#408b50"
}

for row, file in enumerate(selected):
    with np.load(file) as data:
        obs = data["obs"]
        reward = data["reward"].sum()
        seed = data["seed"].item()
        policy = data["policy"].item()

    indices = np.linspace(
        0, len(obs) - 1, 10, dtype=int
    )

    for col, index in enumerate(indices):
        ax = axes[row, col]

        ax.imshow(obs[index])
        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_color(colors[policy])
            spine.set_linewidth(1.5)

        if row == 0:
            ax.set_title(
                f"t = {index}", fontsize=8
            )

        if col == 0:
            ax.set_ylabel(
                f"{policy.capitalize()}\n"
                f"Seed {seed}\n"
                f"R = {reward:.1f}",
                fontsize=8,
                color=colors[policy]
            )

fig.suptitle(
    "Mixed Policies — Recorded Trajectories",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "results/mixed_trajectories.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close()
