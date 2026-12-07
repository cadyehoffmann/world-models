from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "demo/browser/public/figures"

plt.rcParams.update({
    "figure.facecolor": "#212120",
    "axes.facecolor": "#212120",
    "savefig.facecolor": "#212120",
    "text.color": "#dedbd3",
    "axes.labelcolor": "#dedbd3",
    "xtick.color": "#a09e96",
    "ytick.color": "#a09e96",
    "font.family": "Georgia",
    "font.size": 12,
})

POLICY_COLORS = {
    "smooth": "#8aafce",
    "noisy": "#c9a47e",
    "random": "#8fbea6",
    "recovery": "#b39bd2",
    "extreme": "#d18e8e",
}


def plot_trajectories():
    rng = np.random.default_rng(42)
    groups = defaultdict(list)

    files = sorted(
        (ROOT / "data/record_expanded").glob("*.npz")
    )

    for file in files:
        with np.load(file) as data:
            groups[data["policy"].item()].append(file)

    selected = []

    for policy in POLICY_COLORS:
        selected.extend(
            rng.choice(groups[policy], size=2, replace=False)
        )

    fig, axes = plt.subplots(
        10, 10, figsize=(14, 12)
    )

    for row, file in enumerate(selected):
        with np.load(file) as data:
            obs = data["obs"]
            policy = data["policy"].item()
            seed = data["seed"].item()
            reward = data["reward"].sum()

        indices = np.linspace(
            0, len(obs) - 1, 10, dtype=int
        )

        for col, index in enumerate(indices):
            ax = axes[row, col]

            ax.imshow(obs[index])
            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_color(POLICY_COLORS[policy])
                spine.set_linewidth(1.2)

            if row == 0:
                ax.set_title(
                    f"{col / 9:.0%}",
                    fontsize=13
                )

            if col == 0:
                ax.set_ylabel(
                    f"{policy.capitalize()}\n"
                    f"Seed {seed}\n"
                    f"R = {reward:.1f}",
                    rotation=0,
                    ha="center",
                    va="center",
                    multialignment="center",
                    fontsize=12,
                    color=POLICY_COLORS[policy],
                    labelpad=40
                )

    fig.suptitle(
        "Normalized Episode Progress (%)",
        fontsize=16,
        y=0.99
    )

    fig.tight_layout(
        pad=1.2,
        rect=[0, 0, 1, 0.96]
    )

    destination = OUTPUT / "dataset/mixed_trajectories.png"
    destination.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        destination,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)
    print(f"Saved: {destination}")


def plot_vae_reconstructions():
    import json
    import sys
    import torch

    sys.path.insert(0, str(ROOT))

    from src.vae import ConvVAE

    with open(ROOT / "results/vae/config.json") as f:
        config = json.load(f)

    files = [
        ROOT / config["data_dir"] / name
        for name in config["val_files"]
    ]

    stride = config["frame_stride"]

    rng = np.random.default_rng(config["seed"])

    indices = rng.choice(
        len(files) * (1000 // stride),
        size=8,
        replace=False
    )

    images = []

    for index in indices:
        episode, frame = divmod(
            int(index), 1000 // stride
        )

        with np.load(files[episode]) as data:
            images.append(data["obs"][frame * stride])

    x = (
        torch.tensor(np.stack(images))
        .permute(0, 3, 1, 2)
        .float() / 255.0
    )

    model = ConvVAE(latent_dim=32)

    checkpoint = torch.load(
        ROOT / "models/vae/best.pt",
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.inference_mode():
        mu, _ = model.encode(x)
        reconstructed = model.decode(mu)

    originals = x.permute(0, 2, 3, 1).numpy()
    reconstructions = reconstructed.permute(0, 2, 3, 1).numpy()

    fig, axes = plt.subplots(
        2, 8, figsize=(14, 3.5)
    )

    for col in range(8):
        axes[0, col].imshow(originals[col])
        axes[1, col].imshow(reconstructions[col])

        axes[0, col].set_title(f"Sample {col + 1}", fontsize=13)

        for row in range(2):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_visible(False)

    for row, label in enumerate(["Original", "Reconstructed"]):
        axes[row, 0].set_ylabel(
            label,
            rotation=0,
            ha="right",
            va="center",
            labelpad=12,
            fontsize=12
        )

    fig.tight_layout(pad=1.2)

    destination = OUTPUT / "vae/reconstruction_epoch_010.png"

    fig.savefig(
        destination,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)
    print(f"Saved: {destination}")

def plot_prediction_comparison(episode_id=None, save_to_article=False):
    import json
    import sys

    sys.path.insert(0, str(ROOT))

    from scripts.evaluate_dynamics import (
        load_episodes,
        evaluate,
        HORIZONS
    )
    from src.dream_env import DreamEnvironment

    with open(ROOT / "results/dynamics/expanded/config.json") as f:
        config = json.load(f)

    model = DreamEnvironment(
        vae_checkpoint=str(ROOT / config["vae_checkpoint"]),
        rnn_checkpoint=str(ROOT / config["rnn_checkpoint"]),
        initial_z_path=ROOT / "data/series/initial_z.npz"
    )

    data = load_episodes(
        ROOT / "data/record",
        ROOT / "data/series",
        config["episodes"],
        config["seed"],
        config["warmup"] + max(HORIZONS) + 1
    )

    assert list(data["names"]) == config["episode_files"]

    example_index = 0

    if episode_id is not None:
        episode_name = f"episode_{episode_id:08d}.npz"
        example_index = list(data["names"]).index(episode_name)

    print("Selected episode:", data["names"][example_index])
    print("Driving policy:", data["policies"][example_index])

    _, examples = evaluate(
        model,
        data,
        config["warmup"],
        config["temperatures"],
        config["trials"],
        config["seed"],
        example_index=example_index
    )


    display_labels = {
        "Reality": "Ground Truth",
        "Persistence": "Persistence",
        "VAE": "VAE Reconstruction",
        "One-step": "Teacher-Forced\n(One-Step)",
        "mixture_mean": "AMM\n(τ = 1.0)",
        "component_mean": "ACM\n(AS, τ = 0)",
        "Dream T=0.1": "AS\nτ = 0.1",
        "Dream T=0.5": "AS\nτ = 0.5",
        "Dream T=0.8": "AS\nτ = 0.8",
        "Dream T=1.0": "AS\nτ = 1.0",
        "Dream T=2.0": "AS\nτ = 2.0"
    }

    labels = list(display_labels.keys())

    fig, axes = plt.subplots(
        len(labels),
        len(HORIZONS),
        figsize=(14, 1.45 * len(labels)),
        squeeze=False
    )

    for col, horizon in enumerate(HORIZONS):
        for row, label in enumerate(labels):
            ax = axes[row, col]

            ax.imshow(examples[horizon][label])
            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_visible(False)

            if row == 0:
                ax.set_title(
                    f"{horizon} {'frame' if horizon == 1 else 'frames'}\n"
                    f"{horizon / 50:.2f}s",
                    fontsize=13
                )

            if col == 0:
                ax.set_ylabel(
                    display_labels[label],
                    fontsize=12,
                    rotation=0,
                    ha="right",
                    va="center",
                    multialignment="center",
                    labelpad=12
                )

    fig.tight_layout(pad=1.2)


    if episode_id is None or save_to_article:
        destination = OUTPUT / "dynamics/visual_comparison.png"
    else:
        candidate_dir = ROOT / "results/temperature_comparison/candidates"
        candidate_dir.mkdir(parents=True, exist_ok=True)

        destination = candidate_dir / f"episode_{episode_id:08d}.png"

    fig.savefig(
        destination,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)
    print(f"Saved: {destination}")

if __name__ == "__main__":
    plot_trajectories()
    plot_vae_reconstructions()
    plot_prediction_comparison(10111, save_to_article=True)