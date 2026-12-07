
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from skimage.metrics import structural_similarity
from tqdm import tqdm

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.dream_env import DreamEnvironment
from src.prediction import predict_next


HORIZONS = [1, 5, 10, 25, 50, 100, 250, 500]


@torch.inference_mode()
def decode(model, z):

    images = model.vae.decode(z)

    return (
        images.permute(0, 2, 3, 1)
        .clamp(0, 1)
        .cpu()
        .numpy()
    )


def load_episodes(
    data_dir,
    series_dir,
    count,
    seed,
    required_frames
):

    with open(series_dir / "metadata.json") as f:
        metadata = json.load(f)

    rng = np.random.default_rng(seed)

    files = rng.permutation(
        metadata["val_files"]
    )

    observations = []
    means = []
    logvars = []
    actions = []
    names = []
    policies = []

    for filename in files:

        with np.load(
            series_dir / filename,
            allow_pickle=False
        ) as latent_data:

            if len(latent_data["mu"]) < required_frames:
                continue

            means.append(
                latent_data["mu"][:required_frames]
                .astype(np.float32)
            )

            logvars.append(
                latent_data["logvar"][:required_frames]
                .astype(np.float32)
            )

            actions.append(
                latent_data["action"][:required_frames]
                .astype(np.float32)
            )

            policies.append(
                str(latent_data["policy"].item())
            )

        with np.load(
            data_dir / filename,
            allow_pickle=False
        ) as raw_data:

            observations.append(
                raw_data["obs"][:required_frames]
            )

        names.append(str(filename))

        if len(names) == count:
            break

    if not names:
        raise RuntimeError(
            "No eligible validation episodes found"
        )

    return {
        "observations": np.stack(observations),
        "mu": np.stack(means),
        "logvar": np.stack(logvars),
        "actions": np.stack(actions),
        "names": names,
        "policies": policies
    }


def calculate_metrics(prediction, actual):

    difference = prediction - actual

    rmse = float(
        np.sqrt(np.mean(difference ** 2))
    )

    ssim = float(
        structural_similarity(
            actual,
            prediction,
            channel_axis=-1,
            data_range=1.0
        )
    )

    return rmse, ssim


def record_metrics(
    rows,
    method,
    temperature,
    trial,
    horizon,
    predictions,
    actual,
    names,
    policies,
    latent_predictions=None,
    latent_targets=None
):

    for i, name in enumerate(names):

        rmse, ssim = calculate_metrics(
            predictions[i],
            actual[i]
        )

        latent_rmse = None

        if latent_predictions is not None:

            latent_rmse = float(
                np.sqrt(
                    np.mean(
                        (
                            latent_predictions[i]
                            - latent_targets[i]
                        ) ** 2
                    )
                )
            )

        rows.append({
            "episode": name,
            "policy": policies[i],
            "method": method,
            "temperature": temperature,
            "trial": trial,
            "horizon": horizon,
            "seconds": horizon / 50.0,
            "rmse": rmse,
            "ssim": ssim,
            "latent_rmse": latent_rmse
        })


@torch.inference_mode()
def evaluate(
    model,
    data,
    warmup,
    temperatures,
    trials,
    seed,
    capture_episodes=None, 
    capture_dir=None,
    example_index=0
):

    device = model.device

    torch.manual_seed(seed)

    mu = torch.from_numpy(
        data["mu"]
    ).to(device)

    logvar = torch.from_numpy(
        data["logvar"]
    ).to(device)

    actions = torch.from_numpy(
        data["actions"]
    ).to(device)

    # Use the same sampled actual latents for
    # every method and every temperature.
    actual_z = model.vae.reparameterize(
        mu, logvar
    )

    batch_size = actual_z.shape[0]

    observations = data["observations"]

    names = data["names"]
    policies = data["policies"]

    rows = []
    examples = {}

    capture_episodes = set(capture_episodes or [])

    capture_indices = [
        i for i, name in enumerate(names)
        if name in capture_episodes
    ]

    if capture_indices:
        capture_dir = Path(capture_dir)
        capture_dir.mkdir(parents=True, exist_ok=True)

    hidden = model.rnn.initial_state(
        batch_size
    )

    # Teacher-forced warmup using frames
    # 0 through warmup - 1.
    _, _, _, hidden = model.rnn(
        actual_z[:, :warmup],
        actions[:, :warmup],
        hidden
    )

    initial_z = actual_z[:, warmup]

    initial_hidden = tuple(
        state.clone()
        for state in hidden
    )

    persistence = (
        observations[:, warmup]
        .astype(np.float32) / 255.0
    )

    # Reference observations and VAE reconstructions.
    for horizon in HORIZONS:

        index = warmup + horizon

        actual = (
            observations[:, index]
            .astype(np.float32) / 255.0
        )

        reconstruction = decode(
            model,
            actual_z[:, index]
        )

        record_metrics(
            rows,
            "persistence",
            None,
            0,
            horizon,
            persistence,
            actual,
            names,
            policies
        )

        record_metrics(
            rows,
            "vae_reconstruction",
            None,
            0,
            horizon,
            reconstruction,
            actual,
            names,
            policies
        )

        examples.setdefault(
            horizon, {}
        )

        examples[horizon]["Reality"] = actual[example_index]

        examples[horizon]["Persistence"] = (
            persistence[example_index]
        )

        examples[horizon]["VAE"] = (
            reconstruction[example_index]
        )

    # Teacher-forced one-step predictions.
    hidden = tuple(
        state.clone()
        for state in initial_hidden
    )

    for step in tqdm(
        range(1, max(HORIZONS) + 1),
        desc="Teacher forcing"
    ):

        t = warmup + step - 1

        predicted_z, hidden = predict_next(
            model.rnn,
            actual_z[:, t],
            actions[:, t],
            hidden,
            temperature=1.0,
            method="mixture_mean"
        )

        if step not in HORIZONS:
            continue

        actual = (
            observations[:, t + 1]
            .astype(np.float32) / 255.0
        )

        predicted = decode(
            model, predicted_z
        )

        record_metrics(
            rows,
            "teacher_forced_mean",
            1.0,
            0,
            step,
            predicted,
            actual,
            names,
            policies,
            predicted_z.cpu().numpy(),
            mu[:, t + 1].cpu().numpy()
        )

        examples[step]["One-step"] = (
            predicted[example_index]
        )

    # Autoregressive evaluation configurations.
    configurations = [
        ("mixture_mean", 1.0, 0),
        ("component_mean", 1.0, 0)
    ]

    for temperature in temperatures:

        for trial in range(trials):

            configurations.append(
                (
                    "stochastic",
                    temperature,
                    trial
                )
            )

    for method, temperature, trial in configurations:

        torch.manual_seed(
            seed + 1000 + trial
        )

        z = initial_z.clone()

        capture = bool(capture_indices) and trial == 0

        trajectory = []

        if capture:
            trajectory.append(
                z[capture_indices].cpu().numpy().copy()
            )

        hidden = tuple(
            state.clone()
            for state in initial_hidden
        )

        label = (
            f"{method} | T={temperature:.2f}"
            f" | trial={trial}"
        )

        for step in tqdm(
            range(1, max(HORIZONS) + 1),
            desc=label,
            leave=False
        ):

            t = warmup + step - 1

            z, hidden = predict_next(
                model.rnn,
                z,
                actions[:, t],
                hidden,
                temperature=temperature,
                method=method
            )

            if capture:
                trajectory.append(
                    z[capture_indices].cpu().numpy().copy()
                )

            if step not in HORIZONS:
                continue

            actual = (
                observations[:, t + 1]
                .astype(np.float32) / 255.0
            )

            predicted = decode(model, z)

            record_metrics(
                rows,
                method,
                temperature,
                trial,
                step,
                predicted,
                actual,
                names,
                policies,
                z.cpu().numpy(),
                mu[:, t + 1].cpu().numpy()
            )

            if trial == 0:

                if method == "stochastic":

                    example_label = (
                        f"Dream T={temperature:.1f}"
                    )

                else:

                    example_label = method

                examples[step][example_label] = (
                    predicted[example_index]
                )
        if capture:
            captured_z = np.stack(trajectory, axis=0)

            for j, i in enumerate(capture_indices):

                output_path = capture_dir / (
                    f"{Path(names[i]).stem}"
                    f"_{method}"
                    f"_temp_{temperature:.2f}"
                    f"_trial_{trial}.npz"
                )

                np.savez_compressed(
                    output_path,
                    z=captured_z[:, j],
                    observations=observations[
                        i, warmup:warmup + max(HORIZONS) + 1
                    ],
                    episode=names[i],
                    policy=policies[i],
                    method=method,
                    temperature=temperature,
                    trial=trial,
                    warmup=warmup,
                    seed=seed
                )    
    return rows, examples


def summarize(rows):

    groups = {}

    for row in rows:

        key = (
            row["method"],
            row["temperature"],
            row["horizon"]
        )

        groups.setdefault(
            key, []
        ).append(row)

    summary = []

    for key, group in groups.items():

        method, temperature, horizon = key

        rmse = np.array([
            row["rmse"] for row in group
        ])

        ssim = np.array([
            row["ssim"] for row in group
        ])

        latent = [
            row["latent_rmse"]
            for row in group
            if row["latent_rmse"] is not None
        ]

        summary.append({
            "method": method,
            "temperature": temperature,
            "horizon": horizon,
            "seconds": horizon / 50.0,
            "count": len(group),
            "mean_rmse": float(rmse.mean()),
            "std_rmse": float(rmse.std()),
            "mean_ssim": float(ssim.mean()),
            "std_ssim": float(ssim.std()),
            "mean_latent_rmse": (
                float(np.mean(latent))
                if latent else None
            )
        })

    return summary


def save_csv(rows, path):

    with open(path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def plot_metrics(summary, output_dir):

    configurations = {}

    for row in summary:

        key = (
            row["method"],
            row["temperature"]
        )

        configurations.setdefault(
            key, []
        ).append(row)

    colors = {
        "persistence": "#777777",
        "vae_reconstruction": "#2ca02c",
        "teacher_forced_mean": "#1f77b4",
        "mixture_mean": "#9467bd",
        "component_mean": "#8c564b"
    }

    temperature_colors = plt.cm.plasma(
        np.linspace(0.1, 0.85, 5)
    )

    stochastic_index = 0

    styles = {}

    for key in configurations:

        method, temperature = key

        if method == "stochastic":

            styles[key] = (
                temperature_colors[
                    stochastic_index
                    % len(temperature_colors)
                ],
                "-"
            )

            stochastic_index += 1

        else:

            styles[key] = (
                colors.get(method),
                "--"
            )

    for metric, ylabel in [
        ("mean_rmse", "Pixel RMSE (lower is better)"),
        ("mean_ssim", "SSIM (higher is better)"),
        (
            "mean_latent_rmse",
            "Latent RMSE (lower is better)"
        )
    ]:

        fig, ax = plt.subplots(
            figsize=(11, 6)
        )

        for key, values in configurations.items():

            values = sorted(
                values,
                key=lambda row: row["horizon"]
            )

            values = [
                row for row in values
                if row[metric] is not None
            ]

            if not values:
                continue

            method, temperature = key

            label = method.replace("_", " ")

            if method == "stochastic":
                label += f" (T={temperature})"

            color, linestyle = styles[key]

            ax.plot(
                [row["seconds"] for row in values],
                [row[metric] for row in values],
                marker="o",
                markersize=4,
                color=color,
                linestyle=linestyle,
                label=label
            )

        ax.set_xscale("log")
        ax.set_xlabel("Prediction horizon (seconds)")
        ax.set_ylabel(ylabel)
        ax.set_title(
            "World Model Prediction-Horizon Evaluation"
        )

        ax.grid(
            True, alpha=0.2
        )

        ax.legend(
            fontsize=9,
            ncol=2
        )

        fig.tight_layout()

        fig.savefig(
            output_dir / f"{metric}.png",
            dpi=180
        )

        plt.close(fig)


def plot_examples(examples, output_dir):

    labels = list(
        examples[HORIZONS[0]].keys()
    )

    fig, axes = plt.subplots(
        len(labels),
        len(HORIZONS),
        figsize=(14, 1.65 * len(labels)),
        squeeze=False
    )

    for col, horizon in enumerate(HORIZONS):

        for row, label in enumerate(labels):

            ax = axes[row, col]

            ax.imshow(
                examples[horizon][label]
            )

            ax.set_xticks([])
            ax.set_yticks([])

            if row == 0:

                ax.set_title(
                    f"{horizon} frames\n"
                    f"{horizon / 50:.2f}s",
                    fontsize=9
                )

            if col == 0:

                ax.set_ylabel(
                    label,
                    fontsize=9,
                    rotation=0,
                    ha="right",
                    va="center"
                )

    fig.suptitle(
        "Prediction Quality Across Time Horizons",
        fontsize=15
    )

    fig.tight_layout()

    fig.savefig(
        output_dir / "visual_comparison.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes", type=int, default=50
    )

    parser.add_argument(
        "--warmup", type=int, default=100
    )

    parser.add_argument(
        "--trials", type=int, default=3
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--temperatures",
        type=float,
        nargs="+",
        default=[0.1, 0.5, 0.8, 1.0, 2.0]
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/record")
    )

    parser.add_argument(
        "--series-dir",
        type=Path,
        default=Path("data/series")
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/dynamics/baseline")
    )

    parser.add_argument(
        "--vae-checkpoint",
        default="models/vae/best.pt"
    )

    parser.add_argument(
        "--rnn-checkpoint",
        default="models/mdn_rnn/best.pt"
    )

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    start = time.perf_counter()

    model = DreamEnvironment(
        vae_checkpoint=args.vae_checkpoint,
        rnn_checkpoint=args.rnn_checkpoint,
        initial_z_path=args.series_dir / "initial_z.npz"
    )

    required_frames = (
        args.warmup + max(HORIZONS) + 1
    )

    data = load_episodes(
        args.data_dir,
        args.series_dir,
        args.episodes,
        args.seed,
        required_frames
    )

    print("\nDYNAMICS EVALUATION")
    print("-" * 50)
    print("Device:", model.device)
    print("Episodes:", len(data["names"]))
    print("Warmup frames:", args.warmup)
    print("Horizons:", HORIZONS)
    print("Temperatures:", args.temperatures)
    print("Stochastic trials:", args.trials)

    print("\nPolicy composition:")

    for policy in sorted(set(data["policies"])):

        print(
            policy,
            data["policies"].count(policy)
        )

    rows, examples = evaluate(
        model,
        data,
        args.warmup,
        args.temperatures,
        args.trials,
        args.seed
    )

    summary = summarize(rows)

    save_csv(
        rows,
        args.output_dir / "per_episode_metrics.csv"
    )

    save_csv(
        summary,
        args.output_dir / "summary.csv"
    )

    plot_metrics(
        summary, args.output_dir
    )

    plot_examples(
        examples, args.output_dir
    )

    elapsed = time.perf_counter() - start

    config = {
        "episodes": len(data["names"]),
        "episode_files": data["names"],
        "policies": data["policies"],
        "warmup": args.warmup,
        "horizons": HORIZONS,
        "temperatures": args.temperatures,
        "trials": args.trials,
        "seed": args.seed,
        "device": str(model.device),
        "vae_checkpoint": args.vae_checkpoint,
        "rnn_checkpoint": args.rnn_checkpoint,
        "elapsed_seconds": elapsed
    }

    with open(
        args.output_dir / "config.json", "w"
    ) as f:

        json.dump(
            config, f, indent=2
        )

    print("\nEVALUATION COMPLETE")
    print("Metric records:", len(rows))
    print("Elapsed seconds:", round(elapsed, 2))
    print("Results:", args.output_dir)

    print("\nSELECTED RESULTS")

    for row in summary:

        if row["horizon"] not in [1, 50, 500]:
            continue

        temperature = row["temperature"]

        temp_label = (
            f"T={temperature:.1f}"
            if temperature is not None
            else ""
        )

        print(
            f"{row['method']:24s} "
            f"{temp_label:8s} "
            f"h={row['horizon']:3d} "
            f"RMSE={row['mean_rmse']:.4f} "
            f"SSIM={row['mean_ssim']:.4f}"
        )


if __name__ == "__main__":
    main()
