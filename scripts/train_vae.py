
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.vae import ConvVAE, vae_loss
from src.dataset import (
    FrameDataset,
    EpisodeBatchSampler,
    split_episodes
)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def run_epoch(
    model,
    loader,
    device,
    optimizer=None,
    max_batches=None,
    description=""
):
    training = optimizer is not None
    model.train(training)

    totals = np.zeros(3)
    n_samples = 0
    n_batches = 0

    synchronize(device)
    start = time.perf_counter()

    total_batches = len(loader)

    if max_batches is not None:
        total_batches = min(
            total_batches, max_batches
        )

    progress = tqdm(
        loader,
        total=total_batches,
        desc=description
    )

    with torch.set_grad_enabled(training):
        for batch in progress:
            x = batch.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            reconstruction, mu, logvar, z = model(x)

            loss, recon_loss, kl_loss = vae_loss(
                reconstruction,
                x,
                mu,
                logvar
            )

            if training:
                loss.backward()
                optimizer.step()

            batch_size = x.shape[0]

            values = torch.stack([
                loss.detach(),
                recon_loss.detach(),
                kl_loss.detach()
            ]).cpu().numpy()

            totals += values * batch_size
            n_samples += batch_size
            n_batches += 1

            averages = totals / n_samples

            progress.set_postfix(
                loss=f"{averages[0]:.2f}",
                recon=f"{averages[1]:.2f}",
                kl=f"{averages[2]:.2f}"
            )

            if (
                max_batches is not None
                and n_batches >= max_batches
            ):
                break

    progress.close()

    synchronize(device)
    elapsed = time.perf_counter() - start

    averages = totals / n_samples

    return {
        "loss": float(averages[0]),
        "reconstruction": float(averages[1]),
        "kl": float(averages[2]),
        "seconds": elapsed,
        "samples": n_samples,
        "batches": n_batches,
        "samples_per_second": n_samples / elapsed
    }


@torch.no_grad()
def save_reconstructions(
    model,
    images,
    device,
    output_path
):
    model.eval()

    x = images.to(device)

    mu, logvar = model.encode(x)

    # Deterministic reconstruction using latent mean
    reconstructed = model.decode(mu)

    originals = (
        x.cpu()
        .permute(0, 2, 3, 1)
        .numpy()
    )

    reconstructions = (
        reconstructed.cpu()
        .permute(0, 2, 3, 1)
        .numpy()
    )

    n = len(originals)

    fig, axes = plt.subplots(
        2, n,
        figsize=(1.5 * n, 3.4),
        squeeze=False
    )

    for i in range(n):
        axes[0, i].imshow(originals[i])
        axes[1, i].imshow(reconstructions[i])

        axes[0, i].axis("off")
        axes[1, i].axis("off")

    axes[0, 0].set_title(
        "Original", loc="left"
    )

    axes[1, 0].set_title(
        "Reconstructed", loc="left"
    )

    plt.tight_layout()
    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )
    plt.close(fig)


def save_loss_curves(history, output_path):
    epochs = [
        entry["epoch"] for entry in history
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 3.8)
    )

    metrics = [
        ("loss", "Total VAE Loss"),
        ("reconstruction", "Reconstruction Loss"),
        ("kl", "KL Loss")
    ]

    for ax, (key, title) in zip(axes, metrics):
        train_values = [
            entry["train"][key]
            for entry in history
        ]

        val_values = [
            entry["val"][key]
            for entry in history
        ]

        ax.plot(
            epochs, train_values,
            marker="o", label="Training"
        )

        ax.plot(
            epochs, val_values,
            marker="o", label="Validation"
        )

        if key == "kl":
            ax.axhline(
                16,
                linestyle="--",
                color="gray",
                label="KL floor"
            )

        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(alpha=0.2)
        ax.legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir", default="data/record"
    )

    parser.add_argument(
        "--epochs", type=int, default=10
    )

    parser.add_argument(
        "--batch-size", type=int, default=100
    )

    parser.add_argument(
        "--lr", type=float, default=1e-4
    )

    parser.add_argument(
        "--frame-stride", type=int, default=5
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--benchmark-batches",
        type=int,
        default=0
    )

    parser.add_argument(
        "--model-dir", default="models/vae"
    )

    parser.add_argument(
        "--results-dir", default="results/vae"
    )

    parser.add_argument(
        "--resume", default=None
    )

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = get_device()

    model_dir = Path(args.model_dir)
    results_dir = Path(args.results_dir)

    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_files, val_files = split_episodes(
        args.data_dir,
        seed=args.seed
    )

    train_dataset = FrameDataset(
        train_files,
        frame_stride=args.frame_stride
    )

    val_dataset = FrameDataset(
        val_files,
        frame_stride=args.frame_stride
    )

    train_sampler = EpisodeBatchSampler(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed
    )

    val_sampler = EpisodeBatchSampler(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        num_workers=0
    )

    model = ConvVAE(latent_dim=32).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    history = []
    start_epoch = 1
    best_val_loss = float("inf")

    if args.resume:
        checkpoint = torch.load(
            args.resume,
            map_location=device,
            weights_only=False
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        history = checkpoint["history"]
        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint["best_val_loss"]

        if "sampler_state" in checkpoint:
            train_sampler.rng.bit_generator.state = (
                checkpoint["sampler_state"]
            )

    print("\nVAE TRAINING CONFIGURATION")
    print("-" * 45)
    print("Device:", device)
    print("Training episodes:", len(train_files))
    print("Validation episodes:", len(val_files))
    print("Training frames:", len(train_dataset))
    print("Validation frames:", len(val_dataset))
    print("Frame stride:", args.frame_stride)
    print("Batch size:", args.batch_size)
    print("Learning rate:", args.lr)
    print("Epochs:", args.epochs)
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Parameters:", f"{sum(p.numel() for p in model.parameters()):,}")

    # Short benchmark without saving model weights
    if args.benchmark_batches > 0:
        print("\nGPU warmup...")

        run_epoch(
            model,
            train_loader,
            device,
            optimizer=optimizer,
            max_batches=5,
            description="Warmup"
        )

        print("\nTraining benchmark...")

        train_stats = run_epoch(
            model,
            train_loader,
            device,
            optimizer=optimizer,
            max_batches=args.benchmark_batches,
            description="Benchmark train"
        )

        val_stats = run_epoch(
            model,
            val_loader,
            device,
            max_batches=min(
                20, args.benchmark_batches
            ),
            description="Benchmark validation"
        )

        train_epoch_seconds = (
            len(train_dataset)
            / train_stats["samples_per_second"]
        )

        val_epoch_seconds = (
            len(val_dataset)
            / val_stats["samples_per_second"]
        )

        epoch_seconds = (
            train_epoch_seconds + val_epoch_seconds
        )

        print("\nBENCHMARK RESULTS")
        print("-" * 45)

        print(
            "Training samples/sec:",
            f'{train_stats["samples_per_second"]:.1f}'
        )

        print(
            "Validation samples/sec:",
            f'{val_stats["samples_per_second"]:.1f}'
        )

        print(
            "Estimated minutes per epoch:",
            f"{epoch_seconds / 60:.2f}"
        )

        print(
            "Estimated total training hours:",
            f"{epoch_seconds * args.epochs / 3600:.2f}"
        )

        print("\nBenchmark complete.")
        print("No model checkpoint was saved.")

        return

    # Save the episode split and training settings
    config = vars(args).copy()

    config["device"] = str(device)
    config["train_files"] = [
        p.name for p in train_files
    ]
    config["val_files"] = [
        p.name for p in val_files
    ]

    with open(
        results_dir / "config.json", "w"
    ) as f:
        json.dump(config, f, indent=2)

    # Fixed validation observations for comparisons
    rng = np.random.default_rng(args.seed)

    sample_indices = rng.choice(
        len(val_dataset),
        size=min(8, len(val_dataset)),
        replace=False
    )

    fixed_images = torch.stack([
        val_dataset[int(i)]
        for i in sample_indices
    ])

    if not args.resume:
        save_reconstructions(
            model,
            fixed_images,
            device,
            results_dir / "reconstruction_epoch_000.png"
        )

    training_start = time.perf_counter()

    for epoch in range(
        start_epoch, args.epochs + 1
    ):
        print(f"\nEpoch {epoch}/{args.epochs}")

        train_stats = run_epoch(
            model,
            train_loader,
            device,
            optimizer=optimizer,
            description="Training"
        )

        val_stats = run_epoch(
            model,
            val_loader,
            device,
            description="Validation"
        )

        history.append({
            "epoch": epoch,
            "train": train_stats,
            "val": val_stats
        })

        improved = (
            val_stats["loss"] < best_val_loss
        )

        if improved:
            best_val_loss = val_stats["loss"]

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "best_val_loss": best_val_loss,
            "config": config,
            "sampler_state": (
                train_sampler.rng.bit_generator.state
            )
        }

        torch.save(
            checkpoint,
            model_dir / f"epoch_{epoch:03d}.pt"
        )

        torch.save(
            checkpoint,
            model_dir / "latest.pt"
        )

        if improved:
            torch.save(
                checkpoint,
                model_dir / "best.pt"
            )

        with open(
            results_dir / "history.json", "w"
        ) as f:
            json.dump(history, f, indent=2)

        save_reconstructions(
            model,
            fixed_images,
            device,
            results_dir
            / f"reconstruction_epoch_{epoch:03d}.png"
        )

        save_loss_curves(
            history,
            results_dir / "loss_curves.png"
        )

        epoch_seconds = (
            train_stats["seconds"]
            + val_stats["seconds"]
        )

        print(
            f'Train loss: {train_stats["loss"]:.4f}'
        )

        print(
            f'Validation loss: {val_stats["loss"]:.4f}'
        )

        print(
            f"Epoch time: {epoch_seconds / 60:.2f} min"
        )

        print(
            f"Estimated remaining time: "
            f"{epoch_seconds * (args.epochs - epoch) / 60:.1f} min"
        )

        if improved:
            print("New best checkpoint saved.")

    elapsed = time.perf_counter() - training_start

    print("\nTRAINING COMPLETE")
    print(f"Elapsed hours: {elapsed / 3600:.2f}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print("Models:", model_dir)
    print("Results:", results_dir)


if __name__ == "__main__":
    main()
