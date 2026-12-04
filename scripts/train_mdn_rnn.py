
import argparse
import json
import math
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

from src.mdn_rnn import MDNRNN, mdn_loss
from src.sequence_dataset import (
    LatentSequenceDataset,
    prepare_sequences,
    collate_sequences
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
    chunk_length,
    optimizer=None,
    grad_clip=1.0,
    max_batches=None,
    description="",
    validation_seed=1234
):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_transitions = 0
    total_grad_norm = 0.0
    total_updates = 0
    clipped_updates = 0
    batches_processed = 0

    # Fixed validation randomness across epochs.
    val_generator = torch.Generator()
    val_generator.manual_seed(validation_seed)

    num_batches = len(loader)

    if max_batches is not None:
        num_batches = min(num_batches, max_batches)

    synchronize(device)
    start_time = time.perf_counter()

    progress = tqdm(
        loader,
        total=num_batches,
        desc=description,
        leave=True
    )

    with torch.set_grad_enabled(training):

        for batch_index, (mu, logvar, action, mask) in enumerate(progress):

            if batch_index >= num_batches:
                break

            if training:
                mu = mu.to(device)
                logvar = logvar.to(device)
                action = action.to(device)

                z_input, action_input, target = prepare_sequences(
                    mu, logvar, action
                )

            else:
                # Sample on CPU using a dedicated generator.
                # This keeps validation samples reproducible.
                epsilon = torch.randn(
                    mu.shape,
                    generator=val_generator,
                    dtype=mu.dtype
                )

                z = mu + torch.exp(0.5 * logvar) * epsilon

                z_input = z[:, :-1].to(device)
                action_input = action[:, :-1].to(device)
                target = z[:, 1:].to(device)

            batch_size, seq_len, _ = z_input.shape

            # Reset memory at the beginning of each
            # batch of independent episodes.
            hidden = model.initial_state(batch_size)

            for start in range(0, seq_len, chunk_length):

                end = min(start + chunk_length, seq_len)

                z_chunk = z_input[:, start:end]
                action_chunk = action_input[:, start:end]
                target_chunk = target[:, start:end]

                mask_chunk = mask[:, start:end]
                transitions = int(mask_chunk.sum().item())

                if transitions == 0:
                    continue

                mask_chunk = mask_chunk.to(device)


                if training:
                    optimizer.zero_grad(set_to_none=True)

                logits, means, log_stds, hidden = model(
                    z_chunk,
                    action_chunk,
                    hidden
                )

                loss = mdn_loss(
                    logits[mask_chunk],
                    means[mask_chunk],
                    log_stds[mask_chunk],
                    target_chunk[mask_chunk]
                )

                loss_value = loss.detach().item()

                if not math.isfinite(loss_value):
                    raise RuntimeError(
                        f"Non-finite loss at batch "
                        f"{batch_index}, chunk {start}"
                    )

                if training:
                    loss.backward()

                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=grad_clip,
                        error_if_nonfinite=True
                    )

                    optimizer.step()

                    grad_norm_value = grad_norm.item()

                    total_grad_norm += grad_norm_value
                    total_updates += 1

                    if grad_norm_value > grad_clip:
                        clipped_updates += 1

                # Carry memory forward, but truncate
                # the previous computational graph.
                hidden = tuple(
                    state.detach() for state in hidden
                )

                # transitions = batch_size * (end - start)

                total_loss += loss_value * transitions
                total_transitions += transitions

            batches_processed += 1

            elapsed = time.perf_counter() - start_time

            progress.set_postfix(
                nll=f"{total_loss / total_transitions:.4f}",
                tps=f"{total_transitions / elapsed:,.0f}"
            )

    synchronize(device)
    elapsed = time.perf_counter() - start_time

    return {
        "loss": total_loss / total_transitions,
        "transitions": total_transitions,
        "batches": batches_processed,
        "updates": total_updates,
        "seconds": elapsed,
        "transitions_per_second": total_transitions / elapsed,
        "mean_grad_norm": (
            total_grad_norm / total_updates
            if total_updates else None
        ),
        "clipped_fraction": (
            clipped_updates / total_updates
            if total_updates else None
        )
    }


def save_loss_curves(history, output_path):

    epochs = [entry["epoch"] for entry in history]

    train_loss = [
        entry["train"]["loss"] for entry in history
    ]

    val_loss = [
        entry["val"]["loss"] for entry in history
    ]

    grad_norm = [
        entry["train"]["mean_grad_norm"]
        for entry in history
    ]

    clipped_fraction = [
        100 * entry["train"]["clipped_fraction"]
        for entry in history
    ]

    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4)
    )

    axes[0].plot(
        epochs, train_loss, "o-",
        label="Training"
    )

    axes[0].plot(
        epochs, val_loss, "o-",
        label="Validation"
    )

    axes[0].set_title("Negative Log-Likelihood")
    axes[0].set_ylabel("NLL per latent dimension")
    axes[0].legend()

    axes[1].plot(epochs, grad_norm, "o-")
    axes[1].set_title("Mean Gradient Norm")
    axes[1].set_ylabel("Pre-clipping gradient norm")

    axes[2].plot(epochs, clipped_fraction, "o-")
    axes[2].set_title("Gradient Clipping Frequency")
    axes[2].set_ylabel("Clipped updates (%)")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_checkpoint(checkpoint, path):

    temporary_path = path.with_suffix(".tmp")

    torch.save(checkpoint, temporary_path)

    temporary_path.replace(path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir", default="data/series"
    )

    parser.add_argument(
        "--epochs", type=int, default=20
    )

    parser.add_argument(
        "--batch-size", type=int, default=32
    )

    parser.add_argument(
        "--chunk-length", type=int, default=100
    )

    parser.add_argument(
        "--lr", type=float, default=0.001
    )

    parser.add_argument(
        "--grad-clip", type=float, default=1.0
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--benchmark-batches", type=int, default=0
    )

    parser.add_argument(
        "--model-dir", default="models/mdn_rnn"
    )

    parser.add_argument(
        "--results-dir", default="results/mdn_rnn"
    )

    parser.add_argument(
        "--resume", default=None
    )

    args = parser.parse_args()

    if min(
        args.epochs,
        args.batch_size,
        args.chunk_length
    ) <= 0:
        raise ValueError(
            "Epochs, batch size and chunk length "
            "must be positive"
        )

    if args.lr <= 0 or args.grad_clip <= 0:
        raise ValueError(
            "Learning rate and gradient clip "
            "must be positive"
        )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = get_device()

    model_dir = Path(args.model_dir)
    results_dir = Path(args.results_dir)

    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = LatentSequenceDataset(
        data_dir=args.data_dir,
        split="train"
    )

    val_dataset = LatentSequenceDataset(
        data_dir=args.data_dir,
        split="val"
    )

    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=train_generator,
        collate_fn=collate_sequences
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_sequences
    )

    model = MDNRNN().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    history = []
    start_epoch = 1
    best_val_loss = float("inf")

    if args.resume is not None:

        checkpoint = torch.load(
            args.resume,
            map_location="cpu",
            weights_only=False
        )

        previous_config = checkpoint["config"]

        for key in (
            "batch_size",
            "chunk_length",
            "lr",
            "grad_clip",
            "seed",
            "vae_checkpoint_sha256"
        ):
            current_value = (
                train_dataset.metadata["checkpoint_sha256"]
                if key == "vae_checkpoint_sha256"
                else getattr(args, key)
            )

            if previous_config[key] != current_value:
                raise ValueError(
                    f"Resume configuration mismatch: {key}"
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

        train_generator.set_state(
            checkpoint["train_generator_state"]
        )

        print("Resuming from epoch:", start_epoch)

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    config = {
        **vars(args),
        "device": str(device),
        "latent_dim": 32,
        "action_dim": 3,
        "hidden_dim": 256,
        "num_mixtures": 5,
        "parameter_count": parameter_count,
        "train_episodes": len(train_dataset),
        "val_episodes": len(val_dataset),
        "vae_checkpoint_sha256": (
            train_dataset.metadata["checkpoint_sha256"]
        ),
        "validation_seed": 1234
    }

    print("\nMDN-RNN TRAINING")
    print("-" * 45)
    print("Device:", device)
    print("Parameters:", f"{parameter_count:,}")
    print("Training episodes:", len(train_dataset))
    print("Validation episodes:", len(val_dataset))
    print("Batch size:", args.batch_size)
    print("Batches per epoch:", len(train_loader))
    print("TBPTT chunk length:", args.chunk_length)
    print("Learning rate:", args.lr)
    print("Gradient clipping:", args.grad_clip)
    print("Epochs:", args.epochs)

    # Benchmark mode: no trained checkpoints are saved.
    if args.benchmark_batches > 0:

        print("\nWARMUP")

        run_epoch(
            model,
            train_loader,
            device,
            args.chunk_length,
            optimizer=optimizer,
            grad_clip=args.grad_clip,
            max_batches=2,
            description="Warmup"
        )

        print("\nTRAINING BENCHMARK")

        train_stats = run_epoch(
            model,
            train_loader,
            device,
            args.chunk_length,
            optimizer=optimizer,
            grad_clip=args.grad_clip,
            max_batches=args.benchmark_batches,
            description="Benchmark train"
        )

        print("\nVALIDATION BENCHMARK")

        val_stats = run_epoch(
            model,
            val_loader,
            device,
            args.chunk_length,
            max_batches=3,
            description="Benchmark val"
        )

        train_transitions = (
            train_dataset.metadata["transitions"]
            * len(train_dataset)
            / train_dataset.metadata["episodes"]
        )

        val_transitions = (
            val_dataset.metadata["transitions"]
            * len(val_dataset)
            / val_dataset.metadata["episodes"]
        )

        estimated_epoch_seconds = (
            train_transitions
            / train_stats["transitions_per_second"]
            + val_transitions
            / val_stats["transitions_per_second"]
        )

        print("\nBENCHMARK RESULTS")
        print("-" * 45)

        print(
            "Training NLL:",
            f"{train_stats['loss']:.4f}"
        )

        print(
            "Validation NLL:",
            f"{val_stats['loss']:.4f}"
        )

        print(
            "Training transitions/sec:",
            f"{train_stats['transitions_per_second']:,.1f}"
        )

        print(
            "Validation transitions/sec:",
            f"{val_stats['transitions_per_second']:,.1f}"
        )

        print(
            "Mean gradient norm:",
            f"{train_stats['mean_grad_norm']:.4f}"
        )

        print(
            "Clipped updates:",
            f"{100 * train_stats['clipped_fraction']:.1f}%"
        )

        print(
            "Estimated minutes/epoch:",
            f"{estimated_epoch_seconds / 60:.2f}"
        )

        print(
            "Estimated total hours:",
            f"{estimated_epoch_seconds * args.epochs / 3600:.2f}"
        )

        print("\nNo checkpoints saved.")

        return

    # Full training.
    with open(results_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    training_start = time.perf_counter()

    for epoch in range(start_epoch, args.epochs + 1):

        print(f"\nEPOCH {epoch}/{args.epochs}")

        train_stats = run_epoch(
            model,
            train_loader,
            device,
            args.chunk_length,
            optimizer=optimizer,
            grad_clip=args.grad_clip,
            description="Train"
        )

        val_stats = run_epoch(
            model,
            val_loader,
            device,
            args.chunk_length,
            description="Validation"
        )

        history.append({
            "epoch": epoch,
            "train": train_stats,
            "val": val_stats
        })

        improved = val_stats["loss"] < best_val_loss

        if improved:
            best_val_loss = val_stats["loss"]

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "best_val_loss": best_val_loss,
            "config": config,
            "train_generator_state": (
                train_generator.get_state()
            )
        }

        save_checkpoint(
            checkpoint,
            model_dir / f"epoch_{epoch:03d}.pt"
        )

        save_checkpoint(
            checkpoint,
            model_dir / "latest.pt"
        )

        if improved:

            save_checkpoint(
                checkpoint,
                model_dir / "best.pt"
            )

            print("New best validation checkpoint")

        with open(results_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

        save_loss_curves(
            history,
            results_dir / "loss_curves.png"
        )

        elapsed = time.perf_counter() - training_start

        print("\nEPOCH SUMMARY")
        print(
            "Training NLL:",
            f"{train_stats['loss']:.4f}"
        )

        print(
            "Validation NLL:",
            f"{val_stats['loss']:.4f}"
        )

        print(
            "Mean gradient norm:",
            f"{train_stats['mean_grad_norm']:.4f}"
        )

        print(
            "Clipped updates:",
            f"{100 * train_stats['clipped_fraction']:.1f}%"
        )

        print(
            "Optimizer updates:",
            train_stats["updates"]
        )

        print(
            "Epoch duration:",
            f"{(train_stats['seconds'] + val_stats['seconds']) / 60:.2f} min"
        )

        print(
            "Total elapsed:",
            f"{elapsed / 60:.2f} min"
        )

    elapsed = time.perf_counter() - training_start

    print("\nTRAINING COMPLETE")
    print("-" * 45)

    print(
        "Best validation NLL:",
        f"{best_val_loss:.4f}"
    )

    print(
        "Elapsed hours:",
        f"{elapsed / 3600:.2f}"
    )

    print("Best model:", model_dir / "best.pt")
    print("Results:", results_dir)


if __name__ == "__main__":
    main()
