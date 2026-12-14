"""Train a reward/termination head on top of the frozen MDN-RNN.

Required before scripts/train_controller_dream.py: the dream has no reward
signal of its own. See src/dream_reward_model.py for the targets.

Example:
    python scripts/train_dream_reward_model.py
    python scripts/train_dream_reward_model.py --max-batches 5 --epochs 1   # smoke test
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.mdn_rnn import MDNRNN
from src.dream_reward_model import (
    CRASH_REWARD,
    STEP_COST,
    RewardModel,
    RewardSequenceDataset,
    collate_reward_sequences,
    reward_targets
)


def get_device(name):

    if name != "auto":
        return torch.device(name)

    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rnn(path, device):

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    rnn = MDNRNN()
    rnn.load_state_dict(checkpoint["model_state_dict"])
    rnn.to(device).eval()
    rnn.requires_grad_(False)

    return rnn


def run_epoch(
    model,
    rnn,
    loader,
    device,
    crash_weight,
    optimizer=None,
    generator=None,
    max_batches=None
):
    training = optimizer is not None
    model.train(training)

    totals = {
        "progress_se": 0.0,
        "progress_frames": 0,
        "crash_bce": 0.0,
        "frames": 0,
        "crashes": 0,
        "predicted_crashes": 0.0
    }

    predicted_returns = []
    actual_returns = []

    progress_bar = tqdm(
        loader,
        desc="train" if training else "val",
        leave=False
    )

    for batch_index, batch in enumerate(progress_bar):

        if max_batches is not None and batch_index >= max_batches:
            break

        mu, logvar, action, reward, done, mask = (
            tensor.to(device) for tensor in batch
        )

        # Sample posterior latents, as during M training. Validation uses
        # a fixed generator so its loss is comparable across epochs.
        epsilon = torch.randn(
            mu.shape, generator=generator
        ).to(device) if generator is not None else torch.randn_like(mu)

        z = mu + torch.exp(0.5 * logvar) * epsilon

        with torch.no_grad():
            # LSTM output at step t is h_{t+1}: memory after (z_t, a_t).
            rnn_output, _ = rnn.lstm(torch.cat([z, action], dim=-1))

        with torch.set_grad_enabled(training):

            progress_pred, crash_logit = model(z, action, rnn_output)

            progress_target, crash = reward_targets(reward, done)

            progress_mask = mask & ~crash

            progress_se = (
                (progress_pred - progress_target).pow(2) * progress_mask
            ).sum()

            crash_bce = (
                F.binary_cross_entropy_with_logits(
                    crash_logit, crash.float(), reduction="none"
                ) * mask
            ).sum()

            n_progress = progress_mask.sum().clamp(min=1)
            n_frames = mask.sum().clamp(min=1)

            loss = (
                progress_se / n_progress
                + crash_weight * crash_bce / n_frames
            )

        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        with torch.no_grad():

            crash_probability = torch.sigmoid(crash_logit) * mask

            totals["progress_se"] += float(progress_se)
            totals["progress_frames"] += int(progress_mask.sum())
            totals["crash_bce"] += float(crash_bce)
            totals["frames"] += int(mask.sum())
            totals["crashes"] += int(crash.sum())
            totals["predicted_crashes"] += float(crash_probability.sum())

            if not training:
                # Teacher-forced episode return under the model:
                # survive with (1 - p) and earn progress - 0.1, or crash
                # with p and receive -100.
                step_value = (
                    (1.0 - crash_probability)
                    * (progress_pred - STEP_COST)
                    + crash_probability * CRASH_REWARD
                ) * mask

                predicted_returns.extend(step_value.sum(1).cpu().tolist())
                actual_returns.extend((reward * mask).sum(1).cpu().tolist())

        progress_bar.set_postfix(loss=f"{float(loss):.4f}")

    metrics = {
        "progress_mse": (
            totals["progress_se"] / max(totals["progress_frames"], 1)
        ),
        "crash_bce": totals["crash_bce"] / max(totals["frames"], 1),
        "frames": totals["frames"],
        "crashes": totals["crashes"],
        "predicted_crashes": totals["predicted_crashes"]
    }

    metrics["loss"] = metrics["progress_mse"] + crash_weight * metrics["crash_bce"]

    if predicted_returns:

        predicted = np.asarray(predicted_returns)
        actual = np.asarray(actual_returns)

        metrics["episode_return_mae"] = float(np.mean(np.abs(predicted - actual)))

        if len(actual) > 1 and np.std(actual) > 0 and np.std(predicted) > 0:
            metrics["episode_return_pearson"] = float(
                np.corrcoef(predicted, actual)[0, 1]
            )

    return metrics


def save_checkpoint(path, model, epoch, metrics, args, rnn_sha256):

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_suffix(".tmp")

    torch.save({
        "model_state_dict": model.state_dict(),
        "model_config": model.config(),
        "epoch": epoch,
        "val_metrics": metrics,
        "rnn_checkpoint": args.rnn_checkpoint,
        "rnn_checkpoint_sha256": rnn_sha256,
        "data_dir": args.data_dir
    }, temporary)

    temporary.replace(path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--data-dir", default="data/series_combined")
    parser.add_argument("--rnn-checkpoint", default="models/mdn_rnn_expanded/best.pt")
    parser.add_argument("--model-dir", default="models/dream_reward_model")
    parser.add_argument("--results-dir", default="results/dream_reward_model")

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--mlp-dim", type=int, default=128)
    parser.add_argument("--crash-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-seed", type=int, default=1234)
    parser.add_argument("--device", default="auto")

    parser.add_argument(
        "--max-batches", type=int, default=None,
        help="Limit batches per epoch (quick smoke tests)."
    )

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = get_device(args.device)

    train_dataset = RewardSequenceDataset(args.data_dir, "train")
    val_dataset = RewardSequenceDataset(args.data_dir, "val")

    print("\nREWARD MODEL TRAINING")
    print("-" * 45)
    print("Device:", device)
    print("Data:", args.data_dir)
    print("Memory checkpoint:", args.rnn_checkpoint)
    print("Training episodes:", len(train_dataset))
    print("Validation episodes:", len(val_dataset))

    frames, crashes = train_dataset.label_counts()

    print(f"Training frames: {frames:,}")
    print(f"Training crash events (left playfield): {crashes:,}")

    if crashes == 0:
        print(
            "WARNING: no crash events in training data; "
            "the crash head will learn to predict zero."
        )

    rnn = load_rnn(args.rnn_checkpoint, device)
    rnn_sha256 = file_sha256(args.rnn_checkpoint)

    model = RewardModel(mlp_dim=args.mlp_dim).to(device)

    print(
        "Reward model parameters:",
        sum(p.numel() for p in model.parameters())
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=train_generator,
        collate_fn=collate_reward_sequences
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_reward_sequences
    )

    model_dir = Path(args.model_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    with open(results_dir / "config.json", "w") as f:
        json.dump({
            **vars(args),
            "device": str(device),
            "rnn_checkpoint_sha256": rnn_sha256,
            "train_frames": frames,
            "train_crash_events": crashes
        }, f, indent=2)

    history = []
    best_loss = float("inf")
    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):

        epoch_start = time.perf_counter()

        train_metrics = run_epoch(
            model, rnn, train_loader, device, args.crash_weight,
            optimizer=optimizer, max_batches=args.max_batches
        )

        validation_generator = torch.Generator()
        validation_generator.manual_seed(args.validation_seed)

        with torch.no_grad():
            val_metrics = run_epoch(
                model, rnn, val_loader, device, args.crash_weight,
                generator=validation_generator,
                max_batches=args.max_batches
            )

        improved = val_metrics["loss"] < best_loss

        if improved:
            best_loss = val_metrics["loss"]
            save_checkpoint(
                model_dir / "best.pt", model, epoch,
                val_metrics, args, rnn_sha256
            )

        save_checkpoint(
            model_dir / "latest.pt", model, epoch,
            val_metrics, args, rnn_sha256
        )

        history.append({
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "seconds": time.perf_counter() - epoch_start
        })

        with open(results_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

        print(f"\nEPOCH {epoch}/{args.epochs}")
        print(f"Train loss: {train_metrics['loss']:.4f}")
        print(f"Val loss: {val_metrics['loss']:.4f}")
        print(f"Val progress MSE: {val_metrics['progress_mse']:.4f}")
        print(f"Val crash BCE: {val_metrics['crash_bce']:.5f}")
        print(
            f"Val crashes actual/predicted: {val_metrics['crashes']} / "
            f"{val_metrics['predicted_crashes']:.1f}"
        )

        if "episode_return_mae" in val_metrics:
            print(
                f"Val episode-return MAE: "
                f"{val_metrics['episode_return_mae']:.2f}"
            )

        if "episode_return_pearson" in val_metrics:
            print(
                f"Val episode-return Pearson r: "
                f"{val_metrics['episode_return_pearson']:.4f}"
            )

        if improved:
            print("New best checkpoint")

    print("\nTRAINING COMPLETE")
    print(f"Elapsed minutes: {(time.perf_counter() - start) / 60:.2f}")
    print(f"Best validation loss: {best_loss:.4f}")
    print("Checkpoint:", model_dir / "best.pt")


if __name__ == "__main__":
    main()
