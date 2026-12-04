
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.vae import ConvVAE


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


@torch.inference_mode()
def encode_episode(model, observations, device, batch_size):
    means = []
    logvars = []

    for start in range(0, len(observations), batch_size):
        batch = observations[start:start + batch_size]

        x = (
            torch.from_numpy(batch)
            .permute(0, 3, 1, 2)
            .contiguous()
            .to(device=device, dtype=torch.float32)
            / 255.0
        )

        mu, logvar = model.encode(x)

        means.append(mu.cpu().numpy())
        logvars.append(logvar.cpu().numpy())

    mu = np.concatenate(means, axis=0)
    logvar = np.concatenate(logvars, axis=0)

    if not np.isfinite(mu).all():
        raise ValueError("Non-finite latent means")

    if not np.isfinite(logvar).all():
        raise ValueError("Non-finite latent log variances")

    mu = mu.astype(np.float16)
    logvar = logvar.astype(np.float16)

    if not np.isfinite(mu).all() or not np.isfinite(logvar).all():
        raise ValueError("Float16 conversion overflow")

    return mu, logvar


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-dir", default="data/record"
    )

    parser.add_argument(
        "--output", default="data/series"
    )

    parser.add_argument(
        "--checkpoint", default="models/vae/best.pt"
    )

    parser.add_argument(
        "--split-config", default="results/vae/config.json"
    )

    parser.add_argument(
        "--batch-size", type=int, default=256
    )

    parser.add_argument(
        "--max-episodes", type=int, default=None
    )

    args = parser.parse_args()

    device = get_device()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load the exact split used during VAE training.
    with open(args.split_config) as f:
        config = json.load(f)

    train_files = set(config["train_files"])
    val_files = set(config["val_files"])

    if train_files & val_files:
        raise ValueError("Overlapping episode splits")

    files = sorted(data_dir.glob("*.npz"))

    if {p.name for p in files} != train_files | val_files:
        raise ValueError("Dataset does not match VAE split")

    if args.max_episodes is not None:
        files = files[:args.max_episodes]

    # Load trained Vision model.
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False
    )

    model = ConvVAE(latent_dim=32)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()
    model.requires_grad_(False)

    checkpoint_hash = hashlib.sha256(
        Path(args.checkpoint).read_bytes()
    ).hexdigest()

    print("\nLATENT DATASET GENERATION")
    print("-" * 45)
    print("Device:", device)
    print("Checkpoint:", args.checkpoint)
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Episodes:", len(files))
    print("Batch size:", args.batch_size)
    print("Latent dimensions:", 32)
    print("Frame stride:", 1)
    print("Output:", output_dir)

    total_frames = 0
    total_transitions = 0
    encoded_train = []
    encoded_val = []

    initial_mu = []
    initial_logvar = []

    start_time = time.perf_counter()

    progress = tqdm(files, desc="Encoding episodes")

    for file in progress:
        with np.load(file, allow_pickle=False) as episode:
            observations = episode["obs"]
            actions = episode["action"]
            rewards = episode["reward"]
            dones = episode["done"]

            seed = episode["seed"]
            policy = episode["policy"]
            noise = episode["noise"]

        n_frames = len(observations)

        if not (
            n_frames == len(actions)
            == len(rewards) == len(dones)
        ):
            raise ValueError(
                f"Sequence length mismatch: {file.name}"
            )

        mu, logvar = encode_episode(
            model,
            observations,
            device,
            args.batch_size
        )

        split = (
            "train"
            if file.name in train_files
            else "val"
        )

        output_path = output_dir / file.name
        temporary_path = output_dir / (
            file.stem + ".tmp.npz"
        )

        np.savez_compressed(
            temporary_path,
            mu=mu,
            logvar=logvar,
            action=actions.astype(np.float32),
            reward=rewards.astype(np.float32),
            done=dones.astype(bool),
            seed=seed,
            policy=policy,
            noise=noise,
            split=np.str_(split)
        )

        temporary_path.replace(output_path)

        if split == "train":
            encoded_train.append(file.name)

            # Starting-state distributions for dreams.
            initial_mu.append(mu[0])
            initial_logvar.append(logvar[0])

        else:
            encoded_val.append(file.name)

        total_frames += n_frames
        total_transitions += max(n_frames - 1, 0)

        elapsed = time.perf_counter() - start_time

        progress.set_postfix(
            frames=f"{total_frames:,}",
            fps=f"{total_frames / elapsed:.1f}"
        )

    elapsed = time.perf_counter() - start_time

    if initial_mu:
        np.savez_compressed(
            output_dir / "initial_z.npz",
            mu=np.stack(initial_mu),
            logvar=np.stack(initial_logvar)
        )

    metadata = {
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_sha256": checkpoint_hash,
        "latent_dim": 32,
        "frame_stride": 1,
        "latent_dtype": "float16",
        "batch_size": args.batch_size,
        "device": str(device),
        "episodes": len(files),
        "observations": total_frames,
        "transitions": total_transitions,
        "train_files": encoded_train,
        "val_files": encoded_val,
        "elapsed_seconds": elapsed,
        "observations_per_second": total_frames / elapsed
    }

    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nENCODING COMPLETE")
    print("-" * 45)
    print("Episodes:", f"{len(files):,}")
    print("Training episodes:", len(encoded_train))
    print("Validation episodes:", len(encoded_val))
    print("Observations:", f"{total_frames:,}")
    print("Valid transitions:", f"{total_transitions:,}")
    print("Elapsed minutes:", f"{elapsed / 60:.2f}")
    print("Observations/sec:", f"{total_frames / elapsed:.1f}")
    print("Output:", output_dir)


if __name__ == "__main__":
    main()
