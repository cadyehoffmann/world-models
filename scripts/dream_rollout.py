
import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from src.vae import ConvVAE
from src.mdn_rnn import MDNRNN


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


def load_models(device, memory_checkpoint):

    vae_checkpoint = torch.load(
        "models/vae/best.pt",
        map_location="cpu",
        weights_only=False
    )

    rnn_checkpoint = torch.load(
        memory_checkpoint,
        map_location="cpu",
        weights_only=False
    )

    vae = ConvVAE()
    vae.load_state_dict(
        vae_checkpoint["model_state_dict"]
    )

    rnn = MDNRNN()
    rnn.load_state_dict(
        rnn_checkpoint["model_state_dict"]
    )

    vae = vae.to(device).eval()
    rnn = rnn.to(device).eval()

    vae.requires_grad_(False)
    rnn.requires_grad_(False)

    return vae, rnn


@torch.inference_mode()
def decode_latents(vae, z, batch_size=128):

    images = []

    for start in range(0, len(z), batch_size):

        decoded = vae.decode(
            z[start:start + batch_size]
        )

        decoded = (
            decoded.permute(0, 2, 3, 1)
            .clamp(0, 1)
            .mul(255)
            .round()
            .to(torch.uint8)
            .cpu()
            .numpy()
        )

        images.append(decoded)

    return np.concatenate(images, axis=0)


def make_comparison_frame(
    images,
    timestep,
    temperature,
    warmup
):

    panel_size = 256
    header_height = 38
    footer_height = 38

    titles = [
        "Ground Truth",
        "VAE Reconstruction",
        "One-Step Prediction",
        "Autoregressive Dream"
    ]

    canvas = Image.new(
        "RGB",
        (
            panel_size * 4,
            panel_size + header_height + footer_height
        ),
        (20, 22, 28)
    )

    draw = ImageDraw.Draw(canvas)

    for i, (image, title) in enumerate(
        zip(images, titles)
    ):

        panel = Image.fromarray(image).resize(
            (panel_size, panel_size),
            Image.Resampling.BILINEAR
        )

        x = i * panel_size

        canvas.paste(
            panel,
            (x, header_height)
        )

        draw.text(
            (x + 12, 12),
            title,
            fill=(240, 240, 240)
        )

    status = (
        f"Frame: {timestep:04d}  |  "
        f"Time: {timestep / 50:.2f}s  |  "
        f"Temperature: {temperature:.2f}  |  "
        f"Warmup: {warmup} frames"
    )

    draw.text(
        (12, panel_size + header_height + 12),
        status,
        fill=(210, 210, 210)
    )

    return np.asarray(canvas)


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episode-index", type=int, default=0
    )

    parser.add_argument(
        "--frames", type=int, default=500
    )

    parser.add_argument(
        "--warmup", type=int, default=50
    )

    parser.add_argument(
        "--temperature", type=float, default=1.0
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    parser.add_argument(
        "--fps", type=int, default=50
    )

    parser.add_argument(
        "--output-dir", default="results/dreams"
    )

    parser.add_argument(
        "--memory-checkpoint",
        default="models/mdn_rnn/best.pt"
    )

    args = parser.parse_args()

    if args.frames < 2:
        raise ValueError("At least two frames required")

    if args.temperature <= 0:
        raise ValueError("Temperature must be positive")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = get_device()

    vae, rnn = load_models(device, args.memory_checkpoint)

    with open("data/series/metadata.json") as f:
        metadata = json.load(f)

    filename = metadata["val_files"][
        args.episode_index
    ]

    with np.load(
        Path("data/series") / filename,
        allow_pickle=False
    ) as episode:

        mu = torch.from_numpy(
            episode["mu"].astype(np.float32)
        ).to(device)

        logvar = torch.from_numpy(
            episode["logvar"].astype(np.float32)
        ).to(device)

        actions = torch.from_numpy(
            episode["action"].astype(np.float32)
        ).to(device)

        policy = str(episode["policy"].item())

    with np.load(
        Path("data/record") / filename,
        allow_pickle=False
    ) as episode:

        observations = episode["obs"]

    n = min(args.frames, len(mu))
    warmup = args.warmup

    if not 0 <= warmup < n - 1:
        raise ValueError(
            "Warmup must be between 0 and frames - 2"
        )

    mu = mu[:n]
    logvar = logvar[:n]
    actions = actions[:n]
    observations = observations[:n]

    # Sample actual latent states from the VAE posterior.
    actual_z = (
        mu
        + torch.exp(0.5 * logvar)
        * torch.randn_like(mu)
    )

    print("\nDREAM ROLLOUT")
    print("-" * 45)
    print("Device:", device)
    print("Episode:", filename)
    print("Policy:", policy)
    print("Frames:", n)
    print("Warmup frames:", warmup)
    print("Temperature:", args.temperature)

    # Teacher-forced predictions.
    # Every input comes from the recorded episode.
    one_step_z = [actual_z[0:1]]

    hidden = rnn.initial_state(1)

    for t in tqdm(
        range(n - 1),
        desc="One-step predictions"
    ):

        z_next, hidden = rnn.sample_next(
            actual_z[t:t + 1],
            actions[t:t + 1],
            hidden,
            temperature=args.temperature
        )

        one_step_z.append(z_next)

    one_step_z = torch.cat(one_step_z, dim=0)

    # Autoregressive dream.
    # First warm up the recurrent state using actual
    # observations, then stop supplying actual latents.
    dream_z = [actual_z[0:1]]

    hidden = rnn.initial_state(1)
    current_z = actual_z[0:1]

    for t in tqdm(
        range(n - 1),
        desc="Autoregressive dream"
    ):

        if t < warmup:
            current_z = actual_z[t:t + 1]

        predicted_z, hidden = rnn.sample_next(
            current_z,
            actions[t:t + 1],
            hidden,
            temperature=args.temperature
        )

        if t < warmup:
            current_z = actual_z[t + 1:t + 2]

        else:
            current_z = predicted_z

        dream_z.append(current_z)

    dream_z = torch.cat(dream_z, dim=0)

    print("\nDecoding latent sequences...")

    reconstructions = decode_latents(
        vae, actual_z
    )

    one_step_images = decode_latents(
        vae, one_step_z
    )

    dream_images = decode_latents(
        vae, dream_z
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / (
        f"{Path(filename).stem}"
        f"_temp_{args.temperature:.2f}"
        f"_seed_{args.seed}.mp4"
    )

    with imageio.get_writer(
        output_path,
        fps=args.fps,
        codec="libx264",
        quality=8,
        macro_block_size=1
    ) as writer:

        for t in tqdm(
            range(n),
            desc="Writing comparison video"
        ):

            frame = make_comparison_frame(
                [
                    observations[t],
                    reconstructions[t],
                    one_step_images[t],
                    dream_images[t]
                ],
                timestep=t,
                temperature=args.temperature,
                warmup=warmup
            )

            writer.append_data(frame)

    print("\nDREAM GENERATION COMPLETE")
    print("-" * 45)
    print("Video:", output_path)
    print("Autoregressive frames:", n - warmup - 1)
    print("Simulated seconds:", n / 50)


if __name__ == "__main__":
    main()
