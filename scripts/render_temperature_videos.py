import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from dream_rollout import load_models, decode_latents


def write_video(images, output_path):

    with imageio.get_writer(
        output_path,
        fps=50,
        codec="libx264",
        quality=8
    ) as writer:

        for image in images:

            frame = Image.fromarray(image).resize(
                (256, 256),
                Image.Resampling.BILINEAR
            )

            writer.append_data(np.asarray(frame))


@torch.inference_mode()
def main():

    with open("results/dynamics/expanded/config.json") as f:
        config = json.load(f)

    device = torch.device(config["device"])

    vae, _ = load_models(
        device,
        config["rnn_checkpoint"]
    )

    trajectory_dir = Path(
        "results/temperature_comparison/trajectories"
    )

    output_dir = Path(
        "results/temperature_comparison/videos"
    )

    files = sorted(trajectory_dir.glob("*.npz"))

    for path in tqdm(files, desc="Rendering videos"):

        with np.load(path, allow_pickle=False) as data:

            method = str(data["method"].item())

            episode = Path(str(data["episode"].item())).stem

            temperature = (
                0.0 if method == "component_mean"
                else float(data["temperature"])
            )

            episode_dir = output_dir / episode
            episode_dir.mkdir(parents=True, exist_ok=True)

            reality_path = episode_dir / "reality.mp4"

            if not reality_path.exists():
                write_video(
                    data["observations"],
                    reality_path
                )

            video_path = episode_dir / (
                "amm.mp4" if method == "mixture_mean"
                else f"dream_{temperature:.2f}.mp4"
            )

            if video_path.exists():
                continue

            z = torch.from_numpy(data["z"]).to(device)

            images = decode_latents(vae, z)

            write_video(images, video_path)

    print("\nVIDEO GENERATION COMPLETE")
    print("Videos:", len(list(output_dir.rglob("*.mp4"))))
    print("Output:", output_dir)


if __name__ == "__main__":
    main()