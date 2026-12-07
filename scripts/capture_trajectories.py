import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_dynamics import (
    load_episodes,
    evaluate,
    HORIZONS,
    DreamEnvironment
)



def main():

    with open("results/dynamics/expanded/config.json") as f:
        config = json.load(f)

    selected_episodes = [
        "episode_00011357.npz",
        "episode_00011580.npz",
        "episode_00010476.npz",
        "episode_00010563.npz",
        "episode_00011285.npz"
    ]

    model = DreamEnvironment(
        vae_checkpoint=config["vae_checkpoint"],
        rnn_checkpoint=config["rnn_checkpoint"],
        initial_z_path="data/series/initial_z.npz",
        device=config["device"]
    )

    data = load_episodes(
        Path("data/record"),
        Path("data/series"),
        config["episodes"],
        config["seed"],
        config["warmup"] + max(HORIZONS) + 1
    )

    assert data["names"] == config["episode_files"]
    assert set(selected_episodes).issubset(data["names"])

    output_dir = Path("results/temperature_comparison/trajectories")

    rows, _ = evaluate(
        model,
        data,
        config["warmup"],
        config["temperatures"],
        config["trials"],
        config["seed"],
        capture_episodes=selected_episodes,
        capture_dir=output_dir
    )

    original = pd.read_csv(
        "results/dynamics/expanded/per_episode_metrics.csv"
    )

    reproduced = pd.DataFrame(rows)

    keys = [
        "episode", "policy", "method",
        "temperature", "trial", "horizon"
    ]

    pd.testing.assert_frame_equal(
        original[keys],
        reproduced[keys],
        check_dtype=False
    )

    print("\nREPRODUCIBILITY CHECK")

    for metric in ["rmse", "ssim", "latent_rmse"]:

        difference = np.abs(
            original[metric] - reproduced[metric]
        )

        print(
            f"{metric}: "
            f"max difference = {difference.max():.10f}"
        )

        print(
            "Numerical agreement:",
            np.allclose(
                original[metric],
                reproduced[metric],
                atol=1e-6,
                rtol=0,
                equal_nan=True
            )
        )

    print("\nTRAJECTORY CAPTURE COMPLETE")
    print("Metric records:", len(rows))
    print("Saved trajectories:", len(list(output_dir.glob("*.npz"))))
    print("Output:", output_dir)


if __name__ == "__main__":
    main()