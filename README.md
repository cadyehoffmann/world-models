# World Models — Learning to Drive in Imagination

A modern PyTorch implementation and experimental extension of Ha and Schmidhuber's [World Models (2018)](https://arxiv.org/abs/1803.10122).

Developed as a graduate Deep Learning project at Northeastern University.

## Overview

Can an agent learn a compressed representation of its environment, predict future states, and use those predictions to make decisions?

This project explores that question through CarRacing using three independently trained components:

| Component | Architecture | Parameters |
|---|---|---:|
| Vision (V) | Convolutional VAE | 4,348,547 |
| Memory (M) | MDN-LSTM | 423,392 |
| Controller (C) | Linear policy optimized with CMA-ES | 867 |

The implementation includes an interactive browser simulation that allows users to drive in both a physics-based environment and a learned neural environment.

## Interactive Demonstration

- **Reality:** Drive in the physics-based CarRacing environment.
- **Imagination:** Drive entirely within the learned world model.
- **Comparison:** Observe both environments receiving identical actions.
- **Autopilot:** Allow the trained Controller to drive using either environment's latent representation and recurrent memory.
- **Temperature:** Adjust stochasticity during imagined rollouts.

All browser inference runs locally using ONNX Runtime Web, without a dedicated inference server.

Trained inference assets are hosted on
[Hugging Face](https://huggingface.co/cadyehoffmann/world-models-carracing).

The public demonstration link will be added upon deployment.

## Experiments and Results

We collected 10,000 episodes containing approximately 10 million observations and investigated how training-data coverage affects learned temporal dynamics.

| Metric | Baseline | Expanded Memory |
|---|---:|---:|
| Training episodes for M | 1,800 | 9,800 |
| Validation NLL | 0.9354 | 0.9231 |
| One-second dream RMSE (T = 0.8) | 0.0372 | 0.0316 |
| One-second dream SSIM (T = 0.8) | 0.8628 | 0.8844 |
| Ten-second dream RMSE (T = 0.8) | 0.0776 | 0.0811 |

Expanded training improved short-horizon prediction fidelity, although long-horizon improvements were not consistent. Dataset size, policy diversity, and optimization budget were not independently controlled.

The selected Controller achieved a mean reward of **787.27 ± 155.62** across 100 previously unseen evaluation tracks (mean ± standard deviation). These tracks were also used for checkpoint selection.

![Expanded Memory prediction error](results/dynamics/expanded/mean_rmse.png)

Detailed methodology, training configurations, evaluation protocols, and limitations are available in [PROJECT_NOTES.md](PROJECT_NOTES.md).

## Repository Structure

| Directory | Description |
|---|---|
| `src/` | Python models, environment, policies, and inference |
| `scripts/` | Data collection, training, evaluation, and model export |
| `demo/browser/` | Interactive JavaScript simulation |
| `results/` | Experimental metrics, visualizations, and recordings |
| `licenses/` | Third-party license notices |

Training datasets and local model checkpoints are excluded from version control.

## Installation

The development environment uses Python 3.12, PyTorch, and Node.js 24.

```bash
conda env create -f environment.yml
conda activate worldmodels
```

Training was performed on Apple Silicon using MPS and CPU execution.

## Running Locally

### Physics environment

From the repository root:

```bash
python scripts/play_game.py
```

### Browser demonstration

Inference assets are automatically downloaded from Hugging Face
using a pinned repository revision. No local model files or
authentication tokens are required.

```bash
cd demo/browser
npm ci
npm run dev
```

Open the local URL printed by Vite.

### Training and Evaluation

The `scripts/` directory contains the complete implementation pipeline:

1. Collect environment rollouts.
2. Train the convolutional VAE.
3. Encode observations into latent distributions.
4. Train the MDN-RNN.
5. Optimize the Controller using CMA-ES.
6. Evaluate prediction fidelity and Controller performance.
7. Export trained models for browser inference.

See [PROJECT_NOTES.md](PROJECT_NOTES.md) for experimental configurations and implementation details.

## Limitations

- Autoregressive prediction errors accumulate over time.
- Pixel similarity does not necessarily measure the physical plausibility of imagined trajectories.
- The Controller was trained in Reality, not Imagination.
- The adapted environment and renderer differ from the original implementation, limiting direct benchmark comparisons.

## References

- Ha, D., & Schmidhuber, J. (2018). [World Models](https://arxiv.org/abs/1803.10122).
- Ha, D., & Schmidhuber, J. (2018). [Recurrent World Models Facilitate Policy Evolution](https://papers.nips.cc/paper/7512-recurrent-world-models-facilitate-policy-evolution).
- [Original World Models interactive article](https://worldmodels.github.io/).
- [Original World Models implementation](https://github.com/hardmaru/WorldModelsExperiments).

Additional references are provided in [references.bib](references.bib).

## Attribution and Licensing

The CarRacing environment is adapted from OpenAI Gym 0.9.4, originally implemented by Oleg Klimov.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and applicable third-party licenses.