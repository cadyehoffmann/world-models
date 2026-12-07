# World Models — Learning to Drive in Imagination

A modern PyTorch reconstruction and experimental extension of David Ha and Jürgen Schmidhuber's [*World Models* (2018)](https://arxiv.org/abs/1803.10122), developed for a graduate Deep Learning project at Northeastern University.

**[Interactive website](https://cadyehoffmann.github.io/world-models/)** · **[Trained models](https://huggingface.co/our-world-models/world-models-carracing)** · **[Original interactive article](https://worldmodels.github.io/)**

## Overview

Can an agent learn a compact representation of its environment, predict what happens next, and use that learned representation to drive?

We reconstructed CarRacing with three separately optimized components:

| Component | Architecture | Parameters |
|---|---|---:|
| **Vision (V)** | Convolutional variational autoencoder | 4,348,547 |
| **Memory (M)** | Mixture-density LSTM (MDN-RNN) | 423,392 |
| **Controller (C)** | Linear policy optimized using CMA-ES | 867 |

V compresses 64 × 64 RGB observations into a 32-dimensional latent representation. M predicts the distribution of future latent states from the current state and driving action. C maps the latent and recurrent state to steering, acceleration and braking. V and M are trained with backpropagation; C is optimized by reward-driven evolutionary search with V and M frozen.

The goal is to reproduce the original methodology, not exactly replicate its published benchmark scores. Our extension investigates how training distribution, prediction horizon, and sampling strategy affect learned dynamics.

## Interactive website

Our [browser demonstration](https://cadyehoffmann.github.io/world-models/) combines a playable CarRacing simulation with a research article and experimental visualizations:

- **Reality:** Drive in a physics-based CarRacing environment.
- **Dream:** Drive inside the learned autoregressive neural environment.
- **Comparison:** See both environments receiving the same driving actions.
- **Manual and Autopilot:** Drive yourself or use our trained Controller.
- **Synchronization:** Choose how often predictions are reset to Reality—from one frame to 500 frames (ten seconds), or never.
- **Temperature:** Change the sampling behavior of the MDN-RNN.

The article includes training histories, model visualizations, prediction errors across time, sampling-temperature charts and synchronized rollout videos, and Controller evaluation results. The newest article updates and videos are under final review and may not yet appear on the published site.

Models execute in the browser using **ONNX Runtime Web** without a dedicated model-inference server. Exported assets are hosted on [Hugging Face](https://huggingface.co/our-world-models/world-models-carracing) and loaded using the pinned revision in `demo/browser/src/model-config.js`.

## Experiments and results

We collected **10,000 driving episodes (9,996,219 observations)** using smooth, noisy, random, recovery and extreme driving policies. The initial 2,000 episodes were expanded by a further 8,000; we trained the VAE once and independently trained two Memory checkpoints using the same frozen VAE.

### 1. Expanded training distribution

| Metric | Baseline Memory | Expanded Memory |
|---|---:|---:|
| Training episodes | 1,800 | 9,800 |
| Best validation NLL | 0.9354 | 0.9231 |
| One-second prediction RMSE (AS, τ = 0.8) | 0.0372 | 0.0316 |
| One-second prediction SSIM (AS, τ = 0.8) | 0.8628 | 0.8844 |
| Ten-second prediction RMSE (AS, τ = 0.8) | 0.0776 | 0.0811 |

Expanded training improves short-horizon prediction fidelity but does not consistently improve long-horizon performance. The dataset size, policy diversity and training-update budget changed together, so these results do not isolate a single causal factor.

### 2. Prediction horizon and sampling strategies

We compare static persistence, VAE reconstruction, teacher-forced one-step prediction, autoregressive mixture mean (AMM), autoregressive component mean (ACM) and autoregressive sampling (AS). We evaluate horizons from one frame to 500 frames at 50 frames per second using pixel RMSE, SSIM and latent RMSE. Errors generally accumulate during autoregressive generation, even when an individual generated scene remains visually plausible.

### 3. Sampling-temperature sensitivity

We evaluate stochastic AS at temperatures **0.1, 0.5, 0.8, 1.0 and 2.0**, together with deterministic AMM (τ = 1) and ACM (AS, τ = 0) references. Temperature sensitivity measures how prediction error varies across temperatures, not how visually different generated trajectories appear. The article includes interactive charts and synchronized ground-truth/prediction videos for five selected, illustrative validation episodes.

### Controller performance

The selected Controller is the final CMA-ES **parameter mean**, which outperformed the highest-scoring individual training candidate on 100 shared, previously unseen checkpoint-selection tracks:

| Metric | Best training candidate | Final CMA-ES mean |
|---|---:|---:|
| Average reward | 761.91 | **787.27** |
| Median reward | 791.25 | **860.07** |
| Episodes with reward ≥ 900 | 13 / 100 | **26 / 100** |

The selected Controller's standard deviation was 155.62. Because these 100 tracks were used for checkpoint selection, the results are **not an independent final test**. Our adapted environment and training budget also prevent a strictly like-for-like comparison with the original paper's score.

See [PROJECT_NOTES.md](PROJECT_NOTES.md) for architectures, training configurations, data provenance, evaluation details, figures, limitations and deployment notes.

## Repository structure

| Path | Contents |
|---|---|
| `src/` | Python environment, networks, controllers and inference |
| `scripts/` | Data collection, training, evaluation, figure and video generation, and exports |
| `demo/browser/` | Vite site, interactive article, JavaScript physics and ONNX inference |
| `results/` | Saved evaluation metrics, figures and diagnostics |
| `licenses/` | Retained third-party license texts |
| `THIRD_PARTY_NOTICES.md` | Attribution and adaptation notices |

Large datasets and training checkpoints are excluded from Git. Selected browser inference assets are hosted on Hugging Face.

## Installation

The project uses Python 3.12, PyTorch and Node.js 24. Training was performed on Apple Silicon using MPS and CPU.

From the repository root:

```bash
conda env create -f environment.yml
conda activate worldmodels
```

## Run locally

**Python CarRacing game:**

```bash
python scripts/play_game.py
```

**Browser demonstration and article:**

```bash
cd demo/browser
npm ci
npm run dev
```

Open the local URL printed by Vite. The browser automatically requests its pinned model assets from Hugging Face; no local model checkpoints or authentication tokens are needed for the public models.

For a production build:

```bash
npm run build
npm run preview
```

The main training workflow consists of rollout collection, VAE training, latent encoding, baseline/expanded MDN-RNN training, CMA-ES Controller optimization, prediction evaluation and ONNX export. See [PROJECT_NOTES.md](PROJECT_NOTES.md) and `scripts/` for configurations.

## Limitations

- Autoregressive prediction error accumulates, especially over long horizons.
- Pixel error alone does not establish whether a generated road is navigable or physically plausible.
- The Controller was optimized in Reality; dream-guided driving introduces predicted states it did not experience during optimization.
- The expanded-data experiment is not a controlled ablation of dataset size versus diversity.
- Checkpoint-selection tracks are not an independent Controller test set.
- Python/browser rendering and the adapted Gym-v0 environment differ from the original implementation; exact parity has not been established.

## References and attribution

- Ha, D., & Schmidhuber, J. (2018). [*World Models*](https://arxiv.org/abs/1803.10122).
- Ha, D., & Schmidhuber, J. (2018). [*Recurrent World Models Facilitate Policy Evolution*](https://papers.nips.cc/paper/7512-recurrent-world-models-facilitate-policy-evolution).
- [Original World Models experiments](https://github.com/hardmaru/WorldModelsExperiments) and [interactive article](https://worldmodels.github.io/).
- [OpenAI Gym 0.9.4](https://pypi.org/project/gym/0.9.4/) and [Gymnasium](https://gymnasium.farama.org/).

CarRacing is adapted from OpenAI Gym 0.9.4, originally implemented by Oleg Klimov. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for source attribution, modified files and retained license information. Additional research citations are in [references.bib](references.bib).
