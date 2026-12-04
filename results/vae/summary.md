# Vision Model (V) — Training Results

## Architecture

- Model: Convolutional Variational Autoencoder
- Input dimensions: 64 × 64 × 3
- Latent dimensions: 32
- Total parameters: 4,348,547
- Dimensionality reduction ratio: 384:1
- Framework: PyTorch
- Hardware acceleration: Apple MPS

## Training Configuration

| Hyperparameter | Value |
|---|---:|
| Training observations | 360,000 |
| Validation observations | 40,000 |
| Frame stride | 5 |
| Epochs | 10 |
| Batch size | 100 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| KL tolerance per dimension | 0.5 |
| KL loss floor | 16 |
| Optimizer updates | 36,000 |
| Training duration | Approximately 33 minutes |

## Results

| Metric | Epoch 1 | Epoch 10 |
|---|---:|---:|
| Training loss | 39.7750 | 25.5419 |
| Validation loss | 29.8399 | 25.5393 |
| Training reconstruction loss | 23.72 | 9.49 |
| Validation reconstruction loss | 13.72 | 9.49 |
| Training KL loss | 16.06 | 16.06 |
| Validation KL loss | 16.11 | 16.05 |

## Qualitative Observations

The trained VAE successfully reconstructs major road geometry, road curvature, road width, vehicle location relative to the road, and off-road environments.

Fine visual details, including grass textures, vehicle orientation, and individual curb markings, are less accurately reconstructed.

The largest qualitative improvements occur during the first epoch, followed by gradual refinements throughout the remaining epochs.

## Conclusions

- Training and validation losses decreased consistently.
- No obvious evidence of overfitting was observed on the held-out episodes.
- KL loss remained near the specified tolerance floor.
- The latent representation preserves important visual information potentially relevant to driving.
- Driving performance and temporal prediction quality remain to be evaluated.

## Selected Checkpoint

- Epoch: 10
- Path: models/vae/best.pt
- Validation loss: 25.5393

The selected VAE will be frozen and used to encode observations for subsequent MDN-RNN training.
