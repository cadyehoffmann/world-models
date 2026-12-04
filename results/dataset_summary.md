# World Models — Dataset Summary

## Collection Configuration

- Environment: Adapted CarRacing-v0
- Simulation frequency: 50 FPS
- Observation dimensions: 64 × 64 × 3
- Maximum frames per episode: 1,000
- Seeds: 10000–11999
- Storage format: Compressed NumPy (.npz)

## Dataset Statistics

| Metric | Value |
|---|---:|
| Total episodes | 2,000 |
| Valid episodes | 2,000 |
| Invalid episodes | 0 |
| Total observations | 2,000,000 |
| Average episode length | 1,000 |
| Average episode reward | 447.49 |
| Simulated driving hours | 11.11 |
| Compressed dataset size | 1.9 GB |

## Driving Policy Distribution

| Policy | Target | Actual | Episodes |
|---|---:|---:|---:|
| Smooth track-following | 60% | 60.4% | 1,207 |
| Noisy track-following | 25% | 24.6% | 493 |
| Random | 15% | 15.0% | 300 |

## Planned Training Configuration

- Training split: 90% (1,800 episodes)
- Validation split: 10% (200 episodes)
- Split seed: 42
- VAE frame stride: 5
- VAE training observations: 360,000
- VAE validation observations: 40,000
- MDN-RNN frame stride: 1

## Departures from the Original Paper

- Adapted the original CarRacing-v0 environment for modern Python and Apple Silicon.
- Implemented an improved renderer.
- Used a mixed driving policy rather than randomized neural controllers.
- Collected 2,000 episodes instead of 10,000.
- Introduced an episode-level validation split.
- Planned frame subsampling for VAE training while preserving full temporal sequences for MDN-RNN training.

## Validation

All 2,000 episode files passed dataset integrity validation on December 4, 2026.

