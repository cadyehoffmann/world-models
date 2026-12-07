# World Models — Living Project Notes

**Last updated:** December 6, 2026  
**Status:** Vision, baseline and expanded Memory models, and Controller trained and evaluated. An initial version of the interactive website is publicly deployed on GitHub Pages; the browser loads pinned model artifacts from Hugging Face. Expanded article experiments, interactive visualizations, and documentation have been developed locally and require final review, integration, and a new deployment.

## 1. Objective

Reimplement Ha and Schmidhuber's World Models [[1](https://arxiv.org/abs/1803.10122), [2](https://papers.nips.cc/paper/7512-recurrent-world-models-facilitate-policy-evolution)] using modern PyTorch, train our own models, and build an interactive CarRacing demonstration. The goal is methodological fidelity rather than exact numerical replication. Users can drive manually or autonomously in the physics environment and learned dream. The website presents VAE reconstructions, training histories, prediction-strategy comparisons, sampling-temperature analyses, synchronized prediction videos and Controller performance. The extension investigates broader training coverage, prediction-horizon limitations, sampling effects and browser-based interactive comparison.

## 2. Environment and implementation

We use the CarRacing-v0 source from Gym 0.9.4 [[3](https://github.com/hardmaru/WorldModelsExperiments/tree/master/carracing), [4](https://pypi.org/project/gym/0.9.4/)], adapted to modern Python, Gymnasium APIs and Apple Silicon. The original vehicle dynamics, procedural track generation and reward structure are retained in source, with compatibility changes; numerical equivalence has not been established. The original reward is 1000/N per newly visited tile (N = number of track tiles), minus 0.1 per action, with an additional penalty for leaving the playfield.

| Feature | Original v0 | Modern v3 | Our adaptation |
|---|---|---|---|
| Physics | Box2D | Box2D | Original v0 dynamics with compatibility fixes |
| Actions | Continuous steer, gas, brake | Continuous or discrete | Continuous |
| Observation | 96 × 96 RGB | 96 × 96 RGB | 96 × 96 RGB, resized to 64 × 64 |
| Renderer | Pyglet/OpenGL | Pygame | Custom Pygame renderer |
| Track completion | Original tile logic | Revised lap logic | Original tile logic |
| API | Single done flag | Terminated/truncated | Modern-style API |
| Domain randomization | No built-in option | Optional | Not implemented |

Gymnasium's source history [[5](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/box2d/car_racing.py)] records v1 changing lap completion and introducing domain randomization, v2 consolidating discrete and continuous variants, and v3 classifying lap completion as termination rather than truncation. We chose v0 because it is the environment used in the paper and the authors recommend Gym 0.9.4 [[3](https://github.com/hardmaru/WorldModelsExperiments/tree/master/carracing)]. v3 would also be a valid environment for the algorithm; v0 is not a mathematical requirement.

Our renderer provides fast low-resolution observations without dashboard or particles and a higher-resolution human-playable display. Training preprocessing uses bilinear resizing, not the original crop and legacy SciPy preprocessing. The custom environment and renderer mean this is not an exact benchmark reproduction.

## 3. Data collection

Original: 10,000 random-policy rollouts for V and M [[1](https://arxiv.org/abs/1803.10122), [3](https://github.com/hardmaru/WorldModelsExperiments/tree/master/carracing)]. Our initial collection uses three policies to improve coverage of on-road and off-road states. Track-following policies use privileged track geometry only during data collection; the learned controller does not receive it.

| Policy | Episodes | Share |
|---|---:|---:|
| Smooth track-following | 1,207 | 60.35% |
| Noisy track-following | 493 | 24.65% |
| Random | 300 | 15% |

- 2,000 episodes, seeds 10000–11999; 1,000 frames each at 50 Hz.
- 2,000,000 observations; 11.11 simulated hours; 1.9 GB compressed.
- Mean episode reward: 447.49 (collection policies, not learned controller).
- All 2,000 files passed integrity validation.
- Each file stores observation x_t before action a_t, reward and done after action, seed, policy and noise.
- Episode-level 90/10 split (seed 42): 1,800 training and 200 validation episodes. No adjacent frames from the same episode cross the split.
- VAE uses every fifth frame: 360,000 training and 40,000 validation images. M uses every frame.
- Since the final post-action observation is not stored, each episode has 999 usable next-state transitions, totaling 1,998,000.

See [dataset summary](results/dataset_summary.md).

## 4. Architecture

The original system separates spatial representation (V), temporal prediction (M) and reward-driven action selection (C) [[1](https://arxiv.org/abs/1803.10122), [2](https://papers.nips.cc/paper/7512-recurrent-world-models-facilitate-policy-evolution)]. V and M are trained separately by backpropagation without reward targets; C is optimized using cumulative reward with V and M frozen.

| Component | Original CarRacing | Our implementation/status |
|---|---|---|
| V | ConvVAE, latent 32, 4,348,547 parameters | Matching architecture/count; trained in PyTorch |
| M | MDN-LSTM, hidden 256, 5 Gaussian components per latent coordinate, 422,368 parameters | Matching factored mixture; trained, 423,392 parameters |
| C | Linear map from z and h to 3 actions, 867 parameters | Matching linear controller, trained with CMA-ES |

### Training comparison

| Property | Vision (V) | Memory (M) | Controller (C) |
|---|---|---|---|
| Architecture | ConvVAE | MDN-LSTM | Linear policy |
| Parameters (ours) | 4,348,547 | 423,392 | 867 |
| Input | RGB image | Latent + action + recurrent state | Latent + hidden state |
| Output | Latent distribution / reconstruction | Next-latent distribution | Steering, gas, brake |
| Objective | Reconstruction + KL | Next-latent NLL | Maximize cumulative reward |
| Training signal | Images | Next latent and action history | Environment rewards |
| Optimizer | Adam | Adam | CMA-ES |
| Optimization | Backpropagation | Backpropagation through time | Evolutionary, gradient-free |
| Status | Trained | Trained | Trained |

V is frozen during M training; both remain frozen during C optimization. CMA-ES evaluates candidate policy parameters by rollout return without requiring differentiable environment dynamics [[7](https://arxiv.org/abs/1604.00772)].

### 4.1 Vision (V) — implemented

Encoder: four valid 4×4 stride-2 convolutions with ReLU. PyTorch tensor layout is NCHW.

| Layer | Output (excluding batch) |
|---|---|
| Input | 3 × 64 × 64 |
| Conv 1 | 32 × 31 × 31 |
| Conv 2 | 64 × 14 × 14 |
| Conv 3 | 128 × 6 × 6 |
| Conv 4 | 256 × 2 × 2 |
| Flatten | 1024 |
| Separate linear heads | μ: 32; log variance: 32 |

Reparameterization: $z=\mu+\exp(\tfrac12\log\sigma^2)\odot\epsilon$, where $\epsilon\sim\mathcal N(0,I)$.

Decoder: linear 32→1024, reshape to 1024×1×1; transposed convolutions (stride 2, no padding), ReLU except sigmoid output.

| Layer | Kernel | Output |
|---|---:|---|
| Transposed conv 1 | 5 | 128 × 5 × 5 |
| Transposed conv 2 | 5 | 64 × 13 × 13 |
| Transposed conv 3 | 6 | 32 × 30 × 30 |
| Transposed conv 4 | 6 | 3 × 64 × 64 |

The sampled latent has 32 coordinates versus 12,288 input pixel-channel values (384:1 dimensionality reduction, not a measured storage compression ratio).

Loss per sample, averaged over the batch:

$$L=\|x-\hat x\|_2^2+\max\left(-\tfrac12\sum_{j=1}^{32}(1+\log\sigma_j^2-\mu_j^2-\sigma_j^2),16\right).$$

The KL tolerance is 0.5 × 32 = 16, a floor on the summed per-sample KL, not a separate clamp for each dimension. The clamped KL metric cannot establish how many latent dimensions are active.

### 4.2 Memory (M) — implemented

Following the original CarRacing design [[1](https://arxiv.org/abs/1803.10122), Appendix A.2; [3](https://github.com/hardmaru/WorldModelsExperiments/tree/master/carracing)], concatenate z_t (32) and a_t (3) into a 35-dimensional LSTM input. Hidden and cell states each have 256 coordinates. Predict the next latent distribution using five Gaussian components per coordinate (factored mixture, not one shared mixture choice for the whole vector).

$$p(z_{t+1}\mid z_t,a_t,h_t,c_t)=\prod_{j=1}^{32}\sum_{k=1}^{5}\pi_{jk}\mathcal N(z_{t+1,j};\mu_{jk},\sigma_{jk}^2).$$

Output: 480 values (32 × 5 × 3: mixture logits, means, log standard deviations). Trained by negative log likelihood with teacher forcing and resampled VAE latents. No reward or termination head. Log standard deviations are clamped to [-7, 2] for numerical stability. PyTorch's two LSTM bias vectors add 1,024 parameters relative to the original, yielding 423,392 parameters.

The implemented loss averages the negative log likelihood over batch, time and latent coordinates (rather than summing over the 32 coordinates):

$$L_M=-\operatorname{mean}_{b,t,j}\log\sum_{k=1}^{5}\pi_{btjk}\mathcal N(z_{b,t+1,j};\mu_{btjk},\sigma_{btjk}^2).$$

Mixture likelihood is evaluated with log-softmax and logsumexp for stability.

Dream generation: initialize from a recorded initial latent distribution, then repeatedly predict/sample the next latent vector and decode it using V. For positive sampling temperature τ, the original scheme divides mixture logits by τ and scales standard deviations by √τ [[3](https://github.com/hardmaru/WorldModelsExperiments/tree/master/carracing)]. Our browser additionally provides autoregressive mixture mean (AMM, τ = 1), autoregressive component mean (ACM, equivalent to the deterministic AS, τ = 0 mode), and autoregressive sampling (AS, τ > 0). The deterministic strategies are implementation/evaluation alternatives, not additional trained models. No physics engine is required during dream generation.

### 4.3 Controller (C) — implemented

Input [z_t; h_t] has 288 coordinates. A linear map to three action outputs has 288×3 weights + 3 biases = 867 parameters. Apply action bounds/transforms for steering, gas and brake. Optimize using CMA-ES on cumulative reward, keeping V and M fixed. Original population: 64, 16 rollouts per candidate [[1](https://arxiv.org/abs/1803.10122), Appendix A.4]. Our budget is 32 candidates per generation, four rollouts per candidate and 100 generations (Section 10).

Important: the original CarRacing controller was optimized in the real environment and subsequently demonstrated in a dream. The paper's dream-only controller training experiment was VizDoom, not CarRacing [[1](https://arxiv.org/abs/1803.10122)].

## 5. VAE training and results

| Setting | Original reference | Ours |
|---|---|---|
| Framework | TensorFlow 1.x | PyTorch / Apple MPS |
| Episodes | 10,000 | 2,000 |
| Frame stride | All collected frames | 5 |
| Latent size | 32 | 32 |
| Epochs | 10 | 10 |
| Batch size | 100 | 100 |
| Adam learning rate | 0.0001 | 0.0001 |
| KL floor | 16 | 16 |
| Held-out validation | Not part of original reported procedure | 200 episodes |

Training: 36,000 optimizer updates, 3.6 million image presentations, approximately 33 minutes. Benchmark throughput 1,933 training images/s and 4,040 validation images/s.

| Epoch | Train total | Validation total | Train reconstruction | Validation reconstruction |
|---:|---:|---:|---:|---:|
| 1 | 39.7750 | 29.8399 | 23.72 | 13.72 |
| 2 | 28.5854 | 28.0169 | 12.53 | 11.93 |
| 3 | 27.5222 | 27.2832 | 11.47 | 11.22 |
| 4 | 27.0095 | 26.8592 | 10.96 | 10.82 |
| 5 | 26.6689 | 26.5617 | 10.62 | 10.50 |
| 6 | 26.3376 | 26.2741 | 10.29 | 10.25 |
| 7 | 26.0537 | 26.0665 | 10.00 | 10.01 |
| 8 | 25.8360 | 25.8494 | 9.78 | 9.78 |
| 9 | 25.6720 | 25.7330 | 9.62 | 9.68 |
| 10 | 25.5419 | 25.5393 | 9.49 | 9.49 |

Training reconstruction loss fell about 60%; validation reconstruction loss fell about 31%. No obvious overfitting on the held-out episodes. Visual inspection of eight fixed validation observations decoded from their latent means shows preserved road geometry and on/off-road distinctions, but blurred boundaries, imperfect car orientation and lost grass/curb detail. These examples do not establish temporal or driving performance. Sampled-latent reconstructions were subsequently evaluated in the dynamics benchmark (Section 8).

![Training curves](results/vae/loss_curves.png)

![Untrained reconstruction](results/vae/reconstruction_epoch_000.png)

![Final reconstruction](results/vae/reconstruction_epoch_010.png)

Selected checkpoint: `models/vae/best.pt` (epoch 10). Freeze V for the next stage. See [VAE summary](results/vae/summary.md), [configuration](results/vae/config.json), [history](results/vae/history.json).

## 6. Latent encoding and Memory training

### 6.1 Encoding

Frozen VAE epoch 10 encodes all 2,000,000 observations at stride 1. Store posterior means and log variances as float16, actions and rewards as float32, and episode metadata in `data/series/`. Latents are sampled in float32 during M training. The original episode split is preserved: 1,798,200 training transitions and 199,800 validation transitions. The initial-state distribution file contains 1,800 training-episode initial posterior distributions. Encoding took 1.50 minutes (22,248.6 observations/s). Checkpoint provenance and split filenames are recorded in `data/series/metadata.json`.

### 6.2 MDN-RNN training

| Setting | Value |
|---|---|
| Device | Apple MPS |
| Epochs | 20 |
| Batch size | 32 episodes |
| Sequence length | 999 transitions |
| Truncated BPTT chunk | 100 transitions (last chunk 99) |
| Adam learning rate | 0.001 |
| Gradient norm clipping | 1.0 |
| Seed | 42 |
| Updates | 11,400 |
| Training transition presentations | 35,964,000 |
| Runtime | 2.33 minutes |

Hidden and cell states reset between episode batches and carry across chunks, detached at chunk boundaries. Training resamples posterior latents; validation uses fixed sampling randomness. Losses are weighted by transition count. No gradient clipping was triggered during the recorded training run.

| Epoch | Train NLL | Validation NLL |
|---:|---:|---:|
| 1 | 1.0379 | 0.9980 |
| 2 | 0.9814 | 0.9736 |
| 3 | 0.9673 | 0.9736 |
| 4 | 0.9590 | 0.9582 |
| 5 | 0.9538 | 0.9555 |
| 6 | 0.9497 | 0.9519 |
| 7 | 0.9473 | 0.9543 |
| 8 | 0.9452 | 0.9511 |
| 9 | 0.9443 | 0.9445 |
| 10 | 0.9408 | 0.9422 |
| 11 | 0.9401 | 0.9432 |
| 12 | 0.9394 | 0.9461 |
| 13 | 0.9377 | 0.9399 |
| 14 | 0.9373 | 0.9431 |
| 15 | 0.9362 | 0.9431 |
| 16 | 0.9348 | 0.9422 |
| 17 | 0.9343 | 0.9389 |
| 18 | 0.9339 | 0.9372 |
| 19 | 0.9329 | 0.9354 |
| 20 | 0.9322 | 0.9354 |

Selected checkpoint: `models/mdn_rnn/best.pt`, epoch 19, validation NLL 0.9353544780. Epoch 20 has the same rounded validation loss but was not selected. One-step likelihood does not establish long-horizon rollout quality.

![MDN-RNN training curves](results/mdn_rnn/loss_curves.png)

See [configuration](results/mdn_rnn/config.json) and [history](results/mdn_rnn/history.json).

## 7. Interactive simulation and diagnostics

- `scripts/dream_rollout.py`: recorded four-panel comparison of actual observations, VAE reconstruction, teacher-forced prediction and autoregressive dreaming. Initial tests used validation episode 10028, 500 frames, 50-frame warmup, temperatures 0.5, 0.8 and 1.0.
- `src/dream_env.py`: frozen V/M inference, initialization from recorded posterior or actual latent/recurrent state, action-conditioned latent rollout without physics. Sanity test: 500 decoded dream steps in 0.937 s (533.6 steps/s), finite states.
- `scripts/play_world_model.py`: local Pygame reality/dream comparison, manual driving, independent or synchronized modes, temperature and resynchronization controls.
- `scripts/play_diagnostics.py`: four live panels, sampled/mean VAE encoding toggle, prediction method selection, temperature slider, pause/single-step and RMSE diagnostics.

### 7.1 Prediction methods

For each latent coordinate, temperature-adjusted mixture probabilities are softmax(logits / temperature).

| Method | Next latent coordinate |
|---|---|
| Stochastic (original approach) | Sample component k, then sample from its Gaussian with standard deviation scaled by sqrt(temperature) |
| Component mean | Mean of the highest-weight component |
| Mixture mean | Probability-weighted mean of all components |

Both mean methods are deterministic for fixed inputs; the component-mean method is invariant to positive temperature changes. Mixture means can average incompatible outcomes. In the website, teacher-forced mixture mean uses the actual observed latent at each step, whereas autoregressive methods feed predicted latents back into M. In a single repeated-prediction sanity test, stochastic predictions differed by mean absolute latent difference 0.8501, while both deterministic methods matched exactly.

Manual tests showed recognizable but blurred VAE and one-step outputs, while free-running dreams often lost road coherence and exhibited unrealistic spinning. Changing temperature or using deterministic inference did not visibly resolve the problem. Identical driving actions do not guarantee identical trajectories once states diverge; plausible divergence is distinct from visually incoherent degradation.

## 8. Baseline prediction-horizon evaluation

### 8.1 Protocol

`scripts/evaluate_dynamics.py` evaluates 50 validation episodes (29 smooth, 12 noisy, 9 random), selected with seed 42. A 100-frame teacher-forced warmup initializes recurrent memory. Each rollout then receives the same recorded actions for up to 500 frames. All methods share the sampled actual latent sequence and initial state. Evaluation horizons: 1, 5, 10, 25, 50, 100, 250, 500 frames (0.02–10 s at 50 Hz).

Comparisons: persistence (repeat initial raw observation), sampled VAE reconstruction, teacher-forced mixture mean, autoregressive mixture/component means at temperature 1, and stochastic autoregression at temperatures 0.1, 0.5, 0.8, 1.0, 2.0 with three trials per episode. Total: 850 autoregressive trajectories, 8,000 metric records, 6.58 s runtime. Teacher forcing always receives actual latent inputs; its plotted horizon denotes evaluation time, not a free-running forecast length.

Metrics: pixel RMSE on RGB values in [0,1], SSIM (scikit-image, channel axis last, data range 1), and latent RMSE against the actual posterior mean. Stochastic latent RMSE includes sampling variance and is not a direct measure of distribution calibration. Reported values are averages over episode/trial records, not independent-trial confidence intervals.

### 8.2 Results

| Method | RMSE 0.02 s | RMSE 1 s | RMSE 10 s | SSIM 0.02 s | SSIM 1 s | SSIM 10 s |
|---|---:|---:|---:|---:|---:|---:|
| persistence | 0.0180 | 0.0700 | 0.0712 | 0.9577 | 0.7354 | 0.7200 |
| vae reconstruction | 0.0233 | 0.0197 | 0.0302 | 0.9090 | 0.9191 | 0.8869 |
| teacher forced mean | 0.0222 | 0.0183 | 0.0295 | 0.9145 | 0.9259 | 0.8915 |
| mixture mean | 0.0222 | 0.0344 | 0.0759 | 0.9145 | 0.8773 | 0.7759 |
| component mean | 0.0223 | 0.0334 | 0.0785 | 0.9143 | 0.8813 | 0.7467 |
| stochastic (T=0.1) | 0.0225 | 0.0342 | 0.0778 | 0.9134 | 0.8774 | 0.7530 |
| stochastic (T=0.5) | 0.0234 | 0.0358 | 0.0778 | 0.9094 | 0.8694 | 0.7567 |
| stochastic (T=0.8) | 0.0240 | 0.0372 | 0.0776 | 0.9065 | 0.8628 | 0.7555 |
| stochastic (T=1) | 0.0244 | 0.0384 | 0.0787 | 0.9045 | 0.8587 | 0.7504 |
| stochastic (T=2) | 0.0266 | 0.0435 | 0.0761 | 0.8953 | 0.8374 | 0.7459 |

![Pixel RMSE](results/dynamics/baseline/mean_rmse.png)

![Structural similarity](results/dynamics/baseline/mean_ssim.png)

![Latent RMSE](results/dynamics/baseline/mean_latent_rmse.png)

![Visual comparison](results/dynamics/baseline/visual_comparison.png)

- Teacher-forced prediction remains close to sampled VAE reconstruction quality. At one frame, raw persistence is better than every learned method; this is a demanding baseline at 50 Hz.
- At one second, every autoregressive method beats persistence in aggregate pixel RMSE. At ten seconds, none does, although all retain higher SSIM than persistence.
- Lower stochastic temperatures generally improve short-horizon similarity, but long-horizon differences are small. Deterministic inference does not eliminate degradation.
- Mixture-mean latent RMSE rises from approximately 0.07 to 0.68 in autoregression, while teacher-forced mixture mean remains near 0.07–0.09. This supports accumulated prediction error as a key failure mode.
- The visual comparison (one smooth episode, 11468) shows recognizable short-horizon predictions, with several dreams losing road coherence by five to ten seconds. Individual trajectories can recover recognizable geometry after deterioration.

### 8.3 Driving-policy breakdown

Stochastic dream at temperature 0.8; means computed from `per_episode_metrics.csv`.

| Policy | Episodes | RMSE at 1 s | RMSE at 10 s |
|---|---:|---:|---:|
| smooth | 29 | 0.0294 | 0.0820 |
| noisy | 12 | 0.0367 | 0.0842 |
| random | 9 | 0.0630 | 0.0547 |

Random driving has approximately 2.14 times the one-second dream RMSE of smooth driving. This is an association, not proof that training coverage caused the difference. Lower ten-second error in random episodes may reflect simpler off-road imagery; this explanation has not been verified.

### 8.4 Limitations and baseline preservation

Pixel similarity penalizes plausible alternative trajectories and may reward simple grass backgrounds. SSIM does not guarantee connected roads or physically valid motion. The visual grid shows only one episode and one stochastic trial per temperature. The benchmark uses a fixed start time and a subset of validation episodes, not an independent final test set. The teacher-forced comparison does not prove action sensitivity; a controlled action intervention or action-shuffling baseline would be needed. The results identify long-horizon instability but do not isolate its cause.

Preserve the original V/M checkpoints, episode split and baseline results before any retraining. The baseline files are [configuration](results/dynamics/baseline/config.json), [aggregate metrics](results/dynamics/baseline/summary.csv) and [per-episode metrics](results/dynamics/baseline/per_episode_metrics.csv). The baseline was retained for comparison with the expanded Memory model (Section 9).

## 9. Expanded dataset and Memory retraining

### 9.1 Motivation and collection

The baseline showed substantially higher short-horizon prediction error under random driving than smooth driving. To improve coverage of difficult states, we added 8,000 episodes, including deliberate road departures, recovery attempts and extreme control inputs. The original VAE remains frozen; only Memory is retrained. This is an engineering extension, not a controlled causal ablation.

| Collection policy | Initial | Additional | Combined |
|---|---:|---:|---:|
| Smooth | 1,207 | 2,293 | 3,500 |
| Noisy | 493 | 2,007 | 2,500 |
| Random | 300 | 1,700 | 2,000 |
| Recovery | 0 | 1,500 | 1,500 |
| Extreme | 0 | 500 | 500 |
| Total | 2,000 | 8,000 | 10,000 |

Recovery policies alternate ordinary driving, deliberate departures and recovery attempts. Extreme policies include hard steering, braking, acceleration, coasting and alternating steering. Additional seeds: 12000–19999. All additional episodes are training-only; the original 200 validation episodes are unchanged. Collection uses six workers and compressed episode files. Variable-length episodes are retained rather than discarding early terminations.

- Additional observations: 7,996,219; valid transitions: 7,988,219.
- Combined observations: 9,996,219; valid transitions: 9,986,219.
- Combined split: 9,800 training episodes (9,786,419 transitions), 200 validation episodes (199,800 transitions).
- Additional latent encoding: approximately 5.82 minutes, using the same frozen VAE checkpoint.
- `data/series_combined/` uses hard links to the original and expanded encoded files, with merged metadata and verified checkpoint identity.

### 9.2 Retraining

Train a fresh MDN-RNN with the same architecture, optimizer, batch size, truncated BPTT length and validation protocol. Pad variable-length batches and mask invalid transitions in the likelihood and metric aggregation. Carry recurrent states across chunks and detach at chunk boundaries.

| Setting / result | Baseline | Expanded |
|---|---:|---:|
| Training episodes | 1,800 | 9,800 |
| Validation episodes | 200 | 200 |
| Epochs | 20 | 20 |
| Optimizer updates | 11,400 | 61,400 |
| Training time (minutes) | 2.33 | 16.73 |
| Best epoch | 19 | 20 |
| Best validation NLL | 0.9354 | 0.9231 |

Expanded training used Apple MPS, Adam (0.001), batch size 32, chunk length 100 and gradient clipping threshold 1.0; no clipping was triggered. Validation NLL decreased from 0.9530 at epoch 1 to 0.9231 at epoch 20. The improvement relative to baseline is approximately 1.3%. The expanded run also receives more optimizer updates, so the effect of dataset composition cannot be isolated from training exposure.

Selected Memory: `models/mdn_rnn_expanded/best.pt` (epoch 20). Original baseline checkpoint retained. See `results/mdn_rnn_expanded/` for configuration, history and curves.

### 9.3 Expanded dynamics evaluation

Repeat Section 8's protocol on the same 50 validation episodes, using the same VAE and evaluation horizons. The expanded evaluation produced 8,000 records in approximately 6.19 seconds.

| Method | RMSE 0.02 s | RMSE 1 s | RMSE 10 s | SSIM 0.02 s | SSIM 1 s | SSIM 10 s |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | 0.0180 | 0.0700 | 0.0712 | 0.9577 | 0.7354 | 0.7200 |
| VAE reconstruction | 0.0233 | 0.0197 | 0.0302 | 0.9090 | 0.9191 | 0.8869 |
| Teacher forced mean | 0.0221 | 0.0182 | 0.0291 | 0.9150 | 0.9261 | 0.8923 |
| Mixture mean | 0.0221 | 0.0282 | 0.0816 | 0.9150 | 0.8986 | 0.7536 |
| Component mean | 0.0222 | 0.0293 | 0.0836 | 0.9149 | 0.8967 | 0.7518 |
| Stochastic (T=0.1) | 0.0224 | 0.0291 | 0.0819 | 0.9139 | 0.8953 | 0.7534 |
| Stochastic (T=0.5) | 0.0233 | 0.0296 | 0.0814 | 0.9099 | 0.8909 | 0.7505 |
| Stochastic (T=0.8) | 0.0239 | 0.0316 | 0.0811 | 0.9071 | 0.8844 | 0.7504 |
| Stochastic (T=1) | 0.0243 | 0.0316 | 0.0818 | 0.9054 | 0.8824 | 0.7466 |
| Stochastic (T=2) | 0.0264 | 0.0356 | 0.0808 | 0.8959 | 0.8662 | 0.7404 |

At T=0.8, one-second RMSE improves from 0.0372 to 0.0316 (15.1% reduction), and SSIM improves from 0.8628 to 0.8844. Mixture-mean one-second RMSE improves from 0.0344 to 0.0282 (18.0%). However, T=0.8 ten-second RMSE worsens from 0.0776 to 0.0811 (4.5%). Expanded training improves short-horizon fidelity but does not resolve long-horizon drift. Pixel similarity also penalizes plausible alternative roads.

![Expanded pixel RMSE](results/dynamics/expanded/mean_rmse.png)

![Expanded structural similarity](results/dynamics/expanded/mean_ssim.png)

![Expanded latent RMSE](results/dynamics/expanded/mean_latent_rmse.png)

![Expanded visual comparison](results/dynamics/expanded/visual_comparison.png)

Manual diagnostics indicated that steering according to the dream itself rather than the diverged real track can improve the qualitative experience. This is not a measured improvement in physical fidelity. Select the expanded model for the final demonstration based on validation likelihood and short-horizon improvements, not universal superiority. The website visualizes the selected smooth-driving validation episode 10111 across prediction strategies and horizons. No additional V/M retraining or formal action-sensitivity intervention was completed.

## 10. Controller training and evaluation

### 10.1 Policy and optimization

The Controller is implemented in `src/controller.py`. With frozen V and expanded M, concatenate sampled latent z (32) and LSTM hidden state h (256):

$$u_t=\tanh([z_t;h_t]^T W+b),\qquad W\in\mathbb R^{288\times3},\ b\in\mathbb R^3.$$

Actions are steering $u_1$, gas $(u_2+1)/2$, and brake $\max(0,u_3)$. There are 867 trainable parameters. No privileged track geometry enters C. The cell state is used internally by M but is not an input to C. Optimize the negative mean cumulative environment reward with CMA-ES [[7](https://arxiv.org/abs/1604.00772)], using real physics rollouts, not dream-only training.

| Setting | Value |
|---|---:|
| Population | 32 |
| Rollouts per candidate | 4 |
| Generations | 100 |
| Initial CMA-ES sigma | 0.1 |
| Seed | 42 |
| Maximum frames per rollout | 1,000 |
| CPU workers | 6 |
| Candidate evaluations | 3,200 |
| Rollouts | 12,800 |
| Runtime | 92.08 minutes |

Each generation shares four newly drawn track seeds across candidates; VAE sampling is seeded per rollout. CPU inference with one PyTorch thread per worker was faster than the tested MPS configuration. Each worker loads frozen V/M once. `src/rollout.py`, `src/parallel_rollout.py` and `scripts/train_controller.py` implement the training pipeline.

Generation 1 mean reward: -34.80; generation 100 mean: 735.96; generation 100 best candidate: 825.46. Highest observed candidate mean during training: 903.90. Final sigma: 0.12485. Save both the best observed candidate (`best.npz`) and the final CMA-ES distribution mean (`latest.npz`) under `models/controller/`. Training rewards across generations use different tracks and are not directly comparable as fixed-set evaluations. The saved parameters do not constitute a full resumable CMA-ES optimizer checkpoint.

### 10.2 Held-out checkpoint comparison

`scripts/evaluate_controller.py` evaluates both checkpoints on the same 100 previously unseen track seeds, outside the collection and training seed ranges, with a 1,000-frame cap. The seed list and individual returns are saved in `results/controller/evaluation.json`. Evaluation took 80.49 seconds.

| Metric | Best observed candidate | Final CMA-ES mean |
|---|---:|---:|
| Mean reward | 761.91 | 787.27 |
| Population standard deviation | 148.90 | 155.62 |
| Median | 791.25 | 860.07 |
| Minimum | 255.17 | 301.25 |
| Maximum | 922.30 | 919.40 |
| Scores >= 900 | 13/100 | 26/100 |

Select `models/controller/latest.npz` for deployment: the Controller defined by the final CMA-ES **parameter** mean. The population mean reward plotted over training is a different quantity: the average reward of the 32 candidates within a generation. The 100-track set was used for checkpoint selection, so these are held-out selection results, not an independent final test. The threshold count uses **reward ≥ 900** (13 versus 26 episodes); neither checkpoint achieved a mean reward of 900. See `results/controller/history.json`, `config.json` and `evaluation.json` for recorded results.

## 11. Browser implementation and interactive demonstration

### 11.1 Model export and verification

Export the selected frozen VAE and expanded MDN-RNN using ONNX opset 17 with fixed batch size 1 and explicit recurrent state inputs/outputs (`scripts/export_models.py`). Export the final Controller mean as JSON weights and biases; export the original 1,800 training initial posterior distributions as JSON.

| Asset | Input | Output | Approximate size |
|---|---|---|---:|
| VAE encoder | 1 x 3 x 64 x 64 | mu, log variance (1 x 32 each) | 3.03 MB |
| VAE decoder | 1 x 32 | 1 x 3 x 64 x 64 | 14.37 MB |
| MDN-RNN | z, action, h, c | logits, means, log stds, next h/c | 1.70 MB |
| Initial posterior JSON | — | 1,800 pairs of 32-D vectors | 1.92 MB |
| Controller JSON | z, h | 3 bounded actions (computed in JS) | small |

Total before Controller JSON: approximately 21.02 MB. ONNX checker passed. Python ONNX Runtime versus PyTorch comparisons passed 100 trials for encoder/decoder and 100 consecutive recurrent steps (rtol 1e-4, atol 1e-5). Worst absolute errors: encoder mu 3.338e-6, log variance 3.099e-6, decoder 3.576e-7; recurrent logits 7.153e-6, means 8.345e-7, log stds 5.347e-7, h 2.235e-7, c 1.192e-6. JavaScript Controller versus Python passed 100/100 random input pairs, maximum absolute error 3.099442e-6 (tolerance 1e-5). These tests verify exported computation, not end-to-end browser/Python equivalence.

### 11.2 Browser physics and inference

The Vite application lives in `demo/browser/`. `src/physics/car-dynamics.js` and `car-racing.js` port the original v0 dynamics and track generation to JavaScript using Planck.js. `renderer.js` uses Canvas 2D, with a 96 x 96 observation renderer resized to 64 x 64 CHW normalized RGB and a separate 480 x 480 supersampled display. Physics runs at 50 Hz. The JavaScript RNG and Canvas rasterization differ from the Python implementation; equal numeric seeds do not imply identical tracks across runtimes. Exact physics and pixel parity have not been established.

`src/world-model.js` loads ONNX Runtime Web WASM sessions (one thread), encodes observations, advances recurrent memory and decodes predicted latents. `src/sampling.js` implements posterior reparameterization and factored MDN sampling. Positive temperature divides mixture logits and scales standard deviations by its square root. T=0 is a special deterministic highest-weight component-mean mode. `src/controller.js` evaluates the linear policy. Model assets are fetched from the [Hugging Face model repository](https://huggingface.co/our-world-models/world-models-carracing), pinned in `demo/browser/src/model-config.js` to revision `0549c9ad38d7153fd0328865f55135e644160ab5`. The public static site runs ONNX inference in the browser; it does not require a model-inference server.

### 11.3 User controls and state flow

| Environment | Behavior |
|---|---|
| Reality | Physics simulation only |
| Dream | Neural autoregression only after initialization from a real observation |
| Comparison | Both environments, initially synchronized, receiving identical actions |

| Driving Policy | Action source |
|---|---|
| Manual | Arrow keys |
| Autopilot — Reality | C receives freshly sampled real VAE latent and real recurrent memory |
| Autopilot — Dream | C receives predicted latent and dream recurrent memory |

Incompatible policy/environment combinations are disabled. Reality-guided Autopilot samples the posterior to match training; manual and dream-guided initialization use posterior means. Both panels start from the same encoded observation and zero recurrent states. Reality memory advances using the current actual latent and action before physics advances; dream memory and latent advance autoregressively. Synchronization copies Reality's current latent and recurrent states into the dream. In the browser comparison, a selectable synchronization interval (from one frame through 500 frames or never) controls how long autoregressive prediction runs before the next reset. Restart preserves the track seed, New Track increments it, and changing environment or policy resets the episode paused. The original zoom-in sequence is retained.

Comparison originally stopped both simulations when Reality terminated. The revised logic freezes Reality and permits dream-guided Autopilot to continue, disables resync after Reality termination, and restores resync on restart. This continuation branch still needs explicit verification on a run that reaches the playfield boundary. Browser episodes do not currently enforce the Python evaluation's 1,000-frame cap. Dream has no reward or termination head; display dream age rather than inventing a dream score. Window blur pauses playback.

### 11.4 Qualitative browser observations and limitations

- Reality-guided Autopilot on browser seed 42 achieved approximately 766.2 reward and 86.8% track coverage after 1,017 steps in one observed run. This is not part of the 100-track Python evaluation.
- Rapid left/right corrections cause visible shaking. Display-only angular smoothing (coefficient 0.12, shortest-angle interpolation, reset on new car) reduces camera response without changing observations or actions. Steering oscillation remains; reward optimization did not explicitly penalize it. Posterior sampling may contribute, but this was not isolated experimentally.
- Dream-guided Autopilot at T=0 sometimes immediately leaves the road and enters repetitive off-road circling. At T=0.5 and 0.8 some trials retain recognizable roads while Reality diverges; others lose road coherence and circle off-road. A comparison trial at T=0.5 terminated Reality after 562 steps (11.24 s), while the dream still showed a road. The previous shared termination logic cut the dream short.
- In an Imagination-only trial at T=0.8, the car appeared on a recognizable road after 894 dream steps (17.88 s) with zero physics steps after initialization. The user observed mostly on-road driving in this trial. This demonstrates functional closed-loop neural simulation, not measured track completion, speed or physical accuracy.
- Browser inference throughput in observed comparison runs was roughly 157–177 steps/s, and one dream-only run displayed 226.9 steps/s. These are live processing-throughput readings, not simulation clock rates or formal cross-device benchmarks.

C was trained in Reality and can encounter unfamiliar predicted states in Imagination. Autoregressive errors and deterministic mode collapse are plausible contributors to failures, but no causal isolation was performed. Stochastic sampling can produce more coherent trajectories in some runs without guaranteeing navigation. Browser trials are qualitative and unseeded at the sampling level; no aggregate dream-driving success rate is claimed. Keep experimental dream Autopilot as a demonstration of both capabilities and limitations. No steering-action smoothing or Controller retraining was performed.

### 11.5 Deployment status

An initial browser implementation is publicly accessible at [World Models — Interactive Website](https://cadyehoffmann.github.io/world-models/), served from GitHub Pages using the static Vite build. The source is in [cadyehoffmann/world-models](https://github.com/cadyehoffmann/world-models); exported inference assets are hosted on [Hugging Face](https://huggingface.co/our-world-models/world-models-carracing). The deployment workflow is `.github/workflows/deploy.yml` and builds `demo/browser/` for the repository-specific base path.

The public deployment establishes basic site hosting, model retrieval and browser inference. **The substantially expanded article, training graphics, interactive prediction charts, temperature videos, and recent styling/citation edits are local work and are not yet confirmed deployed.** Before the next release: run `npm run build`, review generated assets, commit and push the intended source and public files, confirm the GitHub Actions result, and test the updated public URL. Cross-browser behavior, accessibility, attribution completeness and independent dream continuation after Reality termination remain verification items.

### 11.6 Interactive research article and results presentation

The site is structured as a research article with an embedded playable simulation. It includes Introduction, Related Work, Methods (architecture and training), Experiments & Results, Conclusion and References, plus a navigation bar with section and subsection dropdown menus. The Abstract, Introduction, Related Work, Conclusion and architecture-explainer integration remain joint writing/integration work.

Interactive and static result components developed locally include:

- **Training pipeline:** SVG showing initial data collection, VAE training, expanded collection, baseline and expanded Memory training, and Controller optimization. Solid arrows indicate the training workflow; dashed arrows indicate reuse of frozen components.
- **Training histories:** VAE losses, baseline/expanded Memory validation and training NLL, and Controller CMA-ES generation rewards.
- **Experiment 1 — Training Distribution Expansion:** policy-distribution chart and policy driving trajectories, plus quantitative comparisons of baseline versus expanded Memory.
- **Experiment 2 — Prediction Horizon:** selectable RMSE, SSIM and latent RMSE across prediction horizons, comparison of persistence, VAE reconstruction, one-step teacher forcing, AMM, ACM and AS, and a visual grid for validation episode 10111.
- **Experiment 3 — Sampling Temperature:** interactive Gaussian-mixture explanation; temperature-versus-error plots; a temperature-sensitivity analysis; and synchronized ground-truth and autoregressive videos.
- **Controller Performance:** distribution and summary table from the 100 shared checkpoint-selection tracks.

The browser article source is `demo/browser/index.html`; related scripts include `demo/browser/src/charts.js`, `temperature.js`, `temperature-videos.js`, `navigation.js`, and `scripts/generate_article_figures.py`. Many graphics and videos live under `demo/browser/public/figures/` and `demo/browser/public/videos/`. Figure design, citations and final consistency checks remain in progress.

### 11.7 Temperature sensitivity and synchronized video evaluation

Sampling-temperature analysis uses the expanded Memory checkpoint, the same validation episodes and a 100-frame teacher-forced warmup before autoregressive prediction. The five stochastic AS settings are τ ∈ {0.1, 0.5, 0.8, 1.0, 2.0}; AMM (τ = 1) and ACM (AS, τ = 0) serve as deterministic references. Sampling temperature affects mixture-component probabilities and Gaussian variance, but lower temperature does not guarantee better accuracy or more plausible imagery.

For each episode and horizon, the temperature-sensitivity statistic is the maximum minus the minimum **mean prediction RMSE across the five stochastic temperatures**, where means are averaged over three trials. It measures variation in quantitative error, not how visually different the trajectories appear. The analysis selects five *illustrative*, contrasting validation episodes rather than a representative or random sample:

| Episode | Collection policy | Illustrative selection |
|---|---|---|
| 11357 | Smooth | High sensitivity at five seconds |
| 11580 | Noisy | High sensitivity at five seconds |
| 10476 | Random | High sensitivity at ten seconds |
| 10563 | Random | Low sensitivity at five seconds |
| 11285 | Smooth | High smooth-policy sensitivity at one second |

The browser shows eight synchronized videos for each episode: ground truth, AMM, ACM and five stochastic temperatures, for **40 videos total**. All autoregressive predictions start from the same states and receive the same recorded action sequence within an episode. The video playback interface supports episode selection, play/pause/restart, playback speed and timeline scrubbing. `scripts/analyze_temperature.py`, `scripts/capture_trajectories.py`, and `scripts/render_temperature_videos.py` implement analysis, capture and rendering; the browser player is `demo/browser/src/temperature-videos.js`.

These examples are qualitative, and one displayed trial per setting does not establish statistical robustness. Predicted trajectories may remain visually recognizable even as pixel error rises, or achieve relatively low pixel error through static and visually simple scenes.

## 12. Original benchmarks (not our results)

The original paper reports CarRacing scores over 100 trials [[1](https://arxiv.org/abs/1803.10122), Table [1](https://arxiv.org/abs/1803.10122)]: V-only controller 632 ± 251; V with hidden-layer controller 788 ± 141; full V+M controller 906 ± 21. The historical solving threshold was 900. Our selected controller achieved 787.27 ± 155.62 on 100 held-out Python tracks (Section 10). Direct comparison is limited by environment, dataset, optimization budget and evaluation differences.

## 13. Progress and next steps

- [x] Adapt original environment and implement renderer/manual play.
- [x] Collect and validate dataset.
- [x] Implement and train VAE; inspect reconstructions.
- [x] Encode all frames with frozen VAE; preserve episode split and alignment.
- [x] Implement and benchmark MDN-RNN; train and validate.
- [x] Evaluate one-step and autoregressive prediction fidelity; build live diagnostics.
- [x] Expand training coverage, retrain Memory and compare prediction horizons.
- [x] Optimize and evaluate Controller on held-out seeds.
- [x] Export models and verify numerical agreement.
- [x] Build and locally test browser physics, neural inference and driving modes.
- [x] Document current results and limitations.
- [ ] Review repository contents and preserve baseline/final results and licenses.
- [x] Host model assets on Hugging Face Hub with pinned browser revision.
- [x] Deploy an initial website to GitHub Pages and load hosted ONNX models.
- [x] Implement interactive training, prediction-horizon, temperature and Controller result visualizations locally.
- [x] Render selected-episode temperature comparison videos and add synchronized browser controls locally.
- [ ] Finish collaborative article writing and architecture-explainer integration.
- [ ] Finalize inline citations, reference backlinks, attribution and browser styling.
- [ ] Audit repository assets, run a clean production build and deploy the latest local changes.
- [ ] Test the updated public release, responsive layouts, browser playback and independent dream continuation.

Deferred: formal action-sensitivity experiments, controlled dataset ablations, independent final Controller test, dream-only Controller training and further optimization. These are limitations or future work, not completed experiments. The temperature comparison is a sampled-rollout sensitivity analysis, not a controlled causal proof of the impact of temperature on physical driving performance.

## 14. References and provenance

[1] Ha, D., & Schmidhuber, J. (2018). *World Models*. [arXiv:1803.10122](https://arxiv.org/abs/1803.10122). [Interactive article](https://worldmodels.github.io/). DOI: [10.5281/zenodo.1207631](https://doi.org/10.5281/zenodo.1207631).

[2] Ha, D., & Schmidhuber, J. (2018). *Recurrent World Models Facilitate Policy Evolution*. Advances in Neural Information Processing Systems 31, 2451–2463. [Published paper](https://papers.nips.cc/paper/7512-recurrent-world-models-facilitate-policy-evolution).

[3] Ha, D. *WorldModelsExperiments*, original implementation and reproduction instructions (MIT). [Repository](https://github.com/hardmaru/WorldModelsExperiments), [CarRacing instructions](https://github.com/hardmaru/WorldModelsExperiments/tree/master/carracing). Cite [[1](https://arxiv.org/abs/1803.10122), [2](https://papers.nips.cc/paper/7512-recurrent-world-models-facilitate-policy-evolution)] when discussing the method; cite this repository for implementation-specific details.

[4] OpenAI Gym contributors; CarRacing by Oleg Klimov. [Gym 0.9.4 source distribution](https://pypi.org/project/gym/0.9.4/). Source of adapted `car_racing.py` and `car_dynamics.py`.

[5] Farama Foundation. [Gymnasium CarRacing source and version history](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/box2d/car_racing.py); [release notes](https://gymnasium.farama.org/gymnasium_release_notes/).

[6] Kingma, D. P., & Welling, M. (2014). *Auto-Encoding Variational Bayes*. [arXiv:1312.6114](https://arxiv.org/abs/1312.6114). Background for VAE and reparameterization.

[7] Hansen, N. (2016). *The CMA Evolution Strategy: A Tutorial*. [arXiv:1604.00772](https://arxiv.org/abs/1604.00772). Background for controller optimization.

[8] [Modern PyTorch World Models reference](https://github.com/abhi183/world-model), consulted during planning; not the source of the original architecture. Verify license and record any actual code reuse before redistribution.

### Attribution maintenance

Keep original copyright/license notices for adapted Gym code and any reused code. The consulted upstream repository commits are recorded in `THIRD_PARTY_NOTICES.md`; verify installed package versions and third-party licensing before the next release. The original World Models implementation requests the conference citation [[2](https://papers.nips.cc/paper/7512-recurrent-world-models-facilitate-policy-evolution)]; both article and conference BibTeX entries are retained in `references.bib`. Cite external sources inline and distinguish our measurements from published results. Update this document after each milestone; detailed raw results remain in `results/`.
