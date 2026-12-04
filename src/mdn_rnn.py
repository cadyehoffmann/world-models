
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MDNRNN(nn.Module):

    def __init__(
        self,
        latent_dim=32,
        action_dim=3,
        hidden_dim=256,
        num_mixtures=5
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_mixtures = num_mixtures

        self.lstm = nn.LSTM(
            input_size=latent_dim + action_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )

        self.mdn = nn.Linear(
            hidden_dim,
            latent_dim * num_mixtures * 3
        )

    def initial_state(self, batch_size):
        parameter = next(self.parameters())

        h = parameter.new_zeros(
            1, batch_size, self.hidden_dim
        )

        c = parameter.new_zeros(
            1, batch_size, self.hidden_dim
        )

        return h, c

    def forward(self, z, action, hidden=None):
        # z:      (B, T, 32)
        # action: (B, T, 3)

        x = torch.cat([z, action], dim=-1)

        output, hidden = self.lstm(x, hidden)

        # output: (B, T, 256)
        params = self.mdn(output)

        batch_size, seq_len, _ = params.shape

        params = params.reshape(
            batch_size,
            seq_len,
            self.latent_dim,
            3,
            self.num_mixtures
        )

        logits = params[..., 0, :]
        means = params[..., 1, :]
        log_stds = params[..., 2, :]

        # Numerical stability.
        log_stds = torch.clamp(
            log_stds,
            min=-7.0,
            max=2.0
        )

        return logits, means, log_stds, hidden

    @torch.no_grad()
    def sample_next(
        self,
        z,
        action,
        hidden=None,
        temperature=1.0
    ):
        if temperature <= 0:
            raise ValueError(
                "Temperature must be positive"
            )

        # Single-timestep inputs.
        # z:      (B, 32)
        # action: (B, 3)

        logits, means, log_stds, hidden = self(
            z.unsqueeze(1),
            action.unsqueeze(1),
            hidden
        )

        logits = logits[:, -1]
        means = means[:, -1]
        log_stds = log_stds[:, -1]

        # Temperature-adjusted mixture probabilities.
        probabilities = F.softmax(
            logits / temperature,
            dim=-1
        )

        # Sample one component independently
        # for each latent dimension.
        indices = torch.multinomial(
            probabilities.reshape(
                -1, self.num_mixtures
            ),
            num_samples=1
        )

        indices = indices.reshape(
            z.shape[0],
            self.latent_dim,
            1
        )

        selected_means = torch.gather(
            means, -1, indices
        ).squeeze(-1)

        selected_log_stds = torch.gather(
            log_stds, -1, indices
        ).squeeze(-1)

        selected_stds = (
            torch.exp(selected_log_stds)
            * math.sqrt(temperature)
        )

        epsilon = torch.randn_like(selected_means)

        z_next = (
            selected_means
            + selected_stds * epsilon
        )

        return z_next, hidden


def mdn_loss(logits, means, log_stds, target):
    # Distribution parameters: (B, T, 32, 5)
    # Target:                  (B, T, 32)

    target = target.unsqueeze(-1)

    log_weights = F.log_softmax(
        logits, dim=-1
    )

    normalized_error = (
        (target - means)
        * torch.exp(-log_stds)
    )

    log_gaussian = (
        -0.5 * normalized_error.pow(2)
        - log_stds
        - 0.5 * math.log(2.0 * math.pi)
    )

    log_probability = torch.logsumexp(
        log_weights + log_gaussian,
        dim=-1
    )

    return -log_probability.mean()
