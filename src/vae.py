
import torch
import torch.nn as nn


class ConvVAE(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()

        self.latent_dim = latent_dim

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),

            nn.Conv2d(64, 128, kernel_size=4, stride=2),
            nn.ReLU(),

            nn.Conv2d(128, 256, kernel_size=4, stride=2),
            nn.ReLU(),

            nn.Flatten()
        )

        # Latent distribution
        self.fc_mu = nn.Linear(1024, latent_dim)
        self.fc_logvar = nn.Linear(1024, latent_dim)

        # Decoder projection
        self.fc_decode = nn.Linear(latent_dim, 1024)

        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                1024, 128, kernel_size=5, stride=2
            ),
            nn.ReLU(),

            nn.ConvTranspose2d(
                128, 64, kernel_size=5, stride=2
            ),
            nn.ReLU(),

            nn.ConvTranspose2d(
                64, 32, kernel_size=6, stride=2
            ),
            nn.ReLU(),

            nn.ConvTranspose2d(
                32, 3, kernel_size=6, stride=2
            ),
            nn.Sigmoid()
        )

    def encode(self, x):
        features = self.encoder(x)

        mu = self.fc_mu(features)
        logvar = self.fc_logvar(features)

        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        epsilon = torch.randn_like(std)

        return mu + std * epsilon

    def decode(self, z):
        features = self.fc_decode(z)

        features = features.reshape(
            -1, 1024, 1, 1
        )

        return self.decoder(features)

    def forward(self, x):
        mu, logvar = self.encode(x)

        z = self.reparameterize(mu, logvar)

        reconstruction = self.decode(z)

        return reconstruction, mu, logvar, z


def vae_loss(
    reconstruction,
    x,
    mu,
    logvar,
    kl_tolerance=0.5
):
    # Reconstruction loss per observation
    reconstruction_loss = (
        (reconstruction - x)
        .pow(2)
        .flatten(start_dim=1)
        .sum(dim=1)
        .mean()
    )

    # KL divergence per observation
    kl_per_sample = -0.5 * torch.sum(
        1 + logvar - mu.pow(2) - logvar.exp(),
        dim=1
    )

    # Original implementation's KL tolerance
    kl_floor = kl_tolerance * mu.shape[1]

    kl_loss = torch.clamp(
        kl_per_sample, min=kl_floor
    ).mean()

    total_loss = reconstruction_loss + kl_loss

    return total_loss, reconstruction_loss, kl_loss
