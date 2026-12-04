
from pathlib import Path

import numpy as np
import torch

from .vae import ConvVAE
from .mdn_rnn import MDNRNN
from .preprocessing import preprocess_observation


class DreamEnvironment:

    def __init__(
        self,
        vae_checkpoint="models/vae/best.pt",
        rnn_checkpoint="models/mdn_rnn/best.pt",
        initial_z_path="data/series/initial_z.npz",
        temperature=0.8,
        device=None
    ):

        if device is None:
            device = (
                "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )

        self.device = torch.device(device)
        self.temperature = temperature

        self.vae = ConvVAE()
        self.rnn = MDNRNN()

        vae_state = torch.load(
            vae_checkpoint,
            map_location="cpu",
            weights_only=False
        )

        rnn_state = torch.load(
            rnn_checkpoint,
            map_location="cpu",
            weights_only=False
        )

        self.vae.load_state_dict(
            vae_state["model_state_dict"]
        )

        self.rnn.load_state_dict(
            rnn_state["model_state_dict"]
        )

        self.vae.to(self.device).eval()
        self.rnn.to(self.device).eval()

        self.vae.requires_grad_(False)
        self.rnn.requires_grad_(False)

        with np.load(
            initial_z_path,
            allow_pickle=False
        ) as data:

            self.initial_mu = torch.from_numpy(
                data["mu"].astype(np.float32)
            ).to(self.device)

            self.initial_logvar = torch.from_numpy(
                data["logvar"].astype(np.float32)
            ).to(self.device)

        self.z = None
        self.hidden = None
        self.steps = 0

    @torch.inference_mode()
    def encode(self, observation, sample=True):

        observation = preprocess_observation(
            observation
        )

        x = (
            torch.from_numpy(observation)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(self.device, dtype=torch.float32)
            / 255.0
        )

        mu, logvar = self.vae.encode(x)

        if sample:
            return self.vae.reparameterize(
                mu, logvar
            )

        return mu

    @torch.inference_mode()
    def reset(
        self,
        observation=None,
        latent=None,
        hidden=None
    ):

        if latent is not None:

            self.z = latent.detach().clone().to(
                self.device
            ).reshape(1, 32)

        elif observation is not None:

            self.z = self.encode(observation)

        else:

            index = np.random.randint(
                len(self.initial_mu)
            )

            mu = self.initial_mu[index:index + 1]

            logvar = self.initial_logvar[
                index:index + 1
            ]

            self.z = self.vae.reparameterize(
                mu, logvar
            )

        if hidden is None:

            self.hidden = self.rnn.initial_state(1)

        else:

            self.hidden = tuple(
                state.detach().clone().to(self.device)
                for state in hidden
            )

        self.steps = 0

        return self.render()

    @torch.inference_mode()
    def advance_memory(self, z, action, hidden):

        action = torch.as_tensor(
            action,
            dtype=torch.float32,
            device=self.device
        ).reshape(1, 1, 3)

        _, _, _, next_hidden = self.rnn(
            z.reshape(1, 1, 32),
            action,
            hidden
        )

        return next_hidden

    @torch.inference_mode()
    def step(self, action):

        if self.z is None:
            raise RuntimeError(
                "Reset the dream environment first"
            )

        action = np.asarray(
            action, dtype=np.float32
        ).reshape(3)

        action = np.clip(
            action,
            [-1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0]
        )

        action = torch.as_tensor(
            action,
            dtype=torch.float32,
            device=self.device
        ).reshape(1, 3)

        self.z, self.hidden = self.rnn.sample_next(
            self.z,
            action,
            self.hidden,
            temperature=self.temperature
        )

        self.steps += 1

        return self.render()

    @torch.inference_mode()
    def render(self):

        image = self.vae.decode(self.z)[0]

        return (
            image.permute(1, 2, 0)
            .clamp(0, 1)
            .mul(255)
            .round()
            .to(torch.uint8)
            .cpu()
            .numpy()
        )

    def set_temperature(self, temperature):

        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError(
                "Temperature must be finite and positive"
            )

        self.temperature = float(temperature)

    def get_state(self):

        return {
            "z": self.z.detach().clone(),
            "h": self.hidden[0].detach().clone(),
            "c": self.hidden[1].detach().clone(),
            "steps": self.steps,
            "temperature": self.temperature
        }
