import numpy as np


class Controller:

    def __init__(self, latent_dim=32, hidden_dim=256):

        self.input_dim = latent_dim + hidden_dim
        self.action_dim = 3

        self.num_params = (
            self.input_dim * self.action_dim
            + self.action_dim
        )

        self.weights = np.zeros(
            (self.input_dim, self.action_dim),
            dtype=np.float32
        )

        self.bias = np.zeros(
            self.action_dim,
            dtype=np.float32
        )

    def set_parameters(self, parameters):

        parameters = np.asarray(
            parameters, dtype=np.float32
        ).reshape(-1)

        if parameters.size != self.num_params:
            raise ValueError(
                f"Expected {self.num_params} parameters"
            )

        split = self.input_dim * self.action_dim

        self.weights = parameters[:split].reshape(
            self.input_dim, self.action_dim
        )

        self.bias = parameters[split:]

    def get_parameters(self):

        return np.concatenate([
            self.weights.flatten(),
            self.bias
        ])

    def act(self, z, h):

        features = np.concatenate([
            np.asarray(z).reshape(-1),
            np.asarray(h).reshape(-1)
        ])

        action = np.tanh(
            features @ self.weights + self.bias
        )

        # Steering: [-1, 1]
        # Gas: [0, 1]
        # Brake: [0, 1]

        action[1] = (action[1] + 1.0) / 2.0
        action[2] = np.clip(action[2], 0.0, 1.0)

        return action.astype(np.float32)