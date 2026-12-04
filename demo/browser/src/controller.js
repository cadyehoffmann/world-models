import { MODEL_BASE_URL } from "./model-config.js";

export class Controller {
    constructor() {
        this.latentDim = 32;
        this.hiddenDim = 256;
        this.inputDim = 288;
        this.actionDim = 3;

        this.weights = null;
        this.bias = null;
    }

    async load(
        path = `${MODEL_BASE_URL}controller.json`
    ) {
        const response = await fetch(path);

        if (!response.ok) {
            throw new Error("Failed to load Controller.");
        }

        const data = await response.json();

        this.weights = Float32Array.from(data.weights.flat());
        this.bias = Float32Array.from(data.bias);

        if (this.weights.length !== 864 ||
            this.bias.length !== 3) {
            throw new Error("Invalid Controller dimensions.");
        }

        console.log("Controller loaded: 867 parameters");
    }

    act(z, h) {
        if (!this.weights || !this.bias) {
            throw new Error("Controller has not been loaded.");
        }

        if (z.length !== 32 || h.length !== 256) {
            throw new Error("Invalid Controller input dimensions.");
        }

        const features = new Float32Array(this.inputDim);

        features.set(z, 0);
        features.set(h, this.latentDim);

        const action = new Float32Array(this.actionDim);

        for (let j = 0; j < this.actionDim; j++) {
            let value = this.bias[j];

            for (let i = 0; i < this.inputDim; i++) {
                value += features[i] *
                    this.weights[i * this.actionDim + j];
            }

            action[j] = Math.tanh(value);
        }

        // Steering: [-1, 1]
        // Gas: [0, 1]
        // Brake: [0, 1]

        action[1] = (action[1] + 1) / 2;
        action[2] = Math.max(0, Math.min(1, action[2]));

        return action;
    }
}