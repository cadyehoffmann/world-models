import * as ort from "onnxruntime-web";
import { MODEL_BASE_URL } from "./model-config.js";

import {
    reparameterize,
    sampleMDN,
    sampleInitialLatent
} from "./sampling.js";


export class WorldModel {

    constructor(modelPath = MODEL_BASE_URL) {
        this.modelPath = modelPath.replace(/\/+$/, "");

        this.encoder = null;
        this.decoder = null;
        this.rnn = null;
        this.initialDistribution = null;

        this.latentDim = 32;
        this.hiddenDim = 256;

        this.temperature = 0.0;
        this.method = "stochastic";

        this.z = null;
        this.h = null;
        this.c = null;

        this.steps = 0;
    }


    async load() {

        ort.env.wasm.numThreads = 1;

        const options = {
            executionProviders: ["wasm"],
            graphOptimizationLevel: "all"
        };

        const [encoder, decoder, rnn, response] =
            await Promise.all([
                ort.InferenceSession.create(
                    `${this.modelPath}/encoder.onnx`,
                    options
                ),
                ort.InferenceSession.create(
                    `${this.modelPath}/decoder.onnx`,
                    options
                ),
                ort.InferenceSession.create(
                    `${this.modelPath}/mdn_rnn.onnx`,
                    options
                ),
                fetch(`${this.modelPath}/initial_z.json`)
            ]);

        if (!response.ok) {
            throw new Error("Failed to load initial distributions.");
        }

        this.encoder = encoder;
        this.decoder = decoder;
        this.rnn = rnn;
        this.initialDistribution = await response.json();

        console.log("World Model loaded.");
    }


    initialState() {
        return {
            h: new Float32Array(this.hiddenDim),
            c: new Float32Array(this.hiddenDim)
        };
    }


    async encode(image, sample = true) {

        const input = new ort.Tensor(
            "float32",
            image,
            [1, 3, 64, 64]
        );

        const output = await this.encoder.run({
            image: input
        });

        const mu = output.mu.data;
        const logvar = output.logvar.data;

        const z = sample
            ? reparameterize(mu, logvar)
            : Float32Array.from(mu);

        return { z, mu, logvar };
    }


    async decode(z) {

        const input = new ort.Tensor(
            "float32",
            z,
            [1, 32]
        );

        const output = await this.decoder.run({
            z: input
        });

        return output.reconstruction.data;
    }


    async predict(
        z,
        action,
        h,
        c,
        temperature = this.temperature,
        method = this.method
    ) {

        const output = await this.rnn.run({
            z: new ort.Tensor(
                "float32", z, [1, 1, 32]
            ),
            action: new ort.Tensor(
                "float32",
                Float32Array.from(action),
                [1, 1, 3]
            ),
            h: new ort.Tensor(
                "float32", h, [1, 1, 256]
            ),
            c: new ort.Tensor(
                "float32", c, [1, 1, 256]
            )
        });

        const logits = output.logits.data;
        const means = output.means.data;
        const logStds = output.log_stds.data;

        const nextZ = sampleMDN(
            logits,
            means,
            logStds,
            temperature === 0 ? 1 : temperature,
            temperature === 0 ? "component_mean" : method
        );

        return {
            z: nextZ,
            h: output.h_next.data,
            c: output.c_next.data,
            logits,
            means,
            logStds
        };
    }


    async reset({
        image = null,
        latent = null,
        hidden = null,
        sample = true
    } = {}) {

        if (latent !== null) {
            this.z = Float32Array.from(latent);

        } else if (image !== null) {
            const encoded = await this.encode(image, sample);
            this.z = encoded.z;

        } else {
            this.z = sampleInitialLatent(
                this.initialDistribution
            );
        }

        const state = hidden ?? this.initialState();

        this.h = Float32Array.from(state.h);
        this.c = Float32Array.from(state.c);

        this.steps = 0;

        return this.render();
    }


    async step(action) {

        if (this.z === null) {
            throw new Error("Reset the World Model first.");
        }

        const result = await this.predict(
            this.z,
            action,
            this.h,
            this.c
        );

        this.z = result.z;
        this.h = result.h;
        this.c = result.c;

        this.steps++;

        return this.render();
    }


    async render() {
        return this.decode(this.z);
    }


    setTemperature(temperature) {

        if (!Number.isFinite(temperature) || temperature < 0) {
            throw new Error("Temperature must be non-negative.");
        }

        this.temperature = temperature;
    }


    setMethod(method) {

        if (![
            "stochastic",
            "mixture_mean",
            "component_mean"
        ].includes(method)) {
            throw new Error("Invalid prediction method.");
        }

        this.method = method;
    }


    getState() {
        return {
            z: Float32Array.from(this.z),
            h: Float32Array.from(this.h),
            c: Float32Array.from(this.c),
            steps: this.steps,
            temperature: this.temperature,
            method: this.method
        };
    }
}