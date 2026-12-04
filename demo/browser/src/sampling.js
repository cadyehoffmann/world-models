export function randomNormal() {
    const u1 = 1 - Math.random();
    const u2 = Math.random();

    return Math.sqrt(-2 * Math.log(u1))
        * Math.cos(2 * Math.PI * u2);
}


export function reparameterize(mu, logvar) {
    const z = new Float32Array(mu.length);

    for (let i = 0; i < mu.length; i++) {
        z[i] = mu[i]
            + Math.exp(0.5 * logvar[i])
            * randomNormal();
    }

    return z;
}


export function softmax(logits, temperature = 1.0) {
    if (!Number.isFinite(temperature) || temperature <= 0) {
        throw new Error("Temperature must be positive.");
    }

    const maxLogit = Math.max(...logits);

    const weights = Array.from(
        logits,
        value => Math.exp(
            (value - maxLogit) / temperature
        )
    );

    const total = weights.reduce((a, b) => a + b, 0);

    return weights.map(weight => weight / total);
}


export function sampleCategorical(probabilities) {
    const u = Math.random();
    let cumulative = 0;

    for (let i = 0; i < probabilities.length; i++) {
        cumulative += probabilities[i];

        if (u < cumulative) {
            return i;
        }
    }

    return probabilities.length - 1;
}


export function sampleMDN(
    logits,
    means,
    logStds,
    temperature = 1.0,
    method = "stochastic",
    latentDim = 32,
    numMixtures = 5
) {
    const z = new Float32Array(latentDim);

    for (let i = 0; i < latentDim; i++) {
        const start = i * numMixtures;
        const end = start + numMixtures;

        const componentLogits = logits.slice(start, end);

        const probabilities = softmax(
            componentLogits,
            temperature
        );

        if (method === "mixture_mean") {
            let mean = 0;

            for (let k = 0; k < numMixtures; k++) {
                mean += probabilities[k] * means[start + k];
            }

            z[i] = mean;

        } else if (method === "component_mean") {
            const k = probabilities.indexOf(
                Math.max(...probabilities)
            );

            z[i] = means[start + k];

        } else if (method === "stochastic") {
            const k = sampleCategorical(probabilities);
            const index = start + k;

            const std = Math.exp(logStds[index])
                * Math.sqrt(temperature);

            z[i] = means[index] + std * randomNormal();

        } else {
            throw new Error(`Unknown prediction method: ${method}`);
        }
    }

    return z;
}


export function sampleInitialLatent(distribution) {
    const index = Math.floor(
        Math.random() * distribution.num_samples
    );

    return reparameterize(
        distribution.mu[index],
        distribution.logvar[index]
    );
}