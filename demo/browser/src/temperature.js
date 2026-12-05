import Chart from "chart.js/auto";
import { softmax } from "./sampling.js";

const logits = [0, 0.7, 2.0, 1.2, 0.3];
const means = [-3, -1.5, 0, 1.5, 3];
const stds = [0.55, 0.45, 0.65, 0.5, 0.6];

const colors = [
    "#8aafce",
    "#8fbea6",
    "#b39bd2",
    "#c9b879",
    "#df9555"
];

const xs = Array.from(
    { length: 601 },
    (_, i) => -6 + i * 0.02
);

function gaussian(x, mean, std) {
    return Math.exp(
        -0.5 * ((x - mean) / std) ** 2
    ) / (std * Math.sqrt(2 * Math.PI));
}

export function initTemperatureVisualization() {
    const canvas = document.getElementById("mixture-chart");
    const slider = document.getElementById("mixture-temperature");
    const label = document.getElementById("mixture-temperature-value");
    const probabilities = document.getElementById("mixture-probabilities");

    if (!canvas || !slider || !label || !probabilities) return;

    const chart = new Chart(canvas, {
        type: "line",
        data: {
            datasets: []
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: false,
            parsing: false,
            interaction: {
                mode: "nearest",
                intersect: false
            },
            elements: {
                point: {
                    radius: 0
                }
            },
            scales: {
                x: {
                    type: "linear",
                    min: -6,
                    max: 6,
                    title: {
                        display: true,
                        text: "Latent coordinate"
                    }
                },
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: "Probability density"
                    }
                }
            }
        }
    });

    function update() {
        const tau = Number(slider.value);
        label.textContent = tau.toFixed(2);

        const dominant = logits.indexOf(Math.max(...logits));

        const weights = tau === 0
            ? logits.map((_, k) => k === dominant ? 1 : 0)
            : softmax(logits, tau);

        probabilities.innerHTML = `
            <div class="mixture-probability mixture-header">
                <span>Component</span>
                <span>Logit (ℓ)</span>
                <span>Mean (μ)</span>
                <span>Base Std. (σ)</span>
                <span>Scaled Std. (σ√τ)</span>
                <span>Selection Probability</span>
            </div>

            ${weights.map((p, k) => `
                <div class="mixture-probability">
                    <span style="color: ${colors[k]}">
                        Gaussian ${k + 1}
                    </span>

                    <span>${logits[k].toFixed(2)}</span>
                    <span>${means[k].toFixed(2)}</span>
                    <span>${stds[k].toFixed(2)}</span>

                    <span class="temperature-dependent">
                        ${tau === 0
                            ? "—"
                            : (stds[k] * Math.sqrt(tau)).toFixed(3)}
                    </span>

                    <div class="mixture-probability-value">
                        <div class="mixture-bar-track">
                            <div class="mixture-bar"
                                style="width: ${p * 100}%;
                                        background: ${colors[k]}">
                            </div>
                        </div>
                        <span>${(p * 100).toFixed(1)}%</span>
                    </div>
                </div>
            `).join("")}
        `;

        if (tau === 0) {
            chart.data.datasets = [{
                label: "Deterministic prediction",
                data: [{
                    x: means[dominant],
                    y: 0
                }],
                borderColor: colors[dominant],
                backgroundColor: colors[dominant],
                pointRadius: 7,
                pointHoverRadius: 9,
                showLine: false
            }];

            chart.options.scales.y.display = false;
        } else {
            chart.options.scales.y.display = true;

            const components = means.map((mean, k) =>
                xs.map(x => ({
                    x,
                    y: weights[k] * gaussian(
                        x,
                        mean,
                        stds[k] * Math.sqrt(tau)
                    )
                }))
            );

            chart.data.datasets = components.map((data, k) => ({
                label: `Gaussian ${k + 1}`,
                data,
                borderColor: colors[k],
                backgroundColor: `${colors[k]}22`,
                borderWidth: 1.5,
                fill: "origin"
            }));

            chart.data.datasets.push({
                label: "Combined mixture",
                data: xs.map((x, i) => ({
                    x,
                    y: components.reduce(
                        (sum, component) => sum + component[i].y,
                        0
                    )
                })),
                borderColor: "#dedbd3",
                borderWidth: 2.5,
                fill: false
            });
        }

        chart.update();
    }

    slider.addEventListener("input", update);
    update();
}