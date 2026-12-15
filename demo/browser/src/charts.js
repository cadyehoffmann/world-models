
import Chart from "chart.js/auto";

const colors = {
    vision: "#8aafce",
    memory: "#b39bd2",
    controller: "#8fbea6",
    baseline: "#c7a078",
    expanded: "#8aafce",
    text: "#dedbd3",
    muted: "#a09e96",
    grid: "#343430",
};

Chart.defaults.color = colors.muted;
Chart.defaults.borderColor = colors.grid;
Chart.defaults.font.family = "Georgia, serif";
Chart.defaults.font.size = 14;

Chart.defaults.scale.title.font = {
    size: 15,
    weight: "normal",
};

Chart.defaults.scale.title.color = colors.text;

Chart.defaults.scale.ticks.font = {
    size: 13,
};

Chart.defaults.scale.ticks.color = colors.muted;

Chart.defaults.plugins.legend.labels.font = {
    size: 14,
};

Chart.defaults.plugins.legend.labels.color = colors.text;

async function loadJSON(path) {
    const response = await fetch(
        `${import.meta.env.BASE_URL}results/${path}`
    );

    if (!response.ok) {
        throw new Error(`Unable to load ${path}`);
    }

    return response.json();
}

function lineSeries(label, data, color, dashed = false) {
    return {
        label,
        data,
        borderColor: color,
        backgroundColor: color,
        borderWidth: 2,
        borderDash: dashed ? [6, 4] : [],
        pointRadius: 2,
        pointHoverRadius: 5,
        tension: 0,
        fill: false,
    };
}

function createLineChart(id, labels, datasets, xLabel, yLabel) {
    const canvas = document.getElementById(id);

    if (!canvas) return;

    return new Chart(canvas, {
        type: "line",

        data: {
            labels,
            datasets,
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,

            interaction: {
                mode: "index",
                intersect: false,
            },

            plugins: {
                legend: {
                    position: "top",
                    align: "center",
                    labels: {
                        usePointStyle: true,
                        pointStyle: "line",
                        pointStyleWidth: id === "vae-loss-chart" ? 28 : 36,
                        boxWidth: id === "vae-loss-chart" ? 28 : 36,
                        padding: id === "vae-loss-chart" ? 10 : 20,
                    },
                },

                tooltip: {
                    backgroundColor: "#292927",
                    titleColor: colors.text,
                    bodyColor: colors.text,
                    borderColor: "#454540",
                    borderWidth: 1,
                    padding: 12,
                },
            },

            scales: {
                x: {
                    title: {
                        display: true,
                        text: xLabel,
                    },
                    grid: {
                        display: false,
                    },
                    ticks: {
                        maxTicksLimit: 11,
                        maxRotation: 0,
                        autoSkip: true
                    }
                },

                y: {
                    title: {
                        display: true,
                        text: yLabel,
                    },
                    grid: {
                        color: colors.grid,
                    },
                },
            },
        },
    });
}

async function initTrainingCharts() {
    const [vae, baseline, expanded] = await Promise.all([
        loadJSON("vae/history.json"),
        loadJSON("memory/baseline.json"),
        loadJSON("memory/expanded.json"),
    ]);

    createLineChart(
        "vae-loss-chart",
        vae.map(row => row.epoch),
        [
            lineSeries(
                "Training loss",
                vae.map(row => row.train.loss),
                colors.vision
            ),
            lineSeries(
                "Validation loss",
                vae.map(row => row.val.loss),
                colors.vision,
                true
            ),
            lineSeries(
                "Training reconstruction",
                vae.map(row => row.train.reconstruction),
                colors.controller
            ),
            lineSeries(
                "Validation reconstruction",
                vae.map(row => row.val.reconstruction),
                colors.controller,
                true
            ),
            lineSeries(
                "Training KL (clamped)",
                vae.map(row => row.train.kl),
                colors.memory
            ),
            lineSeries(
                "Validation KL (clamped)",
                vae.map(row => row.val.kl),
                colors.memory,
                true
            ),
        ],
        "Epoch",
        "Loss"
    );

    createLineChart(
        "memory-loss-chart",
        baseline.map(row => row.epoch),
        [
            lineSeries(
                "Baseline (Training)",
                baseline.map(row => row.train.loss),
                colors.baseline
            ),
            lineSeries(
                "Baseline (Validation)",
                baseline.map(row => row.val.loss),
                colors.baseline,
                true
            ),
            lineSeries(
                "Expanded (Training)",
                expanded.map(row => row.train.loss),
                colors.expanded
            ),
            lineSeries(
                "Expanded (Validation)",
                expanded.map(row => row.val.loss),
                colors.expanded,
                true
            ),
        ],
        "Epoch",
        "Negative log-likelihood"
    );
}

initTrainingCharts().catch(error => {
    console.error("Training chart initialization failed:", error);
});

async function initControllerChart() {
    const history = await loadJSON("controller/history.json");

    createLineChart(
        "controller-training-chart",
        history.map(row => row.generation),
        [
            lineSeries(
                "Population mean reward",
                history.map(row => row.mean_reward),
                colors.controller
            ),
            lineSeries(
                "Generation best",
                history.map(row => row.generation_best),
                colors.vision
            ),
            lineSeries(
                "Best observed reward",
                history.map(row => row.best_reward),
                colors.baseline,
                true
            ),
        ],
        "Generation",
        "Cumulative reward"
    );
}

initControllerChart().catch(error => {
    console.error("Controller chart initialization failed:", error);
});

async function initDreamControllerChart() {
    const history = await loadJSON(
        "controller_dream/history.json"
    );

    createLineChart(
        "dream-controller-training-chart",
        history.map(row => row.generation),
        [
            lineSeries(
                "Population mean reward",
                history.map(row => row.mean_dream_reward),
                "#4995a3"
            ),
            lineSeries(
                "Generation best",
                history.map(row => row.generation_best_dream),
                "#8ed8df"
            ),
            lineSeries(
                "Best observed reward",
                history.map(row => row.best_dream_reward),
                "#b5dadd",
                true
            ),
        ],
        "Generation",
        "Estimated cumulative reward"
    );
}

initDreamControllerChart().catch(error => {
    console.error(
        "Dream controller chart initialization failed:",
        error
    );
});

function initDatasetChart() {
    const canvas = document.getElementById("dataset-chart");

    if (!canvas) return;

    new Chart(canvas, {
        type: "bar",

        data: {
            labels: [
                "Smooth",
                "Noisy",
                "Random",
                "Recovery",
                "Extreme",
            ],

            datasets: [
                {
                    label: "Original dataset",
                    data: [1207, 493, 300, 0, 0],
                    backgroundColor: colors.baseline,
                    borderRadius: 4,
                },
                {
                    label: "Additional episodes",
                    data: [2293, 2007, 1700, 1500, 500],
                    backgroundColor: colors.expanded,
                    borderRadius: 4,
                },
            ],
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,


            plugins: {
                legend: {
                    position: "top",
                    align: "center",
                },
            },

            scales: {
                x: {
                    stacked: true,
                    grid: {
                        display: false,
                    },
                    title: {
                        display: true,
                        text: "Driving Policies"
                    },
                },
                y: {
                    stacked: true,
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: "Episodes",
                    },
                },
            },
        },
    });
}

initDatasetChart();

async function loadCSV(path) {
    const response = await fetch(
        `${import.meta.env.BASE_URL}results/${path}`
    );

    if (!response.ok) {
        throw new Error(`Unable to load ${path}`);
    }

    const text = await response.text();
    const [header, ...lines] = text.trim().split(/\r?\n/);
    const columns = header.split(",");

    return lines.map(line => {
        const values = line.split(",");

        return Object.fromEntries(
            columns.map((column, i) => [
                column,
                values[i] === ""
                    ? null
                    : column === "method"
                        ? values[i]
                        : Number(values[i]),
            ])
        );
    });
}

async function initPredictionChart() {
    const [baseline, expanded] = await Promise.all([
        loadCSV("dynamics/baseline.csv"),
        loadCSV("dynamics/expanded.csv"),
    ]);

    const metric = document.getElementById("prediction-metric");
    const strategy = document.getElementById("prediction-strategy");

    if (!metric || !strategy) return;

    const metricLabels = {
        mean_rmse: "Pixel RMSE",
        mean_ssim: "Structural similarity (SSIM)",
        mean_latent_rmse: "Latent RMSE",
    };

    const chart = createLineChart(
        "prediction-comparison-chart",
        [],
        [],
        "Prediction horizon (seconds)",
        metricLabels[metric.value]
    );

    chart.options.scales.x.type = "linear";
    chart.options.scales.x.min = 0;
    chart.options.scales.x.max = 10;

    chart.options.interaction.mode = "nearest";

    function update() {
        const [method, temperature] = strategy.value.split(":");

        function getPoints(rows) {
            return rows
                .filter(row =>
                    row.method === method &&
                    row.temperature === Number(temperature) &&
                    row[metric.value] !== null
                )
                .sort((a, b) => a.seconds - b.seconds)
                .map(row => ({
                    x: row.seconds,
                    y: row[metric.value],
                }));
        }

        chart.data.datasets = [
            lineSeries(
                "Baseline — 2,000 episodes",
                getPoints(baseline),
                colors.baseline
            ),
            lineSeries(
                "Expanded — 10,000 episodes",
                getPoints(expanded),
                colors.expanded
            ),
        ];

        chart.options.scales.y.title.text =
            metricLabels[metric.value];

        chart.update();
    }

    metric.addEventListener("change", update);
    strategy.addEventListener("change", update);

    update();
}

initPredictionChart().catch(error => {
    console.error("Prediction chart initialization failed:", error);
});

async function initAutoregressiveChart() {
    const rows = await loadCSV("dynamics/expanded.csv");

    const metric = document.getElementById("autoregressive-metric");

    if (!metric) return;

    const metricLabels = {
        mean_rmse: "Pixel RMSE",
        mean_ssim: "Structural similarity (SSIM)",
    };

    const chart = createLineChart(
        "autoregressive-chart",
        [],
        [],
        "Prediction horizon (seconds)",
        metricLabels[metric.value]
    );

    chart.options.scales.x.type = "linear";
    chart.options.scales.x.min = 0;
    chart.options.scales.x.max = 10;
    chart.options.interaction.mode = "nearest";

    function update() {
        function points(method, temperature = null) {
            return rows
                .filter(row =>
                    row.method === method &&
                    row.temperature === temperature
                )
                .sort((a, b) => a.seconds - b.seconds)
                .map(row => ({
                    x: row.seconds,
                    y: row[metric.value],
                }));
        }

        chart.data.datasets = [
            lineSeries(
                "Persistence",
                points("persistence"),
                colors.muted,
                true
            ),
            lineSeries(
                "VAE reconstruction",
                points("vae_reconstruction"),
                colors.vision,
                true
            ),
            lineSeries(
                "Teacher-forced prediction",
                points("teacher_forced_mean", 1),
                colors.controller
            ),
            lineSeries(
                "AMM",
                points("mixture_mean", 1),
                colors.memory
            ),
            lineSeries(
                "ACM (AS, τ = 0)",
                points("component_mean", 1),
                "#df9555"
            ),
            lineSeries(
                "AS (τ = 0.8)",
                points("stochastic", 0.8),
                colors.baseline
            ),
        ];

        chart.options.scales.y.title.text =
            metricLabels[metric.value];

        chart.update();
    }

    metric.addEventListener("change", update);

    update();
}

initAutoregressiveChart().catch(error => {
    console.error("Autoregressive chart failed:", error);
});

async function initTemperatureChart() {
    const rows = await loadCSV("dynamics/expanded.csv");

    const metric = document.getElementById("temperature-metric");
    const horizon = document.getElementById("temperature-horizon");

    if (!metric || !horizon) return;

    const metricLabels = {
        mean_rmse: "Pixel RMSE",
        mean_ssim: "Structural similarity (SSIM)",
        mean_latent_rmse: "Latent RMSE",
    };

    const chart = createLineChart(
        "temperature-chart",
        [],
        [],
        "Sampling temperature (τ)",
        metricLabels[metric.value]
    );

    chart.options.scales.x.type = "linear";
    chart.options.scales.x.min = 0;
    chart.options.scales.x.max = 2;
    chart.options.interaction.mode = "nearest";

    function update() {
        const selected = rows.filter(
            row => row.horizon === Number(horizon.value)
        );

        const stochastic = selected
            .filter(row => row.method === "stochastic")
            .sort((a, b) => a.temperature - b.temperature);

        const mixture = selected.find(
            row => row.method === "mixture_mean"
        );

        const component = selected.find(
            row => row.method === "component_mean"
        );

        function reference(label, row, color) {
            const series = lineSeries(
                label,
                [
                    { x: 0, y: row[metric.value] },
                    { x: 2, y: row[metric.value] },
                ],
                color,
                true
            );

            series.pointRadius = 0;

            return series;
        }

        chart.data.datasets = [
            lineSeries(
                "Stochastic sampling",
                stochastic.map(row => ({
                    x: row.temperature,
                    y: row[metric.value],
                })),
                colors.memory
            ),
            reference("Mixture mean", mixture, colors.vision),
            reference("Component mean", component, colors.controller),
        ];

        chart.options.scales.y.title.text =
            metricLabels[metric.value];

        chart.update();
    }

    metric.addEventListener("change", update);
    horizon.addEventListener("change", update);

    update();
}

initTemperatureChart().catch(error => {
    console.error("Temperature chart failed:", error);
});

async function initControllerEvaluation() {
    const [reality, dream] = await Promise.all([
        loadJSON("controller/evaluation.json"),
        loadJSON("controller_dream/evaluation.json")
    ]);

    const realityBest = reality.controllers.best;
    const realityLatest = reality.controllers.latest;
    const dreamBest = dream.controllers.best;
    const dreamLatest = dream.controllers.latest;

    const canvas = document.getElementById(
        "controller-evaluation-chart"
    );

    if (!canvas) return;

    const edges = [200, 300, 400, 500, 600, 700, 800, 900, 1000];

    function histogram(rewards) {
        return edges.slice(0, -1).map((lower, i) =>
            rewards.filter(reward =>
                reward >= lower && reward < edges[i + 1]
            ).length
        );
    }

    new Chart(canvas, {
        type: "bar",

        data: {
            labels: edges.slice(0, -1).map(
                (lower, i) => `${lower}–${edges[i + 1]}`
            ),

            datasets: [
                {
                    label: "Reality — Best Candidate",
                    data: histogram(realityBest.rewards),
                    backgroundColor: "#71717a",
                    borderRadius: 3,
                },
                {
                    label: "Reality — Final Mean",
                    data: histogram(realityLatest.rewards),
                    backgroundColor: "#c4c4cc",
                    borderRadius: 3,
                },
                {
                    label: "Dream — Best Candidate",
                    data: histogram(dreamBest.rewards),
                    backgroundColor: "#4995a3",
                    borderRadius: 3,
                },
                {
                    label: "Dream — Final Mean",
                    data: histogram(dreamLatest.rewards),
                    backgroundColor: "#8ed8df",
                    borderRadius: 3,
                },
            ],
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    position: "top",
                    align: "center",
                },
            },

            scales: {
                x: {
                    title: {
                        display: true,
                        text: "Cumulative reward",
                    },
                    grid: {
                        display: false,
                    },
                },
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: "Number of episodes",
                    },
                    ticks: {
                        precision: 0,
                    },
                },
            },
        },
    });
}

initControllerEvaluation().catch(error => {
    console.error("Controller evaluation chart failed:", error);
});