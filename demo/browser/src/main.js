import { WorldModel } from "./world-model.js";
import { CarRacing, FPS } from "./physics/car-racing.js";
import { Renderer } from "./physics/renderer.js";
import { Controller } from "./controller.js";

const model = new WorldModel();
const realityController = new Controller();
const dreamController = new Controller();

let controller = realityController;

let seed = 42;
const env = new CarRacing(seed);

const display = new Renderer({
    width: 480,
    height: 480,
    antialias: 2,
    cameraSmoothing: 0.12,
    canvas: document.getElementById("reality")
});

const observation = new Renderer({
    width: 96,
    height: 96
});

const dreamCanvas = document.getElementById("dream");
const dreamContext = dreamCanvas.getContext("2d");
const status = document.getElementById("status");
const metrics = document.getElementById("metrics");
const modeSelect = document.getElementById("mode");
const drivingSelect = document.getElementById("driving");
const controllerSelect = document.getElementById("controller");
const drivingDescription = document.getElementById("driving-description");
const pauseButton = document.getElementById("pause");
const restartButton = document.getElementById("restart");
const newTrackButton = document.getElementById("new-track");
const syncButton = document.getElementById("sync");
const syncIntervalSelect = document.getElementById("sync-interval");
const helpButton = document.getElementById("help");
const startButton = document.getElementById("start");
const intro = document.getElementById("intro");

const temperatureSlider =
    document.getElementById("temperature");

const temperatureValue =
    document.getElementById("temperature-value");

const realityPanel =
    document.getElementById("reality-panel");

const dreamPanel =
    document.getElementById("dream-panel");

const realityMetrics =
    document.getElementById("reality-metrics");

const dreamMetrics =
    document.getElementById("dream-metrics");

const keys = new Set();

let mode = "comparison";
let driving = "manual";
let ready = false;
let paused = true;
let busy = false;
let realZ = null;
let realHidden = null;
let pendingCommand = null;
let lastTime = null;
let accumulator = 0;
let inferenceFPS = 0;
let syncInterval = 0;
let predictionHorizon = 0;
let displayedHorizon = 0;

const dt = 1000 / FPS;

// --------------------------------------------------
// Rendering
// --------------------------------------------------
function drawDream(chw) {
    const pixels = 64 * 64;
    const image = dreamContext.createImageData(64, 64);
    for (let i = 0; i < pixels; i++) {
        image.data[4 * i] =
            Math.round(chw[i] * 255);
        image.data[4 * i + 1] =
            Math.round(chw[pixels + i] * 255);
        image.data[4 * i + 2] =
            Math.round(chw[2 * pixels + i] * 255);
        image.data[4 * i + 3] = 255;
    }
    dreamContext.putImageData(image, 0, 0);
}

function drawReality() {
    display.render(env, {
        dashboard: true,
        particles: true
    });
}

function updateMetrics() {
    const velocity = env.car.hull.getLinearVelocity();

    const speed = Math.hypot(
        velocity.x,
        velocity.y
    );

    const progress =
        100 * env.tileVisitedCount / env.track.length;

    realityMetrics.textContent =
        `Score: ${env.totalReward.toFixed(1)}`
        + ` | Speed: ${speed.toFixed(1)}`
        + ` | Track: ${progress.toFixed(1)}%`;

    dreamMetrics.textContent =
        `Prediction horizon: ${displayedHorizon} frames`
        + ` (${(displayedHorizon / FPS).toFixed(2)} s)`
        + ` | Temperature: ${model.temperature.toFixed(2)}`;

    metrics.textContent =
        `Seed: ${seed}`
        + ` | Real steps: ${env.steps}`
        + ` | Dream steps: ${model.steps}`
        + ` | Inference throughput: ${inferenceFPS.toFixed(1)} FPS`;
}

// --------------------------------------------------
// Simulation state
// --------------------------------------------------
function setPaused(value) {
    paused = value;
    pauseButton.textContent =
        paused ? "Play" : "Pause";
    accumulator = 0;
    lastTime = null;

    if (!paused) {
        intro.hidden = true;
        startButton.textContent = "Resume Simulation";
    }
}

function togglePause() {
    if (!ready || busy || pendingCommand) return;
    if ( 
        env.done &&
        mode !== "dream" &&
        driving !== "auto-dream"
    ) return;    
    setPaused(!paused);
}

function updateMode() {
    realityPanel.hidden = mode === "dream";
    dreamPanel.hidden = mode === "reality";
    syncButton.disabled = mode !== "comparison";
    syncIntervalSelect.disabled = mode !== "comparison" || env.done;
    temperatureSlider.disabled = mode === "reality";

    drivingSelect.querySelector('[value="auto-reality"]').disabled = mode === "dream";
    drivingSelect.querySelector('[value="auto-dream"]').disabled = mode === "reality";

    if ((mode === "dream" && driving === "auto-reality") ||
        (mode === "reality" && driving === "auto-dream")) {
        driving = "manual";
    }

    drivingSelect.value = driving;
    controllerSelect.disabled = !ready || driving === "manual";
    controllerSelect.value = controller === dreamController
        ? "dream"
        : "reality";

    updateDrivingDescription();
}

function updateDrivingDescription() {
    const training = controller === dreamController
        ? "dream-trained"
        : "reality-trained";

    const descriptions = {
        manual: "Use the arrow keys to drive.",
        "auto-reality": `The ${training} Controller drives using Reality's latent state and memory.`,
        "auto-dream": `The ${training} Controller drives using the dream world's predicted latent state and memory (experimental).`
    };

    drivingDescription.textContent = descriptions[driving] +
        (mode === "comparison"
            ? " Both panels receive the same actions."
            : "");
}

async function resetSimulation(newSeed = seed) {
    setPaused(true);
    seed = newSeed;
    keys.clear();
    env.reset(seed);
    predictionHorizon = 0;
    displayedHorizon = 0;
    syncIntervalSelect.disabled = mode !== "comparison";
    syncButton.disabled = mode !== "comparison";
    observation.render(env);

    const image = observation.getModelInput();
    // Match training for reality-guided Autopilot.

    const encoded = await model.encode(image, driving === "auto-reality");

    realZ = encoded.z;
    realHidden = model.initialState();

    // Both environments begin from the same observation.
    const reconstruction = await model.reset({
        latent: realZ,
        hidden: realHidden
    });

    drawReality();
    drawDream(reconstruction);
    inferenceFPS = 0;
    status.textContent = "Ready — press Space or Play.";
    updateMetrics();
}

async function syncDream(redraw = true) {
    const reconstruction = await model.reset({
        latent: realZ,
        hidden: realHidden
    });

    predictionHorizon = 0;

    if (redraw) {
        displayedHorizon = 0;
        drawDream(reconstruction);
        updateMetrics();
    }
}

// --------------------------------------------------
// Input
// --------------------------------------------------
function getAction() {
    if (driving === "auto-reality") {
        return controller.act(realZ, realHidden.h);
    }

    if (driving === "auto-dream") {
        const state = model.getState();
        return controller.act(state.z, state.h);
    }

    const steer =
        Number(keys.has("ArrowRight"))
        - Number(keys.has("ArrowLeft"));

    const gas = keys.has("ArrowUp") ? 0.6 : 0;

    const brake = keys.has("ArrowDown") ? 0.8 : 0;

    return [steer, gas, brake];
}

function requestCommand(type, value = null) {
    if (!ready) return;
    pendingCommand = { type, value };
}

window.addEventListener("keydown", event => {
    if (event.key.startsWith("Arrow")) {
        // Preserve keyboard navigation for controls.
        if (
            event.target.tagName === "SELECT"
            || event.target.tagName === "INPUT"
        ) return;
        event.preventDefault();
        keys.add(event.key);
        return;
    }

    if (event.code === "Space") {
        event.preventDefault();
        if (!event.repeat) {
            togglePause();
        }
        return;
    }

    if (event.repeat) return;

    switch (event.key.toLowerCase()) {
        case "r":
            requestCommand("restart");
            break;
        case "n":
            requestCommand("new-track");
            break;
        case "s":
            if (mode === "comparison") {
                requestCommand("sync");
            }
            break;
    }
});

window.addEventListener("keyup", event => {
    keys.delete(event.key);
});

window.addEventListener("blur", () => {
    keys.clear();
    setPaused(true);
});

pauseButton.addEventListener("click", () => {
    pauseButton.blur();
    togglePause();
});

startButton.addEventListener("click", () => {
    startButton.blur();
    togglePause();
});

restartButton.addEventListener("click", () => {
    restartButton.blur();
    requestCommand("restart");
});

newTrackButton.addEventListener("click", () => {
    newTrackButton.blur();
    requestCommand("new-track");
});

syncButton.addEventListener("click", () => {
    syncButton.blur();
    requestCommand("sync");
});

helpButton.addEventListener("click", () => {
    helpButton.blur();
    setPaused(true);
    keys.clear();
    startButton.textContent = "Resume Simulation";
    intro.hidden = false;
});

modeSelect.addEventListener("change", event => {
    requestCommand("mode", event.target.value);
    modeSelect.blur();
});

drivingSelect.addEventListener("change", event => {
    requestCommand("driving", event.target.value);
    drivingSelect.blur();
});

controllerSelect.addEventListener("change", event => {
    requestCommand("controller", event.target.value);
    controllerSelect.blur();
});

syncIntervalSelect.addEventListener("change", event => {
    requestCommand("sync-interval", Number(event.target.value));
    syncIntervalSelect.blur();
});

temperatureSlider.addEventListener("input", event => {
    const temperature = Number(event.target.value);
    model.setTemperature(temperature);
    temperatureValue.textContent =
        temperature.toFixed(2);
    updateMetrics();
});

temperatureSlider.addEventListener("change", () => {
    temperatureSlider.blur();
});

// --------------------------------------------------
// Commands
// --------------------------------------------------
async function processCommand() {

    const command = pendingCommand;
    pendingCommand = null;

    switch (command.type) {
        case "restart":
            await resetSimulation(seed);
            break;

        case "new-track":
            await resetSimulation(seed + 1);
            break;

        case "sync":

            if (mode === "comparison" && !env.done) {
                await syncDream();
            }

            break;

        case "sync-interval":
            syncInterval = command.value;

            if (mode === "comparison" && !env.done) {
                await syncDream();
            }

            break;

        case "driving":
            driving = command.value;
            updateMode();
            await resetSimulation(seed);
            break;

        case "controller":
            controller = command.value === "dream"
                ? dreamController
                : realityController;

            updateMode();
            await resetSimulation(seed);
            break;

        case "mode":
            mode = command.value;
            updateMode();
            await resetSimulation(seed);
            break;
    }
}

// --------------------------------------------------
// Physics and neural inference
// --------------------------------------------------
async function simulationStep() {

    const action = getAction();
    const start = performance.now();
    // Reality: advance the physical environment.

    if (mode !== "dream" && !env.done) {
        // Update memory using the CURRENT real latent
        // and action before advancing physics.
        const prediction = await model.predict(
            realZ,
            action,
            realHidden.h,
            realHidden.c,
            0,
            "component_mean"
        );

        realHidden = {
            h: prediction.h,
            c: prediction.c
        };

        env.step(action);
        observation.render(env);

        const image = observation.getModelInput();
        const encoded = await model.encode(
            image,
            driving === "auto-reality"
        );

        realZ = encoded.z;
        drawReality();
    }

    // Dream: autoregressive neural simulation.
    if (mode !== "reality") {
        const reconstruction = await model.step(action);

        predictionHorizon++;
        displayedHorizon = predictionHorizon;

        drawDream(reconstruction);

        if (
            mode === "comparison" &&
            !env.done &&
            syncInterval > 0 &&
            predictionHorizon >= syncInterval
        ) {
            await syncDream(false);
        }
    }

    const elapsed = performance.now() - start;

    const instantaneousFPS =
        1000 / Math.max(elapsed, 0.001);

    inferenceFPS = inferenceFPS === 0
        ? instantaneousFPS
        : 0.95 * inferenceFPS
            + 0.05 * instantaneousFPS;

    updateMetrics();

    if (env.done && mode !== "dream") {
        syncButton.disabled = true;
        syncIntervalSelect.disabled = true;

        if (driving === "auto-dream") {
            status.textContent =
                "Reality finished — Dream continues.";
        } else {
            setPaused(true);
            status.textContent =
                "Episode finished — Restart or New Track.";
        }
    }
}

// --------------------------------------------------
// Fixed-timestep simulation loop
// --------------------------------------------------
async function loop(now) {
    try {
        if (pendingCommand) {
            busy = true;
            await processCommand();
            busy = false;
        }

        if (lastTime === null) {
            lastTime = now;
        }

        const elapsed = Math.max(
            0,
            Math.min(now - lastTime, 100)
        );

        lastTime = now;

        if (!paused && !busy) {
            accumulator += elapsed;
            // Limit catch-up steps to prevent a backlog.
            let catchUpSteps = 0;
            while (
                accumulator >= dt
                && !paused
                && !pendingCommand
                && catchUpSteps < 3
            ) {
                accumulator -= dt;
                await simulationStep();
                catchUpSteps++;
            }
            accumulator = Math.min(
                accumulator,
                3 * dt
            );
        }

        requestAnimationFrame(loop);

    } catch (error) {
        busy = false;
        setPaused(true);
        status.textContent = `Error: ${error.message}`;
        console.error(error);
    }
}

// --------------------------------------------------
// Initialization
// --------------------------------------------------
async function main() {
    try {
        await Promise.all([
            model.load(),
            realityController.load(),
            dreamController.load(
                `${import.meta.env.BASE_URL}controller_dream.json`
            )
        ]);
        model.setTemperature(0);
        await resetSimulation(seed);
        ready = true;
        modeSelect.disabled = false;
        drivingSelect.disabled = false;
        pauseButton.disabled = false;
        restartButton.disabled = false;
        newTrackButton.disabled = false;
        startButton.disabled = false;
        helpButton.disabled=false;
        startButton.textContent = "Start Simulation";
        updateMode();
        status.textContent =
            "All models loaded successfully.";
        requestAnimationFrame(loop);

    } catch (error) {
        status.textContent =
            `Initialization failed: ${error.message}`;
        console.error(error);
    }
}

main();
