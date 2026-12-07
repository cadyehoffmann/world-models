export function initTemperatureVideos() {

    const configurations = {
        reference: [
            ["Ground Truth", "reality.mp4"],
            ["AMM (τ = 1.0)", "amm.mp4"],
            ["ACM (AS, τ = 0)", "dream_0.00.mp4"]        
        ],
        stochastic: [
            ["AS (τ = 0.1)", "dream_0.10.mp4"],
            ["AS (τ = 0.5)", "dream_0.50.mp4"],
            ["AS (τ = 0.8)", "dream_0.80.mp4"],
            ["AS (τ = 1.0)", "dream_1.00.mp4"],
            ["AS (τ = 2.0)", "dream_2.00.mp4"]
        ]
    };

    const referenceGrid =
        document.getElementById("temperature-reference-grid");

    const stochasticGrid =
        document.getElementById("temperature-stochastic-grid");

    const episode =
        document.getElementById("temperature-episode");

    const speed =
        document.getElementById("temperature-speed");

    const seek =
        document.getElementById("temperature-seek");

    const timestamp =
        document.getElementById("temperature-timestamp");

    if (!referenceGrid || !stochasticGrid) return;

    const baseURL =
        `${import.meta.env.BASE_URL}videos/temperature_comparison`;

    const duration = 10;

    let videos = [];

    function pauseAll() {
        videos.forEach(video => video.pause());
    }

    function updateTimeline(time) {
        time = Math.max(0, Math.min(time, duration));

        seek.value = time;

        seek.style.setProperty(
            "--progress",
            `${100 * time / duration}%`
        );

        timestamp.textContent =
            `${time.toFixed(2)} / ${duration.toFixed(2)} s`;
    }

    function seekAll(time) {
        videos.forEach(video => {
            video.currentTime = time;
        });

        updateTimeline(time);
    }

    function createPanels(items, folder) {
        return items.map(([label, file]) => `
            <div class="temperature-video-panel">
                <h5>${label}</h5>

                <video muted playsinline preload="auto"
                       src="${baseURL}/${folder}/${file}">
                </video>
            </div>
        `).join("");
    }

    function loadEpisode() {
        pauseAll();

        const folder =
            `episode_${episode.value.padStart(8, "0")}`;

        referenceGrid.innerHTML = createPanels(
            configurations.reference,
            folder
        );

        stochasticGrid.innerHTML = createPanels(
            configurations.stochastic,
            folder
        );

        videos = [
            ...referenceGrid.querySelectorAll("video"),
            ...stochasticGrid.querySelectorAll("video")
        ];

        videos.forEach(video => {
            video.playbackRate = Number(speed.value);
        });

        updateTimeline(0);

        const master = videos[0];

        master.addEventListener("timeupdate", () => {
            if (master !== videos[0]) return;

            updateTimeline(master.currentTime);
        });

        master.addEventListener("ended", () => {
            if (master !== videos[0]) return;

            pauseAll();
            updateTimeline(duration);
        });
    }

    document.getElementById("temperature-play").onclick = async () => {
        const master = videos[0];

        const time = master.ended
            ? 0
            : master.currentTime;

        seekAll(time);

        await Promise.allSettled(
            videos.map(video => video.play())
        );
    };

    document.getElementById("temperature-pause").onclick = pauseAll;

    document.getElementById("temperature-restart").onclick = () => {
        pauseAll();
        seekAll(0);
    };

    speed.onchange = () => {
        videos.forEach(video => {
            video.playbackRate = Number(speed.value);
        });
    };

    seek.oninput = () => {
        seekAll(Number(seek.value));
    };

    episode.onchange = loadEpisode;

    loadEpisode();
}