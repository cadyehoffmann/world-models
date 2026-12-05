import "katex/dist/katex.min.css";
import renderMathInElement from "katex/contrib/auto-render";
import "./charts.js";
import { initTemperatureVisualization } from "./temperature.js";

renderMathInElement(document.querySelector("main"), {
    delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "\\(", right: "\\)", display: false },
        { left: "\\[", right: "\\]", display: true },
    ],
    throwOnError: false,
});

const dreamVideos = [
    ...document.querySelectorAll(".dream-video video")
];

document.getElementById("dream-play")
    ?.addEventListener("click", async () => {
        const time = dreamVideos[0].currentTime;

        dreamVideos.forEach(video => {
            video.currentTime = time;
        });

        await Promise.allSettled(
            dreamVideos.map(video => video.play())
        );
    });

document.getElementById("dream-pause")
    ?.addEventListener("click", () => {
        dreamVideos.forEach(video => video.pause());
    });

document.getElementById("dream-restart")
    ?.addEventListener("click", () => {
        dreamVideos.forEach(video => {
            video.pause();
            video.currentTime = 0;
        });
    });

document.getElementById("dream-speed")
    ?.addEventListener("change", event => {
        dreamVideos.forEach(video => {
            video.playbackRate = Number(event.target.value);
        });
    });

    initTemperatureVisualization();