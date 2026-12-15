import "katex/dist/katex.min.css";
import renderMathInElement from "katex/contrib/auto-render";
import "./charts.js";
import { initTemperatureVisualization } from "./temperature.js";
import { initTemperatureVideos } from "./temperature-videos.js";
import "./navigation.js";
import "./architecture.js";
import "./controller-flow.js";

renderMathInElement(document.querySelector("main"), {
    delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "\\(", right: "\\)", display: false },
        { left: "\\[", right: "\\]", display: true },
    ],
    throwOnError: false,
});

initTemperatureVisualization();

initTemperatureVideos();
