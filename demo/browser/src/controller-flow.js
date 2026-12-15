const buttons = document.querySelectorAll(
    "[data-controller-view]"
);

const views = {
    inference: document.getElementById(
        "controller-inference-view"
    ),
    training: document.getElementById(
        "controller-training-view"
    )
};

buttons.forEach(button => {
    button.addEventListener("click", () => {
        const selected = button.dataset.controllerView;

        buttons.forEach(btn => {
            btn.setAttribute(
                "aria-pressed",
                String(btn.dataset.controllerView === selected)
            );
        });

        Object.entries(views).forEach(([name, figure]) => {
            figure.hidden = name !== selected;
        });
    });
});

// Open the diagram panel when linked directly.
function openControllerFlowFromHash() {
    if (window.location.hash === "#controller-flow") {
        document.getElementById("controller-flow").open = true;
    }
}

window.addEventListener("hashchange", openControllerFlowFromHash);
openControllerFlowFromHash();