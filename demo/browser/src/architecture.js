const explorer = document.querySelector("#architecture-explorer");
const navigation = document.querySelector(".section-nav");
const nodes = [...explorer.querySelectorAll(".architecture-node")];
const edges = [...explorer.querySelectorAll(".architecture-edge")];
const panels = new Map(nodes.map(node => {
    const id = node.getAttribute("aria-controls");
    return [id, document.getElementById(id)];
}));

function updateOverview() {
    const activeNode = nodes.find(node => panels.get(node.getAttribute("aria-controls")).open);

    nodes.forEach(node => {
        node.setAttribute("aria-expanded", String(node === activeNode));
    });
    edges.forEach(edge => {
        edge.classList.toggle("selected", edge.dataset.related.split(" ").includes(activeNode?.dataset.module));
    });
}

for (const node of nodes) {
    const panel = panels.get(node.getAttribute("aria-controls"));

    function togglePanel() {
        panel.open = !panel.open;
        if (panel.open) {
            const { top, height } = panel.getBoundingClientRect();
            const gap = 16;
            const visibleTop = navigation.getBoundingClientRect().height + gap;
            const visibleBottom = document.documentElement.clientHeight - gap;
            const availableHeight = visibleBottom - visibleTop;
            const targetTop = visibleTop + Math.max(0, (availableHeight - height) / 2);

            window.scrollBy({ top: top - targetTop });
        }
    }

    node.addEventListener("click", togglePanel);
    node.addEventListener("keydown", event => {
        if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            if (!event.repeat) {
                togglePanel();
            }
        }
    });
    panel.addEventListener("toggle", updateOverview);
}

function openLinkedPanel() {
    const panel = panels.get(location.hash.slice(1));
    if (panel) {
        panel.open = true;
        panel.scrollIntoView();
    }
}

// A link to the current hash still needs to reopen a panel closed by the reader.
for (const [id, panel] of panels) {
    document.querySelectorAll(`a[href="#${id}"]`).forEach(link => {
        link.addEventListener("click", () => {
            panel.open = true;
        });
    });
}

window.addEventListener("hashchange", openLinkedPanel);
openLinkedPanel();
