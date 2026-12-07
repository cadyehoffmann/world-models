const dropdowns = document.querySelectorAll(".nav-dropdown");

function closeDropdowns(except = null) {
    dropdowns.forEach(dropdown => {
        if (dropdown !== except) {
            dropdown.classList.remove("open");
            dropdown.querySelector(".nav-trigger")
                .setAttribute("aria-expanded", "false");
        }
    });
}

dropdowns.forEach(dropdown => {
    const trigger = dropdown.querySelector(".nav-trigger");

    trigger.addEventListener("click", () => {
        const isOpen = dropdown.classList.contains("open");

        closeDropdowns();

        if (!isOpen) {
            dropdown.classList.add("open");
            trigger.setAttribute("aria-expanded", "true");
        }
    });
});

document.addEventListener("click", event => {
    if (!event.target.closest(".nav-dropdown")) {
        closeDropdowns();
    }
});

document.querySelectorAll(".section-nav a").forEach(link => {
    link.addEventListener("click", () => closeDropdowns());
});

document.addEventListener("keydown", event => {
    if (event.key === "Escape") {
        const active = document.querySelector(".nav-dropdown.open");
        closeDropdowns();
        active?.querySelector(".nav-trigger").focus();
    }
});