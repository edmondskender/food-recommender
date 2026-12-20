(() => {
    // Dark / Light theme toggle (persisted in localStorage)
    const themeToggle = document.getElementById("theme-toggle");
    if (themeToggle) {
        const syncThemeLabel = () => {
            const isDark = document.documentElement.dataset.theme === "dark";
            themeToggle.textContent = isDark ? "Hell" : "Dunkel";
            themeToggle.setAttribute("aria-pressed", String(isDark));
        };
        syncThemeLabel();
        themeToggle.addEventListener("click", () => {
            const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
            document.documentElement.dataset.theme = next;
            try {
                localStorage.setItem("theme", next);
            } catch (_err) {
                // Ignore storage restrictions
            }
            syncThemeLabel();
        });
    }

    function appendIngredient(input, value) {
        const parts = input.value
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean);
        const lowerSet = new Set(parts.map((s) => s.toLowerCase()));
        if (!lowerSet.has(value.toLowerCase())) {
            parts.push(value);
        }
        input.value = parts.join(", ");
        input.focus();
    }

    // Quick-add ingredient chips
    const ingredientsInput = document.getElementById("ingredients-input");
    const suggestionsBox = document.getElementById("ingredient-suggestions");

    if (ingredientsInput) {
        document.querySelectorAll("[data-add-ingredient]").forEach((btn) => {
            btn.addEventListener("click", () => {
                appendIngredient(ingredientsInput, btn.dataset.addIngredient);
            });
        });

        // Live autocomplete via Flask-generated data-ingredients-url
        let debounceTimer = null;
        const apiUrl = ingredientsInput.dataset.ingredientsUrl;

        ingredientsInput.addEventListener("input", () => {
            if (!apiUrl || !suggestionsBox) return;
            const rawParts = ingredientsInput.value.split(",");
            const currentToken = rawParts[rawParts.length - 1].trim();
            if (currentToken.length < 2) {
                suggestionsBox.hidden = true;
                suggestionsBox.innerHTML = "";
                return;
            }
            clearTimeout(debounceTimer);
            debounceTimer = setTimeout(async () => {
                try {
                    const url = `${apiUrl}?q=${encodeURIComponent(currentToken)}`;
                    const resp = await fetch(url);
                    if (!resp.ok) return;
                    const data = await resp.json();
                    const items = data.ingredients || [];
                    if (!items.length) {
                        suggestionsBox.hidden = true;
                        suggestionsBox.innerHTML = "";
                        return;
                    }
                    suggestionsBox.innerHTML = "";
                    items.forEach((ing) => {
                        const itemBtn = document.createElement("button");
                        itemBtn.type = "button";
                        itemBtn.className = "suggestion-item";
                        itemBtn.textContent = ing;
                        itemBtn.addEventListener("click", () => {
                            const prefix = ingredientsInput.value
                                .split(",")
                                .slice(0, -1)
                                .map((s) => s.trim())
                                .filter(Boolean);
                            prefix.push(ing);
                            ingredientsInput.value = prefix.join(", ") + ", ";
                            suggestionsBox.hidden = true;
                            ingredientsInput.focus();
                        });
                        suggestionsBox.appendChild(itemBtn);
                    });
                    suggestionsBox.hidden = false;
                } catch (_err) {
                    suggestionsBox.hidden = true;
                }
            }, 180);
        });

        document.addEventListener("click", (ev) => {
            if (suggestionsBox && !suggestionsBox.contains(ev.target) && ev.target !== ingredientsInput) {
                suggestionsBox.hidden = true;
            }
        });
    }

    // Favorite toggles
    document.querySelectorAll(".fav-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
            if (btn.disabled) return;
            const url = btn.dataset.url;
            const recipeId = Number(btn.dataset.recipeId);
            if (!url || !recipeId) return;
            btn.disabled = true;
            try {
                const resp = await fetch(url, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ recipe_id: recipeId }),
                });
                if (!resp.ok) return;
                const data = await resp.json();
                btn.classList.toggle("is-active", Boolean(data.favorited));
                const icon = btn.querySelector(".fav-icon");
                const label = btn.querySelector(".fav-label");
                if (icon && label) {
                    icon.textContent = data.favorited ? "♥" : "♡";
                    label.textContent = data.favorited ? "Gespeichert" : "Merken";
                } else {
                    btn.textContent = data.favorited ? "♥" : "♡";
                }
            } catch (_err) {
                // Ignore transient network errors
            } finally {
                btn.disabled = false;
            }
        });
    });

    // Live 1-5 star rating widget
    document.querySelectorAll(".rating-widget").forEach((widget) => {
        const url = widget.dataset.url;
        const recipeId = Number(widget.dataset.recipeId);
        const statusEl = widget.querySelector(".rating-status");
        const buttons = widget.querySelectorAll(".star-btn");

        buttons.forEach((btn) => {
            btn.addEventListener("click", async () => {
                const rating = Number(btn.dataset.star);
                if (!url || !recipeId || !rating) return;
                try {
                    const resp = await fetch(url, {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ recipe_id: recipeId, rating }),
                    });
                    if (!resp.ok) return;
                    buttons.forEach((b) => {
                        b.classList.toggle("is-selected", Number(b.dataset.star) <= rating);
                    });
                    if (statusEl) {
                        statusEl.textContent = `Gespeichert: ${rating} / 5 ★`;
                    }
                } catch (_err) {
                    if (statusEl) {
                        statusEl.textContent = "Fehler beim Speichern.";
                    }
                }
            });
        });
    });
})();
