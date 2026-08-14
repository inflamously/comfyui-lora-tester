// Shared card-grid UI for the LoraPicker node widget and the standalone
// /lora_picker/ page. Pure DOM, no ComfyUI imports — the caller supplies
// viewUrl() and owns the network round-trip via onConfirm/onKeepAll.

const STYLE_ID = "lora-picker-grid-css";
const CARD_MIN = 210;
const HOVER_DELAY_MS = 150;

export function injectStyles() {
    if (document.getElementById(STYLE_ID)) return;
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = `
        .lp-pick { display: flex; flex-direction: column; gap: 6px; min-height: 0; flex: 1 1 auto; }
        .lp-header { display: flex; align-items: center; justify-content: space-between;
                     gap: 8px; flex: 0 0 auto; color: #aaa; font-size: 12px; }
        .lp-pager { display: flex; align-items: center; gap: 6px; white-space: nowrap; }
        .lp-pager button { padding: 2px 10px; font-size: 13px; cursor: pointer; }
        .lp-pager button:disabled { opacity: 0.4; cursor: default; }
        .lp-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
                   gap: 8px; overflow-y: auto; min-height: 0; flex: 1 1 auto; align-content: start; }
        .lp-card { display: flex; flex-direction: column; gap: 4px; padding: 6px;
                   border: 2px solid #3a7; border-radius: 6px; background: #2a332e;
                   cursor: pointer; user-select: none; }
        .lp-card.lp-trash { border-color: #733; background: #332a2a; opacity: 0.5; }
        .lp-thumbs { display: flex; flex-wrap: wrap; gap: 3px; }
        .lp-thumbs img { height: 120px; border-radius: 3px; object-fit: contain; }
        .lp-compact .lp-thumbs img { height: 80px; }
        .lp-card-footer { display: flex; align-items: center; gap: 6px; font-size: 12px; }
        .lp-name { flex: 1 1 auto; word-break: break-all; display: -webkit-box;
                   -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
        .lp-badge { flex: 0 0 auto; font-size: 10px; font-weight: bold; padding: 1px 6px;
                    border-radius: 3px; background: #3a7; color: #042; }
        .lp-card.lp-trash .lp-badge { background: #733; color: #fdd; }
        .lp-footer { display: flex; gap: 8px; justify-content: flex-end; flex: 0 0 auto; }
        .lp-footer button { padding: 4px 14px; font-size: 12px; cursor: pointer; }
        .lp-footer button:disabled { opacity: 0.4; cursor: default; }
        .lp-overlay { position: fixed; inset: 0; z-index: 9999; display: none;
                      flex-direction: column; align-items: center; justify-content: center;
                      gap: 8px; pointer-events: none; background: rgba(0, 0, 0, 0.55); }
        .lp-overlay.lp-visible { display: flex; }
        .lp-overlay img { max-width: 90vw; max-height: 85vh; object-fit: contain;
                          border-radius: 4px; box-shadow: 0 0 24px rgba(0, 0, 0, 0.8); }
        .lp-overlay-caption { color: #ddd; font-family: sans-serif; font-size: 13px;
                              background: rgba(0, 0, 0, 0.7); padding: 4px 12px;
                              border-radius: 4px; max-width: 90vw; }
    `;
    document.head.appendChild(style);
}

// Hover preview singleton. pointer-events: none so mouseleave still fires on
// the thumb underneath; position: fixed on body escapes ComfyUI's canvas
// transform (transforms only apply to the DOM-widget container).
let overlay = null;
let overlayImg = null;
let overlayCaption = null;
let hoverTimer = null;
let hoverToken = 0;

function ensureOverlay() {
    if (overlay) return;
    injectStyles();
    overlay = document.createElement("div");
    overlay.className = "lp-overlay";
    overlayImg = document.createElement("img");
    overlayCaption = document.createElement("div");
    overlayCaption.className = "lp-overlay-caption";
    overlay.appendChild(overlayImg);
    overlay.appendChild(overlayCaption);
    document.body.appendChild(overlay);
}

function hideOverlay() {
    hoverToken++;
    clearTimeout(hoverTimer);
    overlay?.classList.remove("lp-visible");
}

function wireHover(img, fullSrc, caption) {
    img.addEventListener("mouseenter", () => {
        ensureOverlay();
        const token = ++hoverToken;
        overlayCaption.textContent = caption;
        clearTimeout(hoverTimer);
        hoverTimer = setTimeout(() => {
            if (token === hoverToken) {
                overlayImg.src = fullSrc; // only fetch if cursor actually lingered
                overlay.classList.add("lp-visible");
            }
        }, HOVER_DELAY_MS);
    });
    img.addEventListener("mouseleave", hideOverlay);
}

export function buildPickUI({ payload, viewUrl, onConfirm, onKeepAll, compact = false }) {
    injectStyles();
    const { min_count, captions, loras } = payload;
    const selected = new Set(loras.map((l) => l.name));
    let page = 0;
    let pageSize = 8;

    const el = document.createElement("div");
    el.className = "lp-pick" + (compact ? " lp-compact" : "");

    const header = document.createElement("div");
    header.className = "lp-header";
    const counter = document.createElement("div");
    const pager = document.createElement("div");
    pager.className = "lp-pager";
    const prevBtn = document.createElement("button");
    prevBtn.textContent = "‹";
    const pageLabel = document.createElement("span");
    const nextBtn = document.createElement("button");
    nextBtn.textContent = "›";
    pager.appendChild(prevBtn);
    pager.appendChild(pageLabel);
    pager.appendChild(nextBtn);
    header.appendChild(counter);
    header.appendChild(pager);

    const grid = document.createElement("div");
    grid.className = "lp-grid";

    const footer = document.createElement("div");
    footer.className = "lp-footer";
    const keepAllBtn = document.createElement("button");
    keepAllBtn.textContent = "Keep all";
    const confirmBtn = document.createElement("button");
    confirmBtn.textContent = "Trash unpicked";
    footer.appendChild(keepAllBtn);
    footer.appendChild(confirmBtn);

    el.appendChild(header);
    el.appendChild(grid);
    el.appendChild(footer);

    function pageCount() {
        return Math.max(1, Math.ceil(loras.length / pageSize));
    }

    function refreshCounter() {
        counter.textContent =
            `Click cards to toggle keep / trash — keeping ${selected.size} / ${loras.length} (minimum ${min_count})`;
        confirmBtn.disabled = selected.size < min_count;
    }

    function refreshPager() {
        pageLabel.textContent = `Page ${page + 1}/${pageCount()}`;
        prevBtn.disabled = page === 0;
        nextBtn.disabled = page >= pageCount() - 1;
    }

    function renderPage() {
        hideOverlay();
        grid.replaceChildren();
        for (const lora of loras.slice(page * pageSize, (page + 1) * pageSize)) {
            const card = document.createElement("div");
            card.className = "lp-card";

            const thumbs = document.createElement("div");
            thumbs.className = "lp-thumbs";
            lora.images.forEach((pair, j) => {
                const img = document.createElement("img");
                const thumbUrl = viewUrl(pair.thumb);
                const fullUrl = viewUrl(pair.full);
                img.src = thumbUrl;
                img.loading = "lazy";
                wireHover(img, fullUrl, `${lora.name} — ${captions[j] ?? ""}`);
                thumbs.appendChild(img);
            });

            const cardFooter = document.createElement("div");
            cardFooter.className = "lp-card-footer";
            const name = document.createElement("div");
            name.className = "lp-name";
            name.textContent = lora.name;
            const badge = document.createElement("div");
            badge.className = "lp-badge";
            cardFooter.appendChild(name);
            cardFooter.appendChild(badge);

            const paint = () => {
                const keep = selected.has(lora.name);
                card.classList.toggle("lp-trash", !keep);
                badge.textContent = keep ? "KEEP" : "TRASH";
            };

            card.addEventListener("click", () => {
                hideOverlay();
                if (selected.has(lora.name)) selected.delete(lora.name);
                else selected.add(lora.name);
                paint();
                refreshCounter();
            });

            paint();
            card.appendChild(thumbs);
            card.appendChild(cardFooter);
            grid.appendChild(card);
        }
        refreshPager();
    }

    function recomputePageSize() {
        const width = grid.clientWidth;
        if (!width) return false;
        const cols = Math.max(1, Math.floor(width / CARD_MIN));
        const next = Math.min(10, Math.max(4, cols * 2)); // ~two card rows per page
        if (next === pageSize) return false;
        pageSize = next;
        page = Math.min(page, pageCount() - 1);
        return true;
    }

    prevBtn.addEventListener("click", () => {
        if (page > 0) { page--; renderPage(); }
    });
    nextBtn.addEventListener("click", () => {
        if (page < pageCount() - 1) { page++; renderPage(); }
    });

    function setBusy(busy) {
        keepAllBtn.disabled = busy;
        confirmBtn.disabled = busy || selected.size < min_count;
        prevBtn.disabled = busy || page === 0;
        nextBtn.disabled = busy || page >= pageCount() - 1;
    }

    confirmBtn.addEventListener("click", () => {
        hideOverlay();
        setBusy(true);
        onConfirm([...selected]);
    });
    keepAllBtn.addEventListener("click", () => {
        hideOverlay();
        setBusy(true);
        onKeepAll();
    });

    // Adapt the page size to the available width; the grid is empty until it
    // is attached to the document, so the first observation does the sizing.
    let resizeTimer = null;
    const observer = new ResizeObserver(() => {
        clearTimeout(resizeTimer);
        resizeTimer = setTimeout(() => {
            if (recomputePageSize()) renderPage();
        }, 100);
    });
    observer.observe(grid);

    function destroy() {
        clearTimeout(resizeTimer);
        observer.disconnect();
    }

    refreshCounter();
    renderPage();
    return { el, selected, setBusy, destroy };
}
