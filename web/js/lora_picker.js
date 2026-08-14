import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";
import { buildPickUI, injectStyles } from "./picker_grid.js";

function viewUrl(ref) {
    return api.apiURL(
        `/view?filename=${encodeURIComponent(ref.filename)}` +
        `&type=${encodeURIComponent(ref.type)}` +
        `&subfolder=${encodeURIComponent(ref.subfolder ?? "")}`
    );
}

function toast(severity, detail) {
    app.extensionManager?.toast?.add?.({
        severity,
        summary: "Lora Picker",
        detail,
        life: 6000,
    });
}

const WIDGET_HEIGHT = 480;

function buildPickerUI(node) {
    injectStyles();
    const root = document.createElement("div");
    root.style.cssText = `
        display: flex; flex-direction: column; gap: 6px; height: 100%;
        box-sizing: border-box; padding: 6px; overflow: hidden;
        background: #1d1d1d; border: 1px solid #444; border-radius: 6px;
        color: #ddd; font-family: sans-serif; font-size: 12px;
    `;

    const widget = node.addDOMWidget("picker", "LORA_PICKER", root, {
        serialize: false,
        hideOnZoom: false,
    });
    widget.computeSize = (width) => [width, WIDGET_HEIGHT];

    const ui = {
        payload: null,
        gridUI: null,

        setPlaceholder(text) {
            this.payload = null;
            this.gridUI?.destroy();
            this.gridUI = null;
            root.innerHTML = "";
            const msg = document.createElement("div");
            msg.style.cssText = "color: #777; padding: 8px;";
            msg.textContent = text;
            root.appendChild(msg);
        },

        show(payload) {
            this.payload = payload;
            this.gridUI?.destroy();
            root.innerHTML = "";
            this.gridUI = buildPickUI({
                payload,
                viewUrl,
                compact: true,
                onConfirm: (keep) => this.send(keep),
                onKeepAll: () => this.send(null),
            });
            root.appendChild(this.gridUI.el);
            node.setSize([Math.max(node.size[0], 560), Math.max(node.size[1], WIDGET_HEIGHT + 120)]);
            node.setDirtyCanvas(true, false);
        },

        async send(keep) {
            if (!this.payload) return;
            try {
                const resp = await api.fetchApi("/lora_picker/select", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ node_id: this.payload.node_id, keep }),
                });
                const data = await resp.json();
                if (!resp.ok || !data.ok) {
                    toast("error", data.error ?? `Request failed (${resp.status})`);
                    this.gridUI?.setBusy(false);
                    return;
                }
                this.sig = null;
                if (keep === null) {
                    this.setPlaceholder("Kept all loras; nothing trashed. Re-queue to pick again.");
                    toast("info", "Kept all loras; nothing trashed.");
                } else {
                    this.setPlaceholder(
                        `Trashed ${data.moved.length}, kept ${data.kept.length}. Re-queue to continue the cull.`);
                    toast("success",
                        `Trashed ${data.moved.length}, kept ${data.kept.length}. Re-queue to continue the cull.`);
                }
            } catch (e) {
                toast("error", `Selection failed: ${e}`);
                this.gridUI?.setBusy(false);
            }
        },
    };

    ui.setPlaceholder("Run the workflow to generate picks.");
    return ui;
}

// Custom websocket message types are rejected by some frontends ("Unknown
// message type"), so the widget polls the server instead of listening for
// events — same channel the standalone /lora_picker/ page uses.
async function pollPending() {
    const resp = await api.fetchApi("/lora_picker/pending");
    const data = await resp.json();
    const pendingById = new Map((data.pending ?? []).map((p) => [String(p.node_id), p]));
    const finishedById = new Map((data.finished ?? []).map((f) => [String(f.node_id), f]));

    for (const node of app.graph._nodes ?? []) {
        const ui = node.loraPickerUI;
        if (!ui) continue;
        const id = String(node.id);

        const pending = pendingById.get(id);
        if (pending) {
            const sig = JSON.stringify(pending);
            if (ui.sig !== sig) {
                ui.sig = sig;
                ui.show(pending);
            }
            continue;
        }

        if (ui.payload) {
            // Was showing a pick that no longer exists server-side
            // (resolved in another tab or via the standalone page).
            ui.sig = null;
            ui.setPlaceholder("Pick resolved elsewhere. Re-queue to continue the cull.");
        }

        const finished = finishedById.get(id);
        if (finished && ui.finishedSig !== sigOf(finished)) {
            ui.finishedSig = sigOf(finished);
            ui.sig = null;
            ui.setPlaceholder(`Culling finished — ${finished.remaining.length} loras remain.`);
        }
    }
}

function sigOf(finished) {
    return JSON.stringify(finished.remaining);
}

app.registerExtension({
    name: "lora_tester.lora_picker",

    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "LoraPicker" && nodeData.name !== "LoraPickerAdvanced") return;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            onNodeCreated?.apply(this, arguments);
            if (!this.addDOMWidget) {
                console.warn("[LoraPicker] addDOMWidget unavailable; use the /lora_picker/ page instead.");
                return;
            }
            this.loraPickerUI = buildPickerUI(this);
        };
    },

    setup() {
        console.log("[LoraPicker] frontend extension loaded");
        const tick = () => pollPending().catch((e) =>
            console.warn("[LoraPicker] pending poll failed:", e));
        tick();
        setInterval(tick, 2500);
    },
});
