(() => {
    const metaBase = document.querySelector('meta[name="api-base-url"]')?.getAttribute("content")?.trim() || "";
    const API_BASE = metaBase || (
        window.location.port === "5500" || window.location.port === "3000" || window.location.protocol === "file:"
            ? "http://127.0.0.1:8000"
            : ""
    );

    const PROFILE_DESCRIPTIONS = {
        pooled: "Pooled validation EER threshold from best_c40.pth (1 - 0.4119) for mixed image quality.",
        c40: "Validation EER threshold tuned for heavily compressed images (1 - 0.402).",
        c23: "Validation EER threshold tuned for lightly compressed video/frames (1 - 0.548).",
        c0: "High-precision uncompressed cutoff (1 - 0.040) that minimizes false alarms on crisp photos.",
        standard: "Raw symmetric 50% probability cutoff without validation calibration.",
    };

    const MODALITY_COPY = {
        video: {
            eyebrow: "MODALITY ROADMAP · NEXT STAGE",
            title: "Video Temporal Detection",
            copy: "Planned next: temporal frame-sequence analysis to catch frame-to-frame flicker and heavy compression artifacts that single images miss.",
        },
        audio: {
            eyebrow: "MODALITY ROADMAP · PLANNED",
            title: "Audio Deepfake Detection",
            copy: "Planned next: spectrogram and speech-artifact classification to detect cloned or synthesized voices alongside face inspection.",
        },
    };

    const state = {
        selectedFile: null,
        lastResult: null,
        activeView: "original",
        engineReady: false,
    };

    // Navigation & status elements
    const navItems = Array.from(document.querySelectorAll(".nav-item"));
    const mainImageEl = document.getElementById("modality-image");
    const placeholderEl = document.getElementById("modality-placeholder");
    const backToImageBtn = document.getElementById("back-to-image-btn");
    const statusPill = document.getElementById("engine-status-pill");
    const statusText = document.getElementById("engine-status-text");
    const enginePopover = document.getElementById("engine-popover");
    const engineDetailMsg = document.getElementById("engine-detail-msg");
    const metaDevice = document.getElementById("meta-device");
    const metaCkpt = document.getElementById("meta-checkpoint");
    const metaDeps = document.getElementById("meta-deps");

    // Upload & controls
    const uploadView = document.getElementById("upload-view");
    const inspectorView = document.getElementById("inspector-view");
    const imageInput = document.getElementById("image-input");
    const dropZone = document.getElementById("drop-zone");
    const uploadPreviewImg = document.getElementById("upload-preview-img");
    const dropPlaceholder = document.getElementById("drop-placeholder");
    const selectedFileLabel = document.getElementById("selected-file-label");
    const profileSelect = document.getElementById("profile-select");
    const profileHint = document.getElementById("profile-hint");
    const gradcamToggle = document.getElementById("gradcam-toggle");
    const analyzeButton = document.getElementById("analyze-button");
    const uploadStatusMsg = document.getElementById("upload-status-msg");

    // Inspector views
    const viewTabs = Array.from(document.querySelectorAll(".view-tab"));
    const singleCanvasWrap = document.getElementById("single-canvas-wrap");
    const inspectorImg = document.getElementById("inspector-img");
    const faceBoxSvg = document.getElementById("face-box-svg");
    const faceBoxRect = document.getElementById("face-box-rect");
    const inspectorCaption = document.getElementById("inspector-caption");
    const spotsGrid = document.getElementById("spots-grid");
    const reanalyzeButton = document.getElementById("reanalyze-button");
    const replaceButton = document.getElementById("replace-button");

    // Sidebar report
    const reportEmpty = document.getElementById("report-empty");
    const reportBody = document.getElementById("report-body");
    const verdictCard = document.getElementById("verdict-card");
    const verdictLabel = document.getElementById("verdict-label");
    const verdictSub = document.getElementById("verdict-sub");
    const fakeProbVal = document.getElementById("fake-prob-val");
    const realProbVal = document.getElementById("real-prob-val");
    const fakeProbBar = document.getElementById("fake-prob-bar");
    const thresholdMarker = document.getElementById("threshold-marker");
    const cutoffCaption = document.getElementById("cutoff-caption");
    const sidebarFaceThumb = document.getElementById("sidebar-face-thumb");
    const telFaces = document.getElementById("tel-faces");
    const telCutoff = document.getElementById("tel-cutoff");
    const telCkpt = document.getElementById("tel-ckpt");
    const telLatency = document.getElementById("tel-latency");
    const downloadJsonBtn = document.getElementById("download-json-btn");

    async function refreshHealth() {
        statusPill.className = "status-pill is-checking";
        statusText.textContent = "Checking engine...";
        try {
            const resp = await fetch(`${API_BASE}/health`);
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const data = await resp.json();
            state.engineReady = Boolean(data.model_loaded);
            engineDetailMsg.textContent = data.message || "";
            metaDevice.textContent = data.device || "cpu";
            metaCkpt.textContent = data.checkpoint_name || "Missing (best_c40.pth)";
            const deps = data.dependencies || {};
            metaDeps.textContent = `timm=${deps.timm ? "OK" : "Missing"}, mtcnn=${deps.facenet_pytorch ? "OK" : "Missing"}`;

            if (state.engineReady) {
                statusPill.className = "status-pill is-ready";
                statusText.textContent = `Ready · ${data.checkpoint_name} · ${data.device}`;
            } else {
                statusPill.className = "status-pill is-waiting";
                statusText.textContent = "Model waiting for checkpoint";
            }
        } catch (err) {
            state.engineReady = false;
            statusPill.className = "status-pill is-offline";
            statusText.textContent = "Backend offline";
            engineDetailMsg.textContent = "Start FastAPI server (`uvicorn backend.main:app --port 8000`) to connect.";
            metaDevice.textContent = "—";
            metaCkpt.textContent = "—";
            metaDeps.textContent = "—";
        }
    }

    function switchModality(mod) {
        navItems.forEach((btn) => btn.classList.toggle("is-active", btn.dataset.modality === mod));
        if (mod === "image") {
            mainImageEl.hidden = false;
            placeholderEl.hidden = true;
            return;
        }
        const info = MODALITY_COPY[mod];
        document.getElementById("placeholder-eyebrow").textContent = info.eyebrow;
        document.getElementById("placeholder-title").textContent = info.title;
        document.getElementById("placeholder-copy").textContent = info.copy;
        mainImageEl.hidden = true;
        placeholderEl.hidden = false;
    }

    navItems.forEach((btn) => {
        btn.addEventListener("click", () => switchModality(btn.dataset.modality));
    });
    backToImageBtn.addEventListener("click", () => switchModality("image"));

    statusPill.addEventListener("click", () => {
        const nextOpen = enginePopover.hidden;
        enginePopover.hidden = !nextOpen;
        statusPill.setAttribute("aria-expanded", String(nextOpen));
    });
    document.addEventListener("click", (evt) => {
        if (!statusPill.contains(evt.target) && !enginePopover.contains(evt.target)) {
            enginePopover.hidden = true;
            statusPill.setAttribute("aria-expanded", "false");
        }
    });

    profileSelect.addEventListener("change", () => {
        profileHint.textContent = PROFILE_DESCRIPTIONS[profileSelect.value] || "";
    });

    function handleFileSelection(file) {
        if (!file) return;
        const allowed = ["image/jpeg", "image/png", "image/webp"];
        if (!allowed.includes(file.type)) {
            uploadStatusMsg.textContent = "Please choose a valid JPEG, PNG, or WebP image.";
            uploadStatusMsg.className = "status-message is-error";
            return;
        }
        if (file.size > 10 * 1024 * 1024) {
            uploadStatusMsg.textContent = "File exceeds the 10 MB safety limit.";
            uploadStatusMsg.className = "status-message is-error";
            return;
        }
        state.selectedFile = file;
        selectedFileLabel.textContent = `${file.name} (${(file.size / 1024).toFixed(0)} KB)`;
        uploadStatusMsg.textContent = "";
        uploadStatusMsg.className = "status-message";
        analyzeButton.disabled = false;

        const reader = new FileReader();
        reader.onload = (e) => {
            uploadPreviewImg.src = e.target.result;
            uploadPreviewImg.hidden = false;
            dropPlaceholder.hidden = true;
        };
        reader.readAsDataURL(file);
    }

    imageInput.addEventListener("change", (e) => handleFileSelection(e.target.files[0]));
    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("is-dragover");
    });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("is-dragover"));
    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("is-dragover");
        if (e.dataTransfer?.files?.length) handleFileSelection(e.dataTransfer.files[0]);
    });

    function renderActiveVisual(viewName) {
        state.activeView = viewName;
        viewTabs.forEach((t) => t.classList.toggle("is-active", t.dataset.view === viewName));
        const res = state.lastResult;
        if (!res) return;

        const vis = res.visuals || {};
        faceBoxSvg.hidden = true;
        spotsGrid.hidden = true;
        singleCanvasWrap.hidden = false;

        if (viewName === "original") {
            inspectorImg.src = vis.original_png || "";
            if (res.has_face && Array.isArray(res.selected_face_box) && res.selected_face_box.length === 4) {
                const [x1, y1, x2, y2] = res.selected_face_box;
                faceBoxSvg.setAttribute("viewBox", `0 0 ${res.image_width} ${res.image_height}`);
                faceBoxRect.setAttribute("x", String(x1));
                faceBoxRect.setAttribute("y", String(y1));
                faceBoxRect.setAttribute("width", String(Math.max(1, x2 - x1)));
                faceBoxRect.setAttribute("height", String(Math.max(1, y2 - y1)));
                faceBoxSvg.classList.toggle("is-fake", res.label === "FAKE");
                faceBoxSvg.hidden = false;
                inspectorCaption.textContent = `Original image (${res.image_width}×${res.image_height}) with highest-risk face box highlighted.`;
            } else {
                inspectorCaption.textContent = `Original image (${res.image_width}×${res.image_height}) — no valid face detected; analyzed full frame.`;
            }
            return;
        }

        if (viewName === "full-cam") {
            inspectorImg.src = vis.full_gradcam_png || vis.original_png || "";
            inspectorCaption.textContent = "Full-Image Grad-CAM: red/yellow shows where DINOv2 + Multi-Spot focused across the whole scene.";
            return;
        }

        if (viewName === "face-cam") {
            inspectorImg.src = vis.face_gradcam_png || vis.face_crop_png || vis.original_png || "";
            inspectorCaption.textContent = "Face-Crop Grad-CAM: close-up attention over forehead, eyes, nose, and mouth.";
            return;
        }

        if (viewName === "spots") {
            singleCanvasWrap.hidden = true;
            spotsGrid.hidden = false;
            spotsGrid.replaceChildren();
            const spots = (vis.face_spot_gradcams && vis.face_spot_gradcams.length)
                ? vis.face_spot_gradcams
                : (vis.full_spot_gradcams || []);
            const sourceTag = (vis.face_spot_gradcams && vis.face_spot_gradcams.length) ? "Face Crop" : "Full Image";
            spots.forEach((src, i) => {
                const card = document.createElement("div");
                card.className = "spot-card";
                const img = document.createElement("img");
                img.src = src;
                img.alt = `${sourceTag} Spot ${i + 1}`;
                const lbl = document.createElement("span");
                lbl.textContent = `${sourceTag} · Spot Attention ${i + 1}`;
                card.append(img, lbl);
                spotsGrid.appendChild(card);
            });
        }
    }

    viewTabs.forEach((tab) => {
        tab.addEventListener("click", () => renderActiveVisual(tab.dataset.view));
    });

    function renderReport(data) {
        state.lastResult = data;
        reportEmpty.hidden = true;
        reportBody.hidden = false;
        uploadView.hidden = true;
        inspectorView.hidden = false;

        const isFake = data.label === "FAKE";
        verdictCard.className = `verdict-card ${isFake ? "is-fake" : "is-real"}`;
        verdictLabel.textContent = isFake ? "LIKELY FAKE" : "LIKELY REAL";
        verdictSub.textContent = isFake
            ? `Fake risk score (${(data.fake_probability * 100).toFixed(1)}%) meets or exceeds the calibrated cutoff.`
            : `Fake risk score (${(data.fake_probability * 100).toFixed(1)}%) stays below the calibrated fake cutoff.`;

        fakeProbVal.textContent = `${(data.fake_probability * 100).toFixed(1)}%`;
        realProbVal.textContent = `${(data.real_probability * 100).toFixed(1)}%`;
        fakeProbBar.style.width = `${Math.min(100, Math.max(0, data.fake_probability * 100)).toFixed(1)}%`;
        fakeProbBar.className = `bar-fill ${isFake ? "is-fake" : "is-real"}`;
        thresholdMarker.style.left = `${(data.decision_threshold * 100).toFixed(1)}%`;
        cutoffCaption.textContent = `White marker = calibrated fake cutoff (${(data.decision_threshold * 100).toFixed(1)}%).`;

        if (data.visuals?.face_crop_png) {
            sidebarFaceThumb.src = data.visuals.face_crop_png;
            sidebarFaceThumb.hidden = false;
        } else {
            sidebarFaceThumb.hidden = true;
        }

        telFaces.textContent = data.has_face
            ? `${data.num_faces_checked} detected (#${(data.selected_face_index ?? 0) + 1} used)`
            : "None (full-frame mode)";
        telCutoff.textContent = `${data.threshold_profile} (${data.decision_threshold.toFixed(4)})`;
        telCkpt.textContent = data.checkpoint_name || "—";
        telLatency.textContent = `${data.latency_ms} ms`;

        const hasGradcam = Boolean(data.gradcam_enabled);
        viewTabs.find((t) => t.dataset.view === "full-cam").disabled = !hasGradcam;
        viewTabs.find((t) => t.dataset.view === "face-cam").disabled = !(hasGradcam && data.has_face && data.visuals?.face_gradcam_png);
        viewTabs.find((t) => t.dataset.view === "spots").disabled = !hasGradcam;

        renderActiveVisual(hasGradcam ? "full-cam" : "original");
    }

    async function runAnalysis() {
        if (!state.selectedFile) return;
        analyzeButton.disabled = true;
        reanalyzeButton.disabled = true;
        uploadStatusMsg.textContent = "Running DINOv2 ViT-L/14-Reg + Dual-View Grad-CAM...";
        uploadStatusMsg.className = "status-message";

        try {
            const form = new FormData();
            form.append("file", state.selectedFile);
            form.append("threshold_profile", profileSelect.value);
            form.append("include_gradcam", String(gradcamToggle.checked));

            const resp = await fetch(`${API_BASE}/api/image/predict`, {
                method: "POST",
                body: form,
            });
            const payload = await resp.json().catch(() => ({}));
            if (!resp.ok) {
                throw new Error(payload.detail || `Server returned HTTP ${resp.status}`);
            }
            renderReport(payload);
            uploadStatusMsg.textContent = "";
        } catch (err) {
            uploadView.hidden = false;
            inspectorView.hidden = true;
            uploadStatusMsg.textContent = err.message || "Prediction request failed.";
            uploadStatusMsg.className = "status-message is-error";
        } finally {
            analyzeButton.disabled = false;
            reanalyzeButton.disabled = false;
            refreshHealth();
        }
    }

    analyzeButton.addEventListener("click", runAnalysis);
    reanalyzeButton.addEventListener("click", runAnalysis);
    replaceButton.addEventListener("click", () => {
        uploadView.hidden = false;
        inspectorView.hidden = true;
        imageInput.click();
    });

    downloadJsonBtn.addEventListener("click", () => {
        if (!state.lastResult) return;
        const { visuals: _omitted, ...cleanReport } = state.lastResult;
        const blob = new Blob([JSON.stringify(cleanReport, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "deepfake_image_report.json";
        a.click();
        URL.revokeObjectURL(url);
    });

    refreshHealth();
})();
