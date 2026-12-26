/**
 * PixelLab — Ultra-Minimal 60fps Client Preview + From-Scratch Python Backend
 *
 * - Grouped 240px sidebar (Basic, Color & Light, Noise & Blur, Edges & Sharpen, Frequency, Segmentation)
 * - Fast point ops (Grayscale, Black & White, Brightness, Contrast, Gamma):
 *     Instant 60fps HTML5 Canvas preview (zero network calls while dragging).
 * - Heavy backend-only filters:
 *     600px downscaled preview on slider release (`change`) with AbortController.
 * - "Keep Step" runs the step through Python/NumPy and appends a removable chip
 *   to the slim bottom pipeline bar. "Download" runs the full-res Python pipeline.
 */

(() => {
  "use strict";

  const PREVIEW_MAX_DIM = 600;

  // =========================================================================
  // 1. Categorized Filter Registry (11 Goals)
  // =========================================================================
  const FILTER_GROUPS = [
    {
      category: "Basic",
      filters: [
        {
          id: "grayscale",
          label: "Grayscale",
          instant: true,
          methods: null,
          sliders: [],
        },
        {
          id: "binary",
          label: "Black & White",
          instant: true,
          methods: null,
          sliders: [
            { key: "threshold", label: "Threshold", min: 0, max: 255, step: 1, default: 128 },
          ],
        },
      ],
    },
    {
      category: "Color & Light",
      filters: [
        {
          id: "brightness",
          label: "Brightness",
          instant: true,
          methods: null,
          sliders: [
            { key: "bias", label: "Bias", min: -100, max: 100, step: 1, default: 0, signed: true },
          ],
        },
        {
          id: "contrast",
          label: "Contrast",
          instant: true,
          methods: [
            { id: "histogram_equalization", label: "Hist Eq" },
            { id: "contrast_stretching", label: "Stretch" },
          ],
          sliders: [],
        },
        {
          id: "gamma",
          label: "Gamma",
          instant: true,
          methods: null,
          sliders: [
            { key: "gamma", label: "Gamma", min: 0.1, max: 3.0, step: 0.05, default: 1.0, decimals: 2 },
          ],
        },
      ],
    },
    {
      category: "Noise & Blur",
      filters: [
        {
          id: "remove_noise",
          label: "Remove Noise",
          instant: false,
          methods: [
            { id: "median", label: "Median" },
            { id: "average", label: "Average" },
          ],
          sliders: [
            { key: "kernel_size", label: "Kernel", min: 3, max: 7, step: 2, default: 3, isKernel: true },
          ],
        },
        {
          id: "blur",
          label: "Blur / Smooth",
          instant: false,
          methods: [
            { id: "average", label: "Average" },
            { id: "gaussian_lowpass", label: "Gaussian" },
            { id: "butterworth_lowpass", label: "Butterworth" },
          ],
          sliders: [
            { key: "kernel_size", label: "Kernel", min: 3, max: 7, step: 2, default: 5, isKernel: true, showFor: ["average"] },
            { key: "cutoff", label: "Cutoff D₀", min: 5, max: 160, step: 1, default: 40, showFor: ["gaussian_lowpass", "butterworth_lowpass"] },
            { key: "order", label: "Order n", min: 1, max: 6, step: 1, default: 2, showFor: ["butterworth_lowpass"] },
          ],
        },
      ],
    },
    {
      category: "Edges & Sharpen",
      filters: [
        {
          id: "edges",
          label: "Detect Edges",
          instant: false,
          methods: [
            { id: "sobel", label: "Sobel" },
            { id: "laplacian", label: "Laplacian" },
          ],
          sliders: [],
        },
        {
          id: "sharpen",
          label: "Sharpen",
          instant: false,
          methods: null,
          sliders: [
            { key: "cutoff", label: "Cutoff D₀", min: 5, max: 140, step: 1, default: 30 },
            { key: "order", label: "Order n", min: 1, max: 6, step: 1, default: 2 },
            { key: "strength", label: "Strength", min: 0.2, max: 2.5, step: 0.1, default: 1.2, decimals: 1 },
          ],
        },
      ],
    },
    {
      category: "Frequency",
      filters: [
        {
          id: "frequency",
          label: "Frequency Filters",
          instant: false,
          methods: [
            { id: "ideal_lowpass", label: "Ideal LP" },
            { id: "ideal_highpass", label: "Ideal HP" },
            { id: "gaussian_lowpass", label: "Gauss LP" },
            { id: "gaussian_highpass", label: "Gauss HP" },
          ],
          sliders: [
            { key: "cutoff", label: "Cutoff D₀", min: 5, max: 160, step: 1, default: 40 },
          ],
        },
      ],
    },
    {
      category: "Segmentation",
      filters: [
        {
          id: "segmentation",
          label: "Separate Objects",
          instant: false,
          methods: [
            { id: "knn", label: "KNN Color" },
            { id: "edge_hole_fill", label: "Edge + Fill" },
          ],
          sliders: [
            { key: "k", label: "Clusters K", min: 2, max: 12, step: 1, default: 4, showFor: ["knn"] },
            { key: "edge_threshold", label: "Threshold", min: 10, max: 180, step: 1, default: 45, showFor: ["edge_hole_fill"] },
          ],
        },
      ],
    },
  ];

  const FILTERS_MAP = {};
  FILTER_GROUPS.forEach((grp) => grp.filters.forEach((f) => { FILTERS_MAP[f.id] = f; }));

  // =========================================================================
  // 2. State
  // =========================================================================
  const state = {
    originalBlob: null,
    originalFilename: "",
    originalImageData: null,

    baseBlob: null,
    baseImageData: null,

    currentImageData: null,
    hasActivePreview: false,

    selectedFilterId: null,
    selectedMethod: {},
    paramValues: {},

    noiseType: "salt_pepper",
    noiseIntensity: 5,
    noiseOpen: false,

    // Committed steps: { type: "process"|"noise", goal, params, chipLabel, prevBlob, prevImageData }
    pipeline: [],

    isComparingOriginal: false,
    abortController: null,
    isBusy: false,
  };

  Object.values(FILTERS_MAP).forEach((f) => {
    if (f.methods && f.methods.length > 0) state.selectedMethod[f.id] = f.methods[0].id;
    f.sliders.forEach((s) => { state.paramValues[`${f.id}.${s.key}`] = s.default; });
  });

  // =========================================================================
  // 3. DOM References
  // =========================================================================
  const dom = {
    fileInput: document.getElementById("file-input"),
    btnUpload: document.getElementById("btn-upload"),
    btnEmptyUpload: document.getElementById("btn-empty-upload"),
    btnLoadSample: document.getElementById("btn-load-sample"),
    btnCompare: document.getElementById("btn-compare"),
    btnUndo: document.getElementById("btn-undo"),
    btnReset: document.getElementById("btn-reset"),
    btnDownload: document.getElementById("btn-download"),

    filtersList: document.getElementById("filters-list"),
    noiseDrawer: document.getElementById("noise-drawer"),
    noiseTypeBtns: document.querySelectorAll("[data-noise]"),
    noiseLabel: document.getElementById("noise-label"),
    noiseVal: document.getElementById("noise-val"),
    noiseSlider: document.getElementById("noise-slider"),
    btnApplyNoise: document.getElementById("btn-apply-noise"),
    btnToggleNoise: document.getElementById("btn-toggle-noise"),
    btnKeepStep: document.getElementById("btn-keep-step"),

    dropzone: document.getElementById("canvas-dropzone"),
    emptyState: document.getElementById("empty-state"),
    canvas: document.getElementById("preview-canvas"),
    toast: document.getElementById("toast"),

    pipelineBar: document.getElementById("pipeline-bar"),
    btnPipelineReset: document.getElementById("btn-pipeline-reset"),
  };

  const ctx = dom.canvas.getContext("2d", { willReadFrequently: true });

  // =========================================================================
  // 4. Instant 60fps Client-Side Point Operations (Exact Match to Python Math)
  // =========================================================================
  function runInstantPointOp(srcImageData, filterId, params) {
    const { width, height, data } = srcImageData;
    const out = new ImageData(width, height);
    const dst = out.data;
    const len = data.length;

    if (filterId === "grayscale") {
      for (let i = 0; i < len; i += 4) {
        const y = Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
        dst[i] = dst[i + 1] = dst[i + 2] = y;
        dst[i + 3] = 255;
      }
      return out;
    }

    if (filterId === "binary") {
      const t = Number(params.threshold ?? 128);
      for (let i = 0; i < len; i += 4) {
        const y = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
        const v = y >= t ? 255 : 0;
        dst[i] = dst[i + 1] = dst[i + 2] = v;
        dst[i + 3] = 255;
      }
      return out;
    }

    if (filterId === "brightness") {
      const bias = Number(params.bias ?? 0);
      for (let i = 0; i < len; i += 4) {
        let r = data[i] + bias;
        let g = data[i + 1] + bias;
        let b = data[i + 2] + bias;
        dst[i] = r < 0 ? 0 : r > 255 ? 255 : r;
        dst[i + 1] = g < 0 ? 0 : g > 255 ? 255 : g;
        dst[i + 2] = b < 0 ? 0 : b > 255 ? 255 : b;
        dst[i + 3] = 255;
      }
      return out;
    }

    if (filterId === "gamma") {
      const gamma = Math.max(0.05, Number(params.gamma ?? 1.0));
      const lut = new Uint8Array(256);
      for (let k = 0; k < 256; k++) {
        lut[k] = Math.min(255, Math.max(0, Math.round(Math.pow(k / 255, gamma) * 255)));
      }
      for (let i = 0; i < len; i += 4) {
        dst[i] = lut[data[i]];
        dst[i + 1] = lut[data[i + 1]];
        dst[i + 2] = lut[data[i + 2]];
        dst[i + 3] = 255;
      }
      return out;
    }

    if (filterId === "contrast") {
      const method = params.method || "histogram_equalization";
      if (method === "contrast_stretching") {
        let minR = 255, maxR = 0, minG = 255, maxG = 0, minB = 255, maxB = 0;
        for (let i = 0; i < len; i += 4) {
          if (data[i] < minR) minR = data[i];
          if (data[i] > maxR) maxR = data[i];
          if (data[i + 1] < minG) minG = data[i + 1];
          if (data[i + 1] > maxG) maxG = data[i + 1];
          if (data[i + 2] < minB) minB = data[i + 2];
          if (data[i + 2] > maxB) maxB = data[i + 2];
        }
        const sR = maxR > minR ? 255 / (maxR - minR) : 0;
        const sG = maxG > minG ? 255 / (maxG - minG) : 0;
        const sB = maxB > minB ? 255 / (maxB - minB) : 0;
        for (let i = 0; i < len; i += 4) {
          dst[i] = sR ? Math.round((data[i] - minR) * sR) : data[i];
          dst[i + 1] = sG ? Math.round((data[i + 1] - minG) * sG) : data[i + 1];
          dst[i + 2] = sB ? Math.round((data[i + 2] - minB) * sB) : data[i + 2];
          dst[i + 3] = 255;
        }
        return out;
      } else {
        const hist = new Uint32Array(256);
        const total = width * height;
        for (let i = 0; i < len; i += 4) {
          const y = Math.min(255, Math.max(0, Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2])));
          hist[y]++;
        }
        const lut = new Uint8Array(256);
        let cdf = 0;
        for (let k = 0; k < 256; k++) {
          cdf += hist[k] / total;
          lut[k] = Math.min(255, Math.max(0, Math.round(cdf * 255)));
        }
        for (let i = 0; i < len; i += 4) {
          const y = Math.min(255, Math.max(0, Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2])));
          const yEq = lut[y];
          if (y > 0) {
            const scale = yEq / y;
            dst[i] = Math.min(255, Math.round(data[i] * scale));
            dst[i + 1] = Math.min(255, Math.round(data[i + 1] * scale));
            dst[i + 2] = Math.min(255, Math.round(data[i + 2] * scale));
          } else {
            dst[i] = dst[i + 1] = dst[i + 2] = yEq;
          }
          dst[i + 3] = 255;
        }
        return out;
      }
    }

    return srcImageData;
  }

  // =========================================================================
  // 5. Helpers
  // =========================================================================
  let toastTimer = null;
  function showToast(msg) {
    dom.toast.textContent = msg;
    dom.toast.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => dom.toast.classList.add("hidden"), 3500);
  }

  function formatSliderVal(s, val) {
    const n = Number(val);
    if (s.isKernel) return `${n}×${n}`;
    const str = s.decimals != null ? n.toFixed(s.decimals) : String(n);
    return s.signed && n > 0 ? `+${str}` : str;
  }

  function buildChipLabel(goalId, params) {
    switch (goalId) {
      case "grayscale": return "Grayscale";
      case "binary": return `Binary (T=${params.threshold})`;
      case "brightness": return `Brightness (${params.bias >= 0 ? "+" : ""}${params.bias})`;
      case "contrast": return params.method === "contrast_stretching" ? "Contrast Stretch" : "Hist Eq";
      case "gamma": return `Gamma (${Number(params.gamma).toFixed(2)})`;
      case "remove_noise": return `${params.method === "median" ? "Median" : "Average"} (${params.kernel_size}×${params.kernel_size})`;
      case "blur": {
        if (params.method === "average") return `Blur (${params.kernel_size}×${params.kernel_size})`;
        if (params.method === "gaussian_lowpass") return `Gaussian LP (${params.cutoff})`;
        return `Butterworth LP (${params.cutoff})`;
      }
      case "edges": return params.method === "sobel" ? "Sobel" : "Laplacian";
      case "sharpen": return `Sharpen (${params.cutoff})`;
      case "frequency": {
        const m = { ideal_lowpass: "Ideal LP", ideal_highpass: "Ideal HP", gaussian_lowpass: "Gauss LP", gaussian_highpass: "Gauss HP" };
        return `${m[params.method] || "FFT"} (${params.cutoff})`;
      }
      case "segmentation":
        return params.method === "knn" ? `KNN (K=${params.k})` : `Edge+Fill (${params.edge_threshold})`;
      default:
        return goalId;
    }
  }

  function getActiveParams(filterId) {
    const f = FILTERS_MAP[filterId];
    if (!f) return {};
    const params = {};
    if (f.methods && f.methods.length > 0) params.method = state.selectedMethod[filterId];
    f.sliders.forEach((s) => {
      if (!s.showFor || s.showFor.includes(params.method)) {
        params[s.key] = state.paramValues[`${filterId}.${s.key}`];
      }
    });
    return params;
  }

  async function dataUrlToBlob(dataUrl) {
    const res = await fetch(dataUrl);
    return res.blob();
  }

  function blobToImageData(blob, maxDim = null) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(url);
        let w = img.naturalWidth;
        let h = img.naturalHeight;
        if (maxDim && Math.max(w, h) > maxDim) {
          const scale = maxDim / Math.max(w, h);
          w = Math.max(1, Math.round(w * scale));
          h = Math.max(1, Math.round(h * scale));
        }
        const off = document.createElement("canvas");
        off.width = w;
        off.height = h;
        const octx = off.getContext("2d", { willReadFrequently: true });
        octx.drawImage(img, 0, 0, w, h);
        resolve(octx.getImageData(0, 0, w, h));
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        reject(new Error("Could not decode image."));
      };
      img.src = url;
    });
  }

  function drawImageData(imgData) {
    if (!imgData) return;
    if (dom.canvas.width !== imgData.width || dom.canvas.height !== imgData.height) {
      dom.canvas.width = imgData.width;
      dom.canvas.height = imgData.height;
    }
    ctx.putImageData(imgData, 0, 0);
  }

  function cancelBackendPreview() {
    if (state.abortController) {
      state.abortController.abort();
      state.abortController = null;
    }
  }

  // =========================================================================
  // 6. Preview Dispatcher (Instant Canvas vs 600px Python Backend)
  // =========================================================================
  function updatePreview() {
    if (!state.baseImageData || !state.selectedFilterId) return;
    const filter = FILTERS_MAP[state.selectedFilterId];
    const params = getActiveParams(filter.id);

    if (filter.instant) {
      cancelBackendPreview();
      state.currentImageData = runInstantPointOp(state.baseImageData, filter.id, params);
      state.hasActivePreview = true;
      renderCanvas();
      updateButtons();
    } else {
      runBackendPreview(filter.id, params);
    }
  }

  async function runBackendPreview(filterId, params) {
    if (!state.baseBlob) return;
    cancelBackendPreview();

    const controller = new AbortController();
    state.abortController = controller;

    const form = new FormData();
    form.append("file", state.baseBlob, "base.png");
    form.append("goal", filterId);
    form.append("params", JSON.stringify(params));
    form.append("cap_preview", "true");
    form.append("preview_max_dim", String(PREVIEW_MAX_DIM));

    try {
      const res = await fetch("/api/process", {
        method: "POST",
        body: form,
        signal: controller.signal,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Preview failed.");
      if (state.abortController !== controller) return;

      const blob = await dataUrlToBlob(data.image);
      const imgData = await blobToImageData(blob);
      if (state.abortController !== controller) return;

      state.currentImageData = imgData;
      state.hasActivePreview = true;
      renderCanvas();
      updateButtons();
    } catch (err) {
      if (err.name === "AbortError") return;
      showToast(err.message || "Error running filter.");
    } finally {
      if (state.abortController === controller) {
        state.abortController = null;
      }
    }
  }

  // =========================================================================
  // 7. Render Grouped Sidebar, Canvas & Slim Bottom Pipeline Bar
  // =========================================================================
  function renderFiltersSidebar() {
    dom.filtersList.innerHTML = "";

    FILTER_GROUPS.forEach((group) => {
      const groupWrap = document.createElement("div");
      groupWrap.className = "space-y-0.5";

      const catLabel = document.createElement("div");
      catLabel.className = "category-label";
      catLabel.textContent = group.category;
      groupWrap.appendChild(catLabel);

      group.filters.forEach((f) => {
        const isSelected = state.selectedFilterId === f.id;
        const item = document.createElement("div");

        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `filter-btn${isSelected ? " active" : ""}`;
        btn.textContent = f.label;
        btn.addEventListener("click", () => {
          if (state.selectedFilterId === f.id) {
            cancelBackendPreview();
            state.selectedFilterId = null;
            state.currentImageData = state.baseImageData;
            state.hasActivePreview = false;
            renderFiltersSidebar();
            renderCanvas();
            updateButtons();
            return;
          }
          state.selectedFilterId = f.id;
          renderFiltersSidebar();
          if (state.baseImageData) updatePreview();
        });
        item.appendChild(btn);

        if (isSelected) {
          const controls = document.createElement("div");
          controls.className = "inline-controls";
          let hasControls = false;

          const activeMethod = state.selectedMethod[f.id] || null;
          if (f.methods && f.methods.length > 0) {
            hasControls = true;
            const pills = document.createElement("div");
            pills.className = "flex flex-wrap gap-1";
            f.methods.forEach((m) => {
              const p = document.createElement("button");
              p.type = "button";
              p.className = `inline-pill${activeMethod === m.id ? " active" : ""}`;
              p.textContent = m.label;
              p.addEventListener("click", () => {
                state.selectedMethod[f.id] = m.id;
                renderFiltersSidebar();
                if (state.baseImageData) updatePreview();
              });
              pills.appendChild(p);
            });
            controls.appendChild(pills);
          }

          const visibleSliders = f.sliders.filter((s) => !s.showFor || s.showFor.includes(activeMethod));
          visibleSliders.forEach((s) => {
            hasControls = true;
            const key = `${f.id}.${s.key}`;
            const val = state.paramValues[key];

            const sWrap = document.createElement("div");
            sWrap.className = "space-y-1";

            const header = document.createElement("div");
            header.className = "flex justify-between text-[11px] text-[#71717A]";
            const lbl = document.createElement("span");
            lbl.textContent = s.label;
            const readout = document.createElement("span");
            readout.className = "font-mono text-[#18181B]";
            readout.textContent = formatSliderVal(s, val);
            header.appendChild(lbl);
            header.appendChild(readout);

            const input = document.createElement("input");
            input.type = "range";
            input.className = "clean-slider w-full";
            input.min = s.min;
            input.max = s.max;
            input.step = s.step;
            input.value = val;

            // Instant 60fps on drag for fast point ops
            input.addEventListener("input", (e) => {
              const nextVal = Number(e.target.value);
              state.paramValues[key] = nextVal;
              readout.textContent = formatSliderVal(s, nextVal);
              if (f.instant && state.baseImageData) {
                updatePreview();
              }
            });

            // Heavy backend filters update on slider release (`change`)
            if (!f.instant) {
              input.addEventListener("change", () => {
                if (state.baseImageData) updatePreview();
              });
            }

            sWrap.appendChild(header);
            sWrap.appendChild(input);
            controls.appendChild(sWrap);
          });

          if (hasControls) item.appendChild(controls);
        }

        groupWrap.appendChild(item);
      });

      dom.filtersList.appendChild(groupWrap);
    });
  }

  function renderPipelineBar() {
    dom.pipelineBar.innerHTML = "";

    const origin = document.createElement("span");
    origin.className = "pipe-origin";
    origin.textContent = "Original";
    dom.pipelineBar.appendChild(origin);

    state.pipeline.forEach((step, idx) => {
      const arrow = document.createElement("span");
      arrow.className = "pipe-arrow";
      arrow.textContent = "→";
      dom.pipelineBar.appendChild(arrow);

      const chip = document.createElement("span");
      chip.className = "pipe-chip";

      const txt = document.createElement("span");
      txt.textContent = step.chipLabel;
      chip.appendChild(txt);

      const rm = document.createElement("button");
      rm.type = "button";
      rm.className = "pipe-remove";
      rm.title = "Remove step";
      rm.textContent = "×";
      rm.addEventListener("click", () => removePipelineStep(idx));
      chip.appendChild(rm);

      dom.pipelineBar.appendChild(chip);
    });
  }

  function renderCanvas() {
    const hasImg = Boolean(state.originalImageData);
    dom.emptyState.classList.toggle("hidden", hasImg);
    dom.canvas.classList.toggle("hidden", !hasImg);
    if (!hasImg) return;

    const toDraw = state.isComparingOriginal
      ? state.originalImageData
      : (state.currentImageData || state.baseImageData);
    drawImageData(toDraw);
  }

  function updateButtons() {
    const hasImg = Boolean(state.originalBlob);
    const hasChanges = state.hasActivePreview || state.pipeline.length > 0;

    dom.btnCompare.disabled = !hasImg || !hasChanges;
    dom.btnUndo.disabled = !hasImg || !hasChanges || state.isBusy;
    dom.btnReset.disabled = !hasImg || !hasChanges || state.isBusy;
    dom.btnPipelineReset.disabled = !hasImg || state.pipeline.length === 0 || state.isBusy;
    dom.btnDownload.disabled = !hasImg || state.isBusy;
    dom.btnToggleNoise.disabled = !hasImg || state.isBusy;
    dom.btnApplyNoise.disabled = !hasImg || state.isBusy;
    dom.btnKeepStep.disabled = !hasImg || !state.hasActivePreview || state.isBusy;
  }

  // =========================================================================
  // 8. Image Loading, Pipeline Steps & Full-Res Download
  // =========================================================================
  async function loadImageFile(file) {
    const name = file.name || "image.png";
    const lower = name.toLowerCase();
    if (!lower.endsWith(".png") && !lower.endsWith(".jpg") && !lower.endsWith(".jpeg")) {
      showToast("Only JPG and PNG images are supported.");
      return;
    }

    try {
      cancelBackendPreview();
      const previewImgData = await blobToImageData(file, 1024);

      state.originalBlob = file;
      state.originalFilename = name;
      state.originalImageData = previewImgData;

      state.baseBlob = file;
      state.baseImageData = previewImgData;
      state.currentImageData = previewImgData;

      state.pipeline = [];
      state.selectedFilterId = null;
      state.hasActivePreview = false;
      state.isComparingOriginal = false;

      renderFiltersSidebar();
      renderPipelineBar();
      renderCanvas();
      updateButtons();
    } catch (err) {
      showToast(err.message || "Could not open image.");
    }
  }

  async function loadSampleImage() {
    try {
      const res = await fetch("/api/sample");
      if (!res.ok) throw new Error("Failed to load sample.");
      const data = await res.json();
      const blob = await dataUrlToBlob(data.image);
      const file = new File([blob], data.filename || "sample.png", { type: "image/png" });
      await loadImageFile(file);
    } catch (err) {
      showToast(err.message || "Could not load sample.");
    }
  }

  async function keepCurrentStep() {
    if (!state.baseBlob || !state.selectedFilterId || !state.hasActivePreview || state.isBusy) return;

    cancelBackendPreview();
    state.isBusy = true;
    updateButtons();

    const filterId = state.selectedFilterId;
    const params = getActiveParams(filterId);

    const form = new FormData();
    form.append("file", state.baseBlob, "base.png");
    form.append("goal", filterId);
    form.append("params", JSON.stringify(params));
    form.append("cap_preview", "true");
    form.append("preview_max_dim", "1024");

    try {
      const res = await fetch("/api/process", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to keep step.");

      const newBlob = await dataUrlToBlob(data.image);
      const newImgData = await blobToImageData(newBlob);

      state.pipeline.push({
        type: "process",
        goal: filterId,
        params,
        chipLabel: buildChipLabel(filterId, params),
        prevBlob: state.baseBlob,
        prevImageData: state.baseImageData,
      });

      state.baseBlob = newBlob;
      state.baseImageData = newImgData;
      state.currentImageData = newImgData;
      state.selectedFilterId = null;
      state.hasActivePreview = false;

      renderFiltersSidebar();
      renderPipelineBar();
      renderCanvas();
    } catch (err) {
      showToast(err.message || "Error keeping step.");
    } finally {
      state.isBusy = false;
      updateButtons();
    }
  }

  async function applyNoiseStep() {
    if (!state.baseBlob || state.isBusy) return;

    cancelBackendPreview();
    state.isBusy = true;
    updateButtons();

    const form = new FormData();
    form.append("file", state.baseBlob, "base.png");
    form.append("noise_type", state.noiseType);
    form.append("intensity", String(state.noiseIntensity));
    form.append("cap_preview", "true");
    form.append("preview_max_dim", "1024");

    try {
      const res = await fetch("/api/noise", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Noise failed.");

      const newBlob = await dataUrlToBlob(data.image);
      const newImgData = await blobToImageData(newBlob);
      const chipLabel = state.noiseType === "salt_pepper"
        ? `Salt & Pepper (${state.noiseIntensity}%)`
        : `Gaussian (σ=${state.noiseIntensity})`;

      state.pipeline.push({
        type: "noise",
        goal: "noise",
        params: { noise_type: state.noiseType, intensity: state.noiseIntensity },
        chipLabel,
        prevBlob: state.baseBlob,
        prevImageData: state.baseImageData,
      });

      state.baseBlob = newBlob;
      state.baseImageData = newImgData;
      state.currentImageData = newImgData;
      state.selectedFilterId = null;
      state.hasActivePreview = false;
      state.noiseOpen = false;
      dom.noiseDrawer.classList.add("hidden");

      renderFiltersSidebar();
      renderPipelineBar();
      renderCanvas();
    } catch (err) {
      showToast(err.message || "Error adding noise.");
    } finally {
      state.isBusy = false;
      updateButtons();
    }
  }

  async function removePipelineStep(index) {
    if (!state.originalBlob || state.isBusy) return;
    cancelBackendPreview();

    const remaining = state.pipeline.filter((_, i) => i !== index);
    if (remaining.length === 0) {
      resetAll();
      return;
    }

    state.isBusy = true;
    updateButtons();

    const payload = remaining.map((s) => ({ type: s.type, goal: s.goal, params: s.params }));
    const form = new FormData();
    form.append("file", state.originalBlob, state.originalFilename || "original.png");
    form.append("steps", JSON.stringify(payload));
    form.append("cap_preview", "true");
    form.append("preview_max_dim", "1024");

    try {
      const res = await fetch("/api/pipeline", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Pipeline update failed.");

      const newBlob = await dataUrlToBlob(data.image);
      const newImgData = await blobToImageData(newBlob);

      state.pipeline = remaining;
      state.baseBlob = newBlob;
      state.baseImageData = newImgData;
      state.currentImageData = newImgData;

      renderPipelineBar();
      renderCanvas();
      if (state.selectedFilterId) updatePreview();
    } catch (err) {
      showToast(err.message || "Error updating pipeline.");
    } finally {
      state.isBusy = false;
      updateButtons();
    }
  }

  function undoStep() {
    if (state.isBusy) return;
    cancelBackendPreview();

    if (state.hasActivePreview) {
      state.selectedFilterId = null;
      state.currentImageData = state.baseImageData;
      state.hasActivePreview = false;
      renderFiltersSidebar();
      renderCanvas();
      updateButtons();
      return;
    }

    if (state.pipeline.length === 0) return;
    const popped = state.pipeline.pop();
    if (popped.prevBlob && popped.prevImageData) {
      state.baseBlob = popped.prevBlob;
      state.baseImageData = popped.prevImageData;
      state.currentImageData = popped.prevImageData;
      state.selectedFilterId = null;
      state.hasActivePreview = false;
      renderFiltersSidebar();
      renderPipelineBar();
      renderCanvas();
      updateButtons();
    } else {
      removePipelineStep(state.pipeline.length);
    }
  }

  function resetAll() {
    if (!state.originalBlob || state.isBusy) return;
    cancelBackendPreview();

    state.pipeline = [];
    state.baseBlob = state.originalBlob;
    state.baseImageData = state.originalImageData;
    state.currentImageData = state.originalImageData;
    state.selectedFilterId = null;
    state.hasActivePreview = false;
    state.isComparingOriginal = false;

    renderFiltersSidebar();
    renderPipelineBar();
    renderCanvas();
    updateButtons();
  }

  async function downloadFullResolution() {
    if (!state.originalBlob || state.isBusy) return;

    const steps = state.pipeline.map((s) => ({
      type: s.type,
      goal: s.goal,
      params: s.params,
    }));

    if (state.hasActivePreview && state.selectedFilterId) {
      steps.push({
        type: "process",
        goal: state.selectedFilterId,
        params: getActiveParams(state.selectedFilterId),
      });
    }

    const baseName = (state.originalFilename || "image").replace(/\.[^.]+$/, "");

    if (steps.length === 0) {
      const url = URL.createObjectURL(state.originalBlob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${baseName}_original.png`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      return;
    }

    state.isBusy = true;
    dom.btnDownload.textContent = "Exporting…";
    updateButtons();

    const form = new FormData();
    form.append("file", state.originalBlob, state.originalFilename || "original.png");
    form.append("steps", JSON.stringify(steps));
    form.append("cap_preview", "false"); // Full resolution Python/NumPy export

    try {
      const res = await fetch("/api/pipeline", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Export failed.");

      const a = document.createElement("a");
      a.href = data.image;
      a.download = `${baseName}_processed.png`;
      document.body.appendChild(a);
      a.click();
      a.remove();
    } catch (err) {
      showToast(err.message || "Error exporting image.");
    } finally {
      state.isBusy = false;
      dom.btnDownload.textContent = "Download";
      updateButtons();
    }
  }

  // =========================================================================
  // 9. Hold to Compare Original (Button + Directly on Image)
  // =========================================================================
  function startCompare(e) {
    if (!state.originalImageData) return;
    if (!state.hasActivePreview && state.pipeline.length === 0) return;
    e.preventDefault();
    state.isComparingOriginal = true;
    renderCanvas();
  }

  function endCompare() {
    if (!state.isComparingOriginal) return;
    state.isComparingOriginal = false;
    renderCanvas();
  }

  dom.btnCompare.addEventListener("pointerdown", startCompare);
  dom.canvas.addEventListener("pointerdown", startCompare);
  window.addEventListener("pointerup", endCompare);
  window.addEventListener("pointercancel", endCompare);
  dom.btnCompare.addEventListener("pointerleave", endCompare);

  // =========================================================================
  // 10. Event Wiring
  // =========================================================================
  dom.btnUpload.addEventListener("click", () => dom.fileInput.click());
  dom.btnEmptyUpload.addEventListener("click", () => dom.fileInput.click());
  dom.btnLoadSample.addEventListener("click", loadSampleImage);
  dom.fileInput.addEventListener("change", (e) => {
    if (e.target.files?.[0]) {
      loadImageFile(e.target.files[0]);
      e.target.value = "";
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dom.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dom.dropzone.classList.add("dropzone-active");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dom.dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dom.dropzone.classList.remove("dropzone-active");
    });
  });
  dom.dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) loadImageFile(file);
  });

  dom.btnUndo.addEventListener("click", undoStep);
  dom.btnReset.addEventListener("click", resetAll);
  dom.btnPipelineReset.addEventListener("click", resetAll);
  dom.btnDownload.addEventListener("click", downloadFullResolution);
  dom.btnKeepStep.addEventListener("click", keepCurrentStep);
  dom.btnApplyNoise.addEventListener("click", applyNoiseStep);

  dom.btnToggleNoise.addEventListener("click", () => {
    state.noiseOpen = !state.noiseOpen;
    dom.noiseDrawer.classList.toggle("hidden", !state.noiseOpen);
  });

  function syncNoiseUI() {
    if (state.noiseType === "salt_pepper") {
      dom.noiseLabel.textContent = "Amount";
      dom.noiseSlider.min = "1";
      dom.noiseSlider.max = "30";
      if (state.noiseIntensity > 30) state.noiseIntensity = 5;
      dom.noiseSlider.value = String(state.noiseIntensity);
      dom.noiseVal.textContent = `${state.noiseIntensity}%`;
    } else {
      dom.noiseLabel.textContent = "Sigma";
      dom.noiseSlider.min = "5";
      dom.noiseSlider.max = "80";
      if (state.noiseIntensity < 5) state.noiseIntensity = 20;
      dom.noiseSlider.value = String(state.noiseIntensity);
      dom.noiseVal.textContent = `σ=${state.noiseIntensity}`;
    }
  }

  dom.noiseTypeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      dom.noiseTypeBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.noiseType = btn.dataset.noise;
      state.noiseIntensity = state.noiseType === "salt_pepper" ? 5 : 20;
      syncNoiseUI();
    });
  });

  dom.noiseSlider.addEventListener("input", (e) => {
    state.noiseIntensity = Number(e.target.value);
    dom.noiseVal.textContent = state.noiseType === "salt_pepper" ? `${state.noiseIntensity}%` : `σ=${state.noiseIntensity}`;
  });

  // Boot
  renderFiltersSidebar();
  renderPipelineBar();
  syncNoiseUI();
  renderCanvas();
  updateButtons();
})();
