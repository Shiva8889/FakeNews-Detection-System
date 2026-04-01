"use strict";

// ──────────────────────────────────────────────
// DOM refs
// ──────────────────────────────────────────────
const tabs         = document.querySelectorAll(".tab");
const panels       = document.querySelectorAll(".tab-panel");

const newsText     = document.getElementById("newsText");
const charCount    = document.getElementById("charCount");

const pdfDropZone  = document.getElementById("pdfDropZone");
const pdfFileInput = document.getElementById("pdfFile");
const pdfPreview   = document.getElementById("pdfPreview");

const imgDropZone  = document.getElementById("imageDropZone");
const imgFileInput = document.getElementById("imageFile");
const imgPreview   = document.getElementById("imagePreview");
const imgThumbWrap = document.getElementById("imgThumbWrap");
const imgThumbnail = document.getElementById("imgThumbnail");

const csvDropZone  = document.getElementById("csvDropZone");
const csvFileInput = document.getElementById("csvFile");
const csvPreview   = document.getElementById("csvPreview");

const batchCard       = document.getElementById("batchCard");
const statTotal       = document.getElementById("statTotal");
const statReal        = document.getElementById("statReal");
const statFake        = document.getElementById("statFake");
const statAccuracy    = document.getElementById("statAccuracy");
const statAccuracyPill= document.getElementById("statAccuracyPill");
const batchtbody      = document.getElementById("batchtbody");
const exportCsvBtn    = document.getElementById("exportCsvBtn");
const batchResetBtn   = document.getElementById("batchResetBtn");

let batchData = null;  // store last batch results for export

const analyseBtn   = document.getElementById("analyseBtn");
const btnText      = analyseBtn.querySelector(".btn-text");
const btnSpinner   = analyseBtn.querySelector(".btn-spinner");

const inlineError  = document.getElementById("inlineError");

const resultCard        = document.getElementById("resultCard");
const resultVerdict     = document.getElementById("resultVerdict");
const confValue         = document.getElementById("confValue");
const confBarFill       = document.getElementById("confBarFill");
const confBarBg         = document.getElementById("confBarBg");
const extractedText     = document.getElementById("extractedText");
const textPreviewDetails= document.getElementById("textPreviewDetails");
const resetBtn          = document.getElementById("resetBtn");

const darkModeToggle    = document.getElementById("darkModeToggle");
const toggleIcon        = darkModeToggle.querySelector(".toggle-icon");

// Stats card
const statsCard    = document.getElementById("statsCard");
const accPct       = document.getElementById("accPct");
const accRingFill  = document.getElementById("accRingFill");
const metaModel    = document.getElementById("metaModel");
const metaVec      = document.getElementById("metaVec");
const metaTotal    = document.getElementById("metaTotal");
const metaSplit    = document.getElementById("metaSplit");
const metaFake     = document.getElementById("metaFake");
const metaReal     = document.getElementById("metaReal");
const reportTbody  = document.getElementById("reportTbody");
const manualDetails= document.getElementById("manualDetails");
const manualCount  = document.getElementById("manualCount");
const manualGrid   = document.getElementById("manualGrid");

// ──────────────────────────────────────────────
// State
// ──────────────────────────────────────────────
let activePanel = "text";
let selectedPdfFile   = null;
let selectedImageFile = null;
let selectedCsvFile   = null;

// ──────────────────────────────────────────────
// Dark / Light mode
// ──────────────────────────────────────────────
const prefersDark = window.matchMedia("(prefers-color-scheme: dark)");
let isLight = !prefersDark.matches;

// Load saved preference
if (localStorage.getItem("theme") === "light") isLight = true;
if (localStorage.getItem("theme") === "dark")  isLight = false;

applyTheme();

function applyTheme() {
  document.body.classList.toggle("light", isLight);
  toggleIcon.textContent = isLight ? "🌙" : "☀️";
}

darkModeToggle.addEventListener("click", () => {
  isLight = !isLight;
  localStorage.setItem("theme", isLight ? "light" : "dark");
  applyTheme();
});

// ──────────────────────────────────────────────
// Tab switching
// ──────────────────────────────────────────────
tabs.forEach(tab => {
  tab.addEventListener("click", () => switchTab(tab.dataset.panel));
  tab.addEventListener("keydown", e => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); switchTab(tab.dataset.panel); }
  });
});

function switchTab(panelId) {
  activePanel = panelId;

  tabs.forEach(t => {
    const isActive = t.dataset.panel === panelId;
    t.classList.toggle("active", isActive);
    t.setAttribute("aria-selected", isActive);
  });

  panels.forEach(p => {
    const isActive = p.id === `panel-${panelId}`;
    p.classList.toggle("active", isActive);
    p.hidden = !isActive;
  });

  hideError();
  hideResult();
}

// ──────────────────────────────────────────────
// Character counter
// ──────────────────────────────────────────────
newsText.addEventListener("input", () => {
  const len = newsText.value.length;
  charCount.textContent = `${len.toLocaleString()} character${len !== 1 ? "s" : ""}`;
});

// ──────────────────────────────────────────────
// PDF drop zone
// ──────────────────────────────────────────────
setupDropZone(pdfDropZone, pdfFileInput, ["application/pdf"], (file) => {
  selectedPdfFile = file;
  showFilePill(pdfPreview, `📄 ${file.name} (${formatBytes(file.size)})`);
});

pdfDropZone.addEventListener("click", () => pdfFileInput.click());
pdfDropZone.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") pdfFileInput.click(); });
pdfFileInput.addEventListener("change", () => {
  const file = pdfFileInput.files[0];
  if (file) {
    if (!file.type.includes("pdf") && !file.name.endsWith(".pdf")) {
      showError("Only PDF files are allowed."); return;
    }
    selectedPdfFile = file;
    showFilePill(pdfPreview, `📄 ${file.name} (${formatBytes(file.size)})`);
  }
});

// ──────────────────────────────────────────────
// Image drop zone
// ──────────────────────────────────────────────
setupDropZone(imgDropZone, imgFileInput, ["image/jpeg", "image/png", "image/jpg"], (file) => {
  selectedImageFile = file;
  showFilePill(imgPreview, `🖼️ ${file.name} (${formatBytes(file.size)})`);
  showImageThumb(file);
});

imgDropZone.addEventListener("click", () => imgFileInput.click());
imgDropZone.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") imgFileInput.click(); });
imgFileInput.addEventListener("change", () => {
  const file = imgFileInput.files[0];
  if (file) {
    if (!["image/jpeg","image/jpg","image/png"].includes(file.type)) {
      showError("Only JPG and PNG images are allowed."); return;
    }
    selectedImageFile = file;
    showFilePill(imgPreview, `🖼️ ${file.name} (${formatBytes(file.size)})`);
    showImageThumb(file);
  }
});

// ──────────────────────────────────────────────
// CSV drop zone
// ──────────────────────────────────────────────
setupDropZone(csvDropZone, csvFileInput, ["text/csv", "application/vnd.ms-excel"], (file) => {
  selectedCsvFile = file;
  showFilePill(csvPreview, `📊 ${file.name} (${formatBytes(file.size)})`);
});

csvDropZone.addEventListener("click", () => csvFileInput.click());
csvDropZone.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") csvFileInput.click(); });
csvFileInput.addEventListener("change", () => {
  const file = csvFileInput.files[0];
  if (file) {
    if (!file.name.toLowerCase().endsWith(".csv")) {
      showError("Only CSV files are allowed."); return;
    }
    selectedCsvFile = file;
    showFilePill(csvPreview, `📊 ${file.name} (${formatBytes(file.size)})`);
  }
});

// ──────────────────────────────────────────────
// Generic drop zone setup
// ──────────────────────────────────────────────
function setupDropZone(zone, input, mimeTypes, onFile) {
  zone.addEventListener("dragenter", e => { e.preventDefault(); zone.classList.add("drag-over"); });
  zone.addEventListener("dragover",  e => { e.preventDefault(); zone.classList.add("drag-over"); });
  zone.addEventListener("dragleave", e => { e.preventDefault(); zone.classList.remove("drag-over"); });
  zone.addEventListener("drop",      e => {
    e.preventDefault();
    zone.classList.remove("drag-over");
    const file = e.dataTransfer.files[0];
    if (!file) return;
    if (mimeTypes.length && !mimeTypes.includes(file.type)) {
      showError(`Invalid file type. Accepted: ${mimeTypes.join(", ")}`);
      return;
    }
    onFile(file);
  });
}

// ──────────────────────────────────────────────
// Helpers
// ──────────────────────────────────────────────
function showFilePill(el, text) {
  el.textContent = text;
  el.hidden = false;
}

function showImageThumb(file) {
  const reader = new FileReader();
  reader.onload = () => {
    imgThumbnail.src = reader.result;
    imgThumbWrap.hidden = false;
  };
  reader.readAsDataURL(file);
}

function formatBytes(bytes) {
  if (bytes < 1024)        return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

// ──────────────────────────────────────────────
// Analyse button
// ──────────────────────────────────────────────
analyseBtn.addEventListener("click", handleAnalyse);

async function handleAnalyse() {
  hideError();
  hideResult();

  // ── Validate input ────────────────────────────
  let payload = null;
  let isFile  = false;

  if (activePanel === "text") {
    const text = newsText.value.trim();
    if (!text) { showError("Please paste some news text before analysing."); return; }
    if (text.length < 20) { showError("The text is too short. Please provide at least 20 characters."); return; }
    payload = { text };

  } else if (activePanel === "pdf") {
    if (!selectedPdfFile) { showError("Please select or drop a PDF file first."); return; }
    payload = selectedPdfFile;
    isFile  = true;

  } else if (activePanel === "image") {
    if (!selectedImageFile) { showError("Please select or drop an image file first."); return; }
    payload = selectedImageFile;
    isFile  = true;

  } else if (activePanel === "csv") {
    if (!selectedCsvFile) { showError("Please select or drop a CSV file first."); return; }
    // CSV uses a dedicated batch flow
    await handleCsvBatch();
    return;
  }

  // ── Show loading state ────────────────────────
  setLoading(true);

  try {
    let response;

    if (isFile) {
      const fd = new FormData();
      fd.append("file", payload);
      response = await fetch("/predict", { method: "POST", body: fd });
    } else {
      response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    }

    if (!response.ok) {
      if (response.status === 413) {
        showError("The file is too large. Please upload something smaller (max 100MB).");
        return;
      }
      const data = await response.json().catch(() => ({}));
      showError(data.error || `Server error (${response.status}). Please try again.`);
      return;
    }

    const data = await response.json();
    renderResult(data);

  } catch (err) {
    console.error("Fetch error:", err);
    showError("Could not reach the server. Make sure the Flask app is running at http://127.0.0.1:5000/ and not port 5500.");
  } finally {
    setLoading(false);
  }
}

// ──────────────────────────────────────────────
// CSV batch flow
// ──────────────────────────────────────────────
async function handleCsvBatch() {
  setLoading(true);
  hideBatch();
  hideResult();

  try {
    const fd = new FormData();
    fd.append("file", selectedCsvFile);

    const response = await fetch("/predict-csv", { method: "POST", body: fd });

    if (!response.ok) {
      if (response.status === 413) {
        showError("The CSV file is too large. Please upload something smaller (max 100MB).");
        return;
      }
      const data = await response.json().catch(() => ({}));
      showError(data.error || `Server error (${response.status}).`);
      return;
    }

    const data = await response.json();
    renderBatch(data);

  } catch (err) {
    console.error("CSV fetch error:", err);
    showError("Could not reach the server. Make sure the Flask app is running at http://127.0.0.1:5000/ and not port 5500.");
  } finally {
    setLoading(false);
  }
}

// ──────────────────────────────────────────────
// Render batch results
// ──────────────────────────────────────────────
function renderBatch(data) {
  batchData = data;  // save for export

  // Summary pills
  statTotal.textContent = data.total ?? 0;
  statReal.textContent  = data.real_count ?? 0;
  statFake.textContent  = data.fake_count ?? 0;

  if (data.accuracy !== null && data.accuracy !== undefined) {
    statAccuracy.textContent = `${Math.round(data.accuracy * 100)}%`;
    statAccuracyPill.hidden  = false;
  } else {
    statAccuracyPill.hidden = true;
  }

  // Fill table
  batchtbody.innerHTML = "";
  (data.rows || []).forEach(row => {
    const cls  = row.prediction === "Real" ? "real" : row.prediction === "Fake" ? "fake" : "error";
    const emoji = cls === "real" ? "✅" : cls === "fake" ? "❌" : "⚠️";
    const pct   = Math.round((row.confidence ?? 0) * 100);

    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>${row.index}</td>
      <td><div class="batch-snippet" title="${escHtml(row.snippet)}">${escHtml(row.snippet)}</div></td>
      <td><span class="pred-badge ${cls}">${emoji} ${row.prediction}</span></td>
      <td>
        <div class="mini-conf">
          <div class="mini-conf-bar"><div class="mini-conf-fill ${cls}" style="width:${pct}%"></div></div>
          <span class="mini-conf-pct">${pct}%</span>
        </div>
      </td>
    `;
    batchtbody.appendChild(tr);
  });

  batchCard.hidden = false;
  batchCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function escHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ── Export to CSV ──────────────────────────────
exportCsvBtn.addEventListener("click", () => {
  if (!batchData || !batchData.rows) return;

  const lines = ["#,Snippet,Prediction,Confidence"];
  batchData.rows.forEach(r => {
    const snippet = `"${r.snippet.replace(/"/g, '""')}"`;
    lines.push(`${r.index},${snippet},${r.prediction},${Math.round(r.confidence * 100)}%`);
  });

  const blob = new Blob([lines.join("\n")], { type: "text/csv" });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement("a");
  a.href     = url;
  a.download = "fake_news_predictions.csv";
  a.click();
  URL.revokeObjectURL(url);
});

batchResetBtn.addEventListener("click", resetAll);

// ──────────────────────────────────────────────
// Render single result
// ──────────────────────────────────────────────
function renderResult(data) {
  const isReal       = data.prediction === "Real";
  const confidence   = Math.round((data.confidence ?? 0) * 100);
  const label        = isReal ? "Real" : "Fake";
  const emoji        = isReal ? "✅" : "❌";
  const cssClass     = isReal ? "real" : "fake";

  // Verdict pill
  resultVerdict.textContent = `${emoji}  ${label} News`;
  resultVerdict.className   = `result-verdict ${cssClass}`;

  // Confidence bar
  confValue.textContent     = `${confidence}%`;
  confBarFill.className     = `confidence-bar-fill ${cssClass}`;
  confBarBg.setAttribute("aria-valuenow", confidence);

  // Animate bar (must run after display)
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      confBarFill.style.width = `${confidence}%`;
    });
  });

  // Extracted text preview
  if (data.extracted_text && data.extracted_text.trim()) {
    extractedText.textContent   = data.extracted_text.trim();
    textPreviewDetails.hidden   = false;
  } else {
    textPreviewDetails.hidden   = true;
  }

  resultCard.hidden = false;
  resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// ──────────────────────────────────────────────
// Reset
// ──────────────────────────────────────────────
resetBtn.addEventListener("click", resetAll);

function resetAll() {
  hideResult();
  hideBatch();
  hideError();
  newsText.value            = "";
  charCount.textContent     = "0 characters";
  selectedPdfFile           = null;
  selectedImageFile         = null;
  selectedCsvFile           = null;
  batchData                 = null;
  pdfPreview.hidden         = true;
  imgPreview.hidden         = true;
  imgThumbWrap.hidden       = true;
  csvPreview.hidden         = true;
  imgThumbnail.src          = "";
  pdfFileInput.value        = "";
  imgFileInput.value        = "";
  csvFileInput.value        = "";
  switchTab("text");
  window.scrollTo({ top: 0, behavior: "smooth" });
}

// ──────────────────────────────────────────────
// UI utilities
// ──────────────────────────────────────────────
function setLoading(on) {
  analyseBtn.disabled  = on;
  btnText.hidden       = on;
  btnSpinner.hidden    = !on;
}

function showError(msg) {
  inlineError.textContent = msg;
  inlineError.hidden      = false;
}

function hideError() {
  inlineError.hidden = true;
  inlineError.textContent = "";
}

function hideResult() {
  resultCard.hidden         = true;
  confBarFill.style.width   = "0%";
  textPreviewDetails.hidden = true;
}

function hideBatch() {
  batchCard.hidden   = true;
  batchtbody.innerHTML = "";
}

// ──────────────────────────────────────────────
// Health-check + Model Stats on page load
// ──────────────────────────────────────────────
window.addEventListener("DOMContentLoaded", async () => {
  // 1. Health check
  try {
    const r = await fetch("/health");
    const d = await r.json();
    if (!d.model_loaded) {
      showError(
        "ML model not loaded. Please run train_model.py first, then restart the server."
      );
      return;  // no stats to load either
    }
  } catch {
    // Server might not be up yet; ignore silently
    return;
  }

  // 2. Load model stats
  loadModelStats();
});

async function loadModelStats() {
  try {
    const r = await fetch("/model-stats");
    if (!r.ok) return;
    const d = await r.json();
    if (d.error) return;

    renderModelStats(d);
  } catch {
    // stats not critical — fail silently
  }
}

function renderModelStats(d) {
  // ── Accuracy ring ─────────────────────────────
  const acc = d.accuracy ?? 0;               // e.g. 99.32
  accPct.textContent = `${acc.toFixed(2)}%`;

  // SVG ring: circumference = 2πr = 2π×24 ≈ 150.80
  const circ  = 150.80;
  const offset = circ - (acc / 100) * circ;
  // Animate after paint
  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      accRingFill.style.strokeDashoffset = offset;
    });
  });

  // ── Meta info ────────────────────────────────
  metaModel.textContent = d.model     ?? "—";
  metaVec.textContent   = d.vectorizer ?? "—";
  metaTotal.textContent = (d.total_samples ?? 0).toLocaleString();
  metaSplit.textContent = `${(d.train_samples ?? 0).toLocaleString()} / ${(d.test_samples ?? 0).toLocaleString()}`;
  metaFake.textContent  = (d.fake_samples ?? 0).toLocaleString();
  metaReal.textContent  = (d.real_samples ?? 0).toLocaleString();

  // ── Classification report ─────────────────────
  reportTbody.innerHTML = "";
  (d.per_class ?? []).forEach(row => {
    const cls = row.label === "Fake" ? "fake" : "real";
    const tr  = document.createElement("tr");
    tr.innerHTML = `
      <td><span class="pred-badge ${cls}">${row.label === "Fake" ? "❌" : "✅"} ${row.label}</span></td>
      <td><strong>${(row.precision * 100).toFixed(1)}%</strong></td>
      <td><strong>${(row.recall    * 100).toFixed(1)}%</strong></td>
      <td><strong>${(row.f1        * 100).toFixed(1)}%</strong></td>
      <td>${(row.support ?? 0).toLocaleString()}</td>
    `;
    reportTbody.appendChild(tr);
  });

  // ── Manual predictions grid ───────────────────
  const preds = d.manual_predictions ?? [];
  if (preds.length) {
    manualCount.textContent  = preds.length;
    manualGrid.innerHTML     = "";
    preds.forEach(p => {
      const cls  = p.prediction === "Real" ? "real" : "fake";
      const emoji = cls === "real" ? "✅" : "❌";
      const chip = document.createElement("div");
      chip.className = `manual-chip ${cls}`;
      chip.textContent = `${emoji} Sample ${p.index}: ${p.prediction}`;
      manualGrid.appendChild(chip);
    });
    manualDetails.hidden = false;
  }

  // Show the card with animation
  statsCard.hidden = false;
}

