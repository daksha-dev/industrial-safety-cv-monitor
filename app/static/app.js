/**
 * Industrial Safety CV Monitor - Frontend Logic
 * Handles image upload, drag-and-drop, detection API calls, and UI updates.
 */

(function () {
  'use strict';

  // ── DOM References ──
  const uploadArea = document.getElementById('uploadArea');
  const fileInput = document.getElementById('fileInput');
  const uploadPlaceholder = document.getElementById('uploadPlaceholder');
  const previewImage = document.getElementById('previewImage');
  const analyzeBtn = document.getElementById('analyzeBtn');
  const btnText = analyzeBtn.querySelector('.btn-text');
  const btnSpinner = analyzeBtn.querySelector('.btn-spinner');
  const errorMsg = document.getElementById('errorMsg');
  const loadingSection = document.getElementById('loadingSection');
  const resultsSection = document.getElementById('resultsSection');
  const originalImg = document.getElementById('originalImg');
  const annotatedImg = document.getElementById('annotatedImg');
  const summaryRow = document.getElementById('summaryRow');
  const alertsList = document.getElementById('alertsList');
  const recentAlertsList = document.getElementById('recentAlertsList');

  let selectedFile = null;

  // ── File Selection ──
  uploadArea.addEventListener('click', () => fileInput.click());

  fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) handleFile(file);
  });

  // Drag and drop
  uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
  });
  uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('dragover');
  });
  uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
      handleFile(file);
    }
  });

  function handleFile(file) {
    if (!file.type.startsWith('image/')) {
      showError('Please select an image file (JPEG, PNG, or WebP).');
      return;
    }
    selectedFile = file;
    errorMsg.textContent = '';

    const reader = new FileReader();
    reader.onload = (e) => {
      previewImage.src = e.target.result;
      previewImage.style.display = 'block';
      uploadPlaceholder.style.display = 'none';
    };
    reader.readAsDataURL(file);

    analyzeBtn.disabled = false;
  }

  // ── Analyze Button ──
  analyzeBtn.addEventListener('click', runDetection);

  async function runDetection() {
    if (!selectedFile) return;

    // Show loading state
    analyzeBtn.disabled = true;
    btnText.textContent = 'Analyzing...';
    btnSpinner.style.display = 'inline-block';
    loadingSection.style.display = 'block';
    resultsSection.style.display = 'none';
    errorMsg.textContent = '';

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const response = await fetch('/detect/image', {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || 'Detection failed');
      }

      renderResults(data);
      fetchRecentAlerts();
    } catch (err) {
      showError(err.message || 'An unexpected error occurred.');
      loadingSection.style.display = 'none';
    } finally {
      btnText.textContent = 'Analyze for Safety Violations';
      btnSpinner.style.display = 'none';
      analyzeBtn.disabled = false;
      loadingSection.style.display = 'none';
    }
  }

  // ── Render Results ──
  function renderResults(data) {
    resultsSection.style.display = 'block';
    resultsSection.scrollIntoView({ behavior: 'smooth' });

    // Images
    if (data.original_image_url) {
      originalImg.src = data.original_image_url + '?t=' + Date.now();
    }
    if (data.annotated_image_url) {
      annotatedImg.src = data.annotated_image_url + '?t=' + Date.now();
    }

    // Summary cards
    const riskClass = data.summary.risk_level
      ? 'risk-' + data.summary.risk_level.toLowerCase()
      : 'risk-low';
    summaryRow.innerHTML = `
      <div class="summary-card">
        <div class="value objects">${data.summary.total_objects}</div>
        <div class="label">Objects Detected</div>
      </div>
      <div class="summary-card">
        <div class="value violations">${data.summary.total_violations}</div>
        <div class="label">Violations</div>
      </div>
      <div class="summary-card">
        <div class="value ${riskClass}">${data.summary.risk_level}</div>
        <div class="label">Risk Level</div>
      </div>
    `;

    // Alerts
    if (data.violations && data.violations.length > 0) {
      alertsList.innerHTML = data.violations
        .map(
          (v) => `
        <div class="alert-card severity-${v.severity.toLowerCase()}">
          <div class="alert-info">
            <div class="alert-type">${formatType(v.type)}</div>
            <div class="alert-desc">${v.description}</div>
          </div>
          <div class="alert-meta">
            <span class="badge badge-${v.severity.toLowerCase()}">${v.severity}</span>
            <div style="color:var(--text-muted);font-size:11px;margin-top:4px;">
              ${(v.confidence * 100).toFixed(0)}% confidence
            </div>
          </div>
        </div>
      `
        )
        .join('');
    } else {
      alertsList.innerHTML = '<p class="muted">&#x2705; No violations detected. Worksite appears safe.</p>';
    }
  }

  // ── Recent Alerts ──
  async function fetchRecentAlerts() {
    try {
      const resp = await fetch('/alerts?limit=20');
      const data = await resp.json();
      if (data.alerts && data.alerts.length > 0) {
        recentAlertsList.innerHTML = data.alerts
          .slice(-8)
          .reverse()
          .map(
            (a) => `
          <div class="alert-card severity-${a.severity.toLowerCase()}">
            <div class="alert-info">
              <div class="alert-type">${formatType(a.violation_type)}</div>
              <div class="alert-desc">${a.description} &mdash; ${formatTime(a.timestamp)}</div>
            </div>
            <div class="alert-meta">
              <span class="badge badge-${a.severity.toLowerCase()}">${a.severity}</span>
            </div>
          </div>
        `
          )
          .join('');
      }
    } catch {
      // Silently fail — recent alerts are non-critical
    }
  }

  // ── Helpers ──
  function showError(msg) {
    errorMsg.textContent = msg;
  }

  function formatType(type) {
    return type.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
  }

  function formatTime(iso) {
    try {
      return new Date(iso).toLocaleTimeString();
    } catch {
      return iso;
    }
  }

  // Initial fetch
  fetchRecentAlerts();
})();
