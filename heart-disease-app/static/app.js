(function () {
  const FIELD_ORDER = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal'];

  const FRIENDLY_NAMES = {
    age:'Age', sex:'Sex', cp:'Chest pain', trestbps:'Resting BP', chol:'Cholesterol',
    fbs:'Fasting sugar', restecg:'Resting ECG', thalach:'Max heart rate',
    exang:'Exercise angina', oldpeak:'ST depression', slope:'ST slope',
    ca:'Vessels colored', thal:'Thallium scan'
  };

  const LOW_PRESET  = [37, 0, 3, 120, 215, 0, 0, 170, 0, 0.0, 1, 0, 3];
  const HIGH_PRESET = [60, 1, 4, 145, 282, 0, 2, 142, 1, 2.8, 2, 2, 7];

  // ---------- color helpers ----------
  function hexToRgb(hex) {
    const v = hex.replace('#', '');
    return { r: parseInt(v.substring(0, 2), 16), g: parseInt(v.substring(2, 4), 16), b: parseInt(v.substring(4, 6), 16) };
  }
  function lerpColor(a, b, t) {
    t = Math.max(0, Math.min(1, t));
    const pa = hexToRgb(a), pb = hexToRgb(b);
    const r = Math.round(pa.r + (pb.r - pa.r) * t);
    const g = Math.round(pa.g + (pb.g - pa.g) * t);
    const bl = Math.round(pa.b + (pb.b - pa.b) * t);
    return 'rgb(' + r + ',' + g + ',' + bl + ')';
  }
  const CALM = '#3ED6A0', RISK = '#FF6B5B';

  // ---------- slider live-value display ----------
  const SLIDER_SPANS = { age: 'v-age', trestbps: 'v-trestbps', chol: 'v-chol', thalach: 'v-thalach', oldpeak: 'v-oldpeak' };
  function refreshSliderLabels() {
    Object.entries(SLIDER_SPANS).forEach(([id, spanId]) => {
      const input = document.getElementById(id);
      const span = document.getElementById(spanId);
      span.textContent = (id === 'oldpeak') ? parseFloat(input.value).toFixed(1) : input.value;
    });
  }
  Object.keys(SLIDER_SPANS).forEach(id => {
    document.getElementById(id).addEventListener('input', refreshSliderLabels);
  });

  // ---------- importance chart (fetched once from the API) ----------
  function renderImportance(importancesObj) {
    const items = Object.entries(importancesObj).map(([f, val]) => ({ name: FRIENDLY_NAMES[f] || f, val }));
    items.sort((a, b) => b.val - a.val);
    const maxVal = items[0].val;
    const list = document.getElementById('importance-list');
    list.innerHTML = '';
    items.forEach(it => {
      const row = document.createElement('div');
      row.className = 'imp-row';
      row.innerHTML = '<div class="name">' + it.name + '</div>' +
        '<div class="bar-track"><div class="bar-fill" style="width:' + (it.val / maxVal * 100).toFixed(1) + '%"></div></div>' +
        '<div class="pct">' + (it.val * 100).toFixed(1) + '%</div>';
      list.appendChild(row);
    });
  }

  // ---------- vote strip ----------
  function renderVotes(perTree) {
    const sorted = perTree.slice().sort((a, b) => a - b);
    const container = document.getElementById('votes-strip');
    container.innerHTML = '';
    const frag = document.createDocumentFragment();
    sorted.forEach(p => {
      const el = document.createElement('span');
      el.style.background = lerpColor(CALM, RISK, p);
      frag.appendChild(el);
    });
    container.appendChild(frag);
    const highCount = perTree.filter(p => p > 0.5).length;
    document.getElementById('votes-summary').textContent =
      highCount + ' of ' + perTree.length + ' trees lean toward disease';
  }

  // ---------- verdict + ring ----------
  const RING_CIRC = 352;
  function renderVerdict(proba) {
    const pctEl = document.getElementById('prob-pct');
    const ring = document.getElementById('prob-ring');
    const labelEl = document.getElementById('verdict-label');
    const descEl = document.getElementById('verdict-desc');

    pctEl.textContent = Math.round(proba * 100) + '%';
    ring.style.stroke = lerpColor(CALM, RISK, proba);
    ring.style.strokeDashoffset = String(RING_CIRC * (1 - proba));

    if (proba < 0.35) {
      labelEl.textContent = 'Low predicted likelihood';
      labelEl.style.color = CALM;
      descEl.textContent = 'The model estimates a relatively low chance of heart disease for these inputs.';
    } else if (proba < 0.65) {
      labelEl.textContent = 'Borderline / uncertain';
      labelEl.style.color = '#E8B94E';
      descEl.textContent = "These inputs sit near the model's decision boundary — it isn't confident either way.";
    } else {
      labelEl.textContent = 'Elevated predicted likelihood';
      labelEl.style.color = RISK;
      descEl.textContent = 'The model estimates a relatively high chance of heart disease for these inputs.';
    }
  }

  function showError(message) {
    document.getElementById('verdict-label').textContent = 'Could not reach the model';
    document.getElementById('verdict-label').style.color = RISK;
    document.getElementById('verdict-desc').textContent = message;
  }

  // ---------- ECG waveform ----------
  const canvas = document.getElementById('ecg-canvas');
  const ctx = canvas.getContext('2d');
  const BUFFER_LEN = 300;
  let buffer = new Array(BUFFER_LEN).fill(0);
  let currentRisk = 0.3, targetRisk = 0.3;
  let phase = 0, lastTime = null;

  function fitCanvas() {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(300, Math.floor(rect.width * dpr));
    canvas.height = Math.max(80, Math.floor(rect.height * dpr));
  }
  window.addEventListener('resize', fitCanvas);

  function gauss(x, c, w, h) { const d = (x - c) / w; return h * Math.exp(-d * d / 2); }
  function ecgWave(ph) {
    return gauss(ph, 0.15, 0.025, 8) - gauss(ph, 0.285, 0.008, 10) + gauss(ph, 0.300, 0.007, 58)
      - gauss(ph, 0.322, 0.010, 22) + gauss(ph, 0.56, 0.045, 15);
  }

  function drawECG() {
    if (!ctx) return;
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    const col = lerpColor(CALM, RISK, currentRisk);
    ctx.strokeStyle = col;
    ctx.lineWidth = Math.max(1.5, h * 0.016);
    ctx.shadowColor = col;
    ctx.shadowBlur = 8;
    ctx.beginPath();
    const midY = h * 0.55, scaleY = h * 0.30;
    for (let i = 0; i < buffer.length; i++) {
      const x = (i / (buffer.length - 1)) * w;
      const y = midY - buffer[i] * scaleY;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.shadowBlur = 0;
  }

  function animate(t) {
    if (lastTime === null) lastTime = t;
    const dt = Math.min(64, t - lastTime);
    lastTime = t;
    currentRisk += (targetRisk - currentRisk) * Math.min(1, dt / 400);
    const period = 950 - 520 * currentRisk;
    phase += dt / period;
    if (phase >= 1) phase -= Math.floor(phase);
    const jitter = 1.4 + 7 * currentRisk;
    const val = ecgWave(phase) + (Math.random() - 0.5) * jitter;
    buffer.push(val); buffer.shift();
    drawECG();
    requestAnimationFrame(animate);
  }

  // ---------- API calls ----------
  function getFormValues() {
    const obj = {};
    FIELD_ORDER.forEach(id => { obj[id] = parseFloat(document.getElementById(id).value); });
    return obj;
  }

  async function runPrediction() {
    const payload = getFormValues();
    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail ? JSON.stringify(body.detail) : ('HTTP ' + res.status));
      }
      const data = await res.json();
      renderVerdict(data.probability);
      renderVotes(data.per_tree_probabilities);
      targetRisk = data.probability;
    } catch (err) {
      showError('Is the backend running? (' + err.message + ')');
    }
  }

  function applyPreset(values) {
    FIELD_ORDER.forEach((id, i) => { document.getElementById(id).value = values[i]; });
    refreshSliderLabels();
    runPrediction();
  }

  async function loadModelInfo() {
    try {
      const res = await fetch('/api/model-info');
      if (!res.ok) throw new Error('HTTP ' + res.status);
      const data = await res.json();
      renderImportance(data.feature_importances);
      document.getElementById('conn-status').textContent = 'live · ' + data.n_trees + ' trees loaded';
    } catch (err) {
      document.getElementById('conn-status').textContent = 'backend unreachable';
      showError('Could not load model info from the API (' + err.message + '). Make sure the server is running.');
    }
  }

  // ---------- wiring ----------
  document.getElementById('predict-btn').addEventListener('click', runPrediction);
  document.getElementById('preset-low').addEventListener('click', () => applyPreset(LOW_PRESET));
  document.getElementById('preset-high').addEventListener('click', () => applyPreset(HIGH_PRESET));

  // ---------- init ----------
  fitCanvas();
  requestAnimationFrame(animate);
  loadModelInfo().then(runPrediction);
})();
