/* ============================================================
   Perovskite Detector Digital Twin — Application Logic
   ============================================================ */

const API = '';  // same origin

/* ---------- helpers ---------- */
function sci(v, d = 3) {
  if (v == null || isNaN(v)) return '—';
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 0.01 && a < 1e4) return v.toPrecision(d);
  return v.toExponential(d - 1);
}

async function post(url, body = {}) {
  const r = await fetch(API + url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`${r.status}: ${await r.text()}`);
  return r.json();
}

async function get(url) {
  const r = await fetch(API + url);
  if (!r.ok) throw new Error(`${r.status}: ${await r.text()}`);
  return r.json();
}

function setLoading(btnId, loading) {
  const btn = document.getElementById(btnId);
  if (!btn) return;
  if (loading) {
    btn._origText = btn.innerHTML;
    btn.innerHTML = '<span class="spinner"></span> Running…';
    btn.disabled = true;
  } else {
    btn.innerHTML = btn._origText || btn.innerHTML;
    btn.disabled = false;
  }
}

/* ---------- tab navigation ---------- */
document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('panel-' + btn.dataset.tab).classList.add('active');
  });
});

/* ---------- source mode toggle ---------- */
let sourceMode = 'mono';
function setSourceMode(mode) {
  sourceMode = mode;
  document.querySelectorAll('[data-src-mode]').forEach(b => {
    b.classList.toggle('active', b.dataset.srcMode === mode);
  });
}

/* ---------- coupling toggle ---------- */
let scopeCoupling = 'DC';
function setCoupling(c) {
  scopeCoupling = c;
  document.querySelectorAll('[data-coupling]').forEach(b => {
    b.classList.toggle('active', b.dataset.coupling === c);
  });
}

/* ============================================================
   Chart instances (lazy-created)
   ============================================================ */
const charts = {};

const chartColors = {
  cyan: 'rgba(34,211,238,1)',
  violet: 'rgba(139,92,246,1)',
  green: 'rgba(52,211,153,1)',
  amber: 'rgba(251,191,36,1)',
  rose: 'rgba(251,113,133,1)',
  cyanFill: 'rgba(34,211,238,0.08)',
  violetFill: 'rgba(139,92,246,0.08)',
  greenFill: 'rgba(52,211,153,0.08)',
};

const defaultOptions = {
  responsive: true,
  maintainAspectRatio: false,
  animation: { duration: 500 },
  plugins: {
    legend: {
      display: true,
      labels: { color: '#94a3b8', font: { family: 'Inter', size: 11 }, boxWidth: 12 },
    },
    tooltip: {
      backgroundColor: 'rgba(15,23,42,0.9)',
      titleColor: '#f1f5f9',
      bodyColor: '#94a3b8',
      borderColor: 'rgba(99,102,241,0.3)',
      borderWidth: 1,
      titleFont: { family: 'Inter', size: 12 },
      bodyFont: { family: 'JetBrains Mono', size: 11 },
    },
  },
  scales: {
    x: {
      type: 'linear',
      grid: { color: 'rgba(99,102,241,0.08)' },
      ticks: { color: '#64748b', font: { family: 'JetBrains Mono', size: 10 } },
      title: { display: true, color: '#94a3b8', font: { family: 'Inter', size: 12 } },
    },
    y: {
      type: 'linear',
      grid: { color: 'rgba(99,102,241,0.08)' },
      ticks: { color: '#64748b', font: { family: 'JetBrains Mono', size: 10 } },
      title: { display: true, color: '#94a3b8', font: { family: 'Inter', size: 12 } },
    },
  },
};

function getChart(canvasId, xLabel, yLabel, extraOpts = {}) {
  if (charts[canvasId]) {
    charts[canvasId].destroy();
  }
  const ctx = document.getElementById(canvasId).getContext('2d');
  const opts = JSON.parse(JSON.stringify(defaultOptions));
  opts.scales.x.title.text = xLabel;
  opts.scales.y.title.text = yLabel;
  // Deep-merge extraOpts so scales aren't clobbered
  if (extraOpts.scales) {
    for (const axis of Object.keys(extraOpts.scales)) {
      opts.scales[axis] = { ...opts.scales[axis], ...extraOpts.scales[axis] };
    }
    const { scales, ...rest } = extraOpts;
    Object.assign(opts, rest);
  } else {
    Object.assign(opts, extraOpts);
  }
  const chart = new Chart(ctx, { type: 'scatter', data: { datasets: [] }, options: opts });
  charts[canvasId] = chart;
  return chart;
}

function plotLine(chart, xData, yData, label, color, fillColor) {
  chart.data.datasets.push({
    label,
    data: xData.map((x, i) => ({ x, y: yData[i] })),
    borderColor: color,
    backgroundColor: fillColor || 'transparent',
    fill: !!fillColor,
    borderWidth: 1.8,
    pointRadius: 0,
    pointHitRadius: 6,
    tension: 0.2,
    showLine: true,
  });
  chart.update();
}

/* ============================================================
   DETECTOR & SOURCE
   ============================================================ */
async function applyDetector() {
  const btn = document.getElementById('btnApplyDetector');
  btn.innerHTML = '<span class="spinner"></span> Applying…';
  btn.disabled = true;
  try {
    const cfg = {
      material: { preset: document.getElementById('detMaterial').value },
      thickness_cm: parseFloat(document.getElementById('detThickness').value),
      area_cm2: parseFloat(document.getElementById('detArea').value),
      bias_voltage: parseFloat(document.getElementById('detBias').value),
      temperature_K: parseFloat(document.getElementById('detTemp').value),
    };
    const res = await post('/detector/configure', cfg);
    updateFOM(res);
    log('Detector configured: ' + cfg.material.preset);
  } catch (e) { alert('Error: ' + e.message); }
  btn.innerHTML = 'Apply Configuration';
  btn.disabled = false;
}

async function applySource() {
  try {
    const cfg = {
      kvp: parseFloat(document.getElementById('srcKvp').value),
      target: document.getElementById('srcTarget').value,
      filtration: { Al: parseFloat(document.getElementById('srcAlFilter').value) },
      monoenergetic: sourceMode === 'mono',
      distance_cm: parseFloat(document.getElementById('srcDistance').value),
    };
    await post('/source/configure', cfg);
    log('Source configured: ' + cfg.kvp + ' kVp, ' + cfg.target);
  } catch (e) { alert('Error: ' + e.message); }
}

function updateFOM(data) {
  const el = id => document.getElementById(id);
  el('fom-cce').textContent = sci(data.CCE);
  el('fom-sensitivity').textContent = sci(data.sensitivity_uC_per_Gy_cm2);
  el('fom-dark').textContent = sci(data.dark_current_A);
  el('fom-ned').textContent = sci(data.NED_Gy);
  el('fom-mutau-e').textContent = sci(data.mu_tau_e_cm2_per_V);
  el('fom-mutau-h').textContent = sci(data.mu_tau_h_cm2_per_V);
}

/* ============================================================
   SMU
   ============================================================ */
async function applySmuConfig() {
  const cfg = {
    compliance_A: parseFloat(document.getElementById('smuCompliance').value),
    nplc: parseFloat(document.getElementById('smuNplc').value),
  };
  await post('/smu/configure', cfg);
  log('SMU config applied');
}

async function runIvSweep() {
  setLoading('btnSweep', true);
  try {
    const body = {
      start_V: parseFloat(document.getElementById('ivStart').value),
      stop_V: parseFloat(document.getElementById('ivStop').value),
      n_points: parseInt(document.getElementById('ivPoints').value),
      dose_rate_Gy_per_s: parseFloat(document.getElementById('ivDoseRate').value),
      energy_keV: parseFloat(document.getElementById('ivEnergy').value),
      double_sweep: document.getElementById('ivDouble').checked,
    };
    const res = await post('/smu/sweep', body);

    const chart = getChart('chartIV', 'Voltage (V)', 'Current (A)');
    const color = body.dose_rate_Gy_per_s > 0 ? chartColors.amber : chartColors.cyan;
    const fill = body.dose_rate_Gy_per_s > 0 ? chartColors.cyanFill : chartColors.cyanFill;
    plotLine(chart, res.voltage_V, res.current_A,
      res.sweep_type === 'dark' ? 'Dark IV' : 'Light IV', color, fill);

    const badge = document.getElementById('smuSweepBadge');
    badge.textContent = res.sweep_type + ' · ' + res.n_points + ' pts';
    badge.style.display = '';
    log('IV sweep done: ' + res.sweep_type + ', ' + res.n_points + ' pts');
  } catch (e) { alert('IV Sweep error: ' + e.message); }
  setLoading('btnSweep', false);
}

async function runDarkLightCompare() {
  setLoading('btnCompare', true);
  try {
    const base = {
      start_V: parseFloat(document.getElementById('ivStart').value),
      stop_V: parseFloat(document.getElementById('ivStop').value),
      n_points: parseInt(document.getElementById('ivPoints').value),
      energy_keV: parseFloat(document.getElementById('ivEnergy').value),
      double_sweep: document.getElementById('ivDouble').checked,
    };
    const lightDose = parseFloat(document.getElementById('ivCompareDose').value);

    // Run dark sweep
    const dark = await post('/smu/sweep', { ...base, dose_rate_Gy_per_s: 0 });

    // Run light sweep
    const light = await post('/smu/sweep', { ...base, dose_rate_Gy_per_s: lightDose });

    // Plot both on same chart
    const chart = getChart('chartIV', 'Voltage (V)', 'Current (A)');
    plotLine(chart, dark.voltage_V, dark.current_A,
      'Dark IV', chartColors.cyan, chartColors.cyanFill);
    plotLine(chart, light.voltage_V, light.current_A,
      'Light IV (' + sci(lightDose) + ' Gy/s)', chartColors.amber, 'transparent');

    const badge = document.getElementById('smuSweepBadge');
    badge.textContent = 'compare · ' + dark.n_points + ' pts';
    badge.style.display = '';
    log('Dark + Light compare done: ΔI = ' +
      sci(Math.max(...light.current_A) - Math.max(...dark.current_A)) + ' A photocurrent');
  } catch (e) { alert('Compare error: ' + e.message); }
  setLoading('btnCompare', false);
}

async function runBiasMeasure() {
  try {
    const body = {
      voltage: parseFloat(document.getElementById('biasV').value),
      duration_s: parseFloat(document.getElementById('biasDuration').value),
      sample_interval_s: parseFloat(document.getElementById('biasInterval').value),
      dose_rate_Gy_per_s: parseFloat(document.getElementById('biasDoseRate').value),
      energy_keV: 50,
    };
    const res = await post('/smu/bias', body);

    const chart = getChart('chartBias', 'Time (s)', 'Current (A)');
    plotLine(chart, res.time_s, res.current_A,
      'I @ ' + body.voltage + ' V', chartColors.green, chartColors.greenFill);
    log('Bias measurement done: ' + body.voltage + ' V, ' + body.duration_s + ' s');
  } catch (e) { alert('Bias error: ' + e.message); }
}

/* ============================================================
   OSCILLOSCOPE
   ============================================================ */
let scopeYMode = 'current'; // 'current' or 'voltage'

function setScopeYMode(mode) {
  scopeYMode = mode;
  document.querySelectorAll('[data-ymode]').forEach(b => b.classList.toggle('active', b.dataset.ymode === mode));
}

/** Plot scope trace with the chosen y-axis (current or voltage). */
function scopePlot(res, label, color, fill) {
  const isVoltage = scopeYMode === 'voltage' && res.voltage_V;
  const yData = isVoltage ? res.voltage_V : res.current_A;
  const yLabel = isVoltage ? 'Voltage (V)' : 'Current (A)';
  const chart = getChart('chartScope', 'Time (s)', yLabel);
  plotLine(chart, res.time_s, yData, label, color, fill || 'transparent');
}

async function applyScopeConfig() {
  const cfg = {
    sample_rate_Hz: parseFloat(document.getElementById('scopeRate').value),
    record_length: parseInt(document.getElementById('scopeRecLen').value),
    bandwidth_Hz: parseFloat(document.getElementById('scopeBw').value),
    coupling: scopeCoupling,
    tia_gain_V_per_A: parseFloat(document.getElementById('scopeTiaGain').value),
  };
  await post('/scope/configure', cfg);
  log('Scope config applied (TIA gain: ' + sci(cfg.tia_gain_V_per_A) + ' V/A)');
}

async function capturePulse() {
  try {
    const body = {
      dose_rate_Gy_per_s: parseFloat(document.getElementById('pulseDose').value),
      pulse_duration_s: parseFloat(document.getElementById('pulseWidth').value),
      pre_trigger_fraction: 0.1,
    };
    const res = await post('/scope/pulse', body);
    scopePlot(res, 'Pulse Response', chartColors.cyan, chartColors.cyanFill);

    const badge = document.getElementById('scopeBadge');
    badge.textContent = sci(res.duration_s) + ' s · ' + res.coupling;
    badge.style.display = '';
    log('Pulse captured: ' + res.time_s.length + ' samples');
  } catch (e) { alert('Pulse error: ' + e.message); }
}

async function captureStep() {
  try {
    const body = {
      dose_rate_Gy_per_s: parseFloat(document.getElementById('stepDose').value),
      duration_s: parseFloat(document.getElementById('stepDuration').value),
    };
    const res = await post('/scope/capture', body);
    scopePlot(res, 'Step Response', chartColors.violet, chartColors.violetFill);
    log('Step response captured');
  } catch (e) { alert('Step error: ' + e.message); }
}

async function captureDark() {
  try {
    const res = await post('/scope/dark');
    scopePlot(res, 'Dark Noise', chartColors.rose);
    log('Dark trace captured');
  } catch (e) { alert('Dark error: ' + e.message); }
}

async function captureAveraged() {
  setLoading('btnAvg', true);
  try {
    const body = {
      dose_rate_Gy_per_s: parseFloat(document.getElementById('avgDose').value),
      pulse_duration_s: parseFloat(document.getElementById('avgPulseWidth').value),
      n_averages: parseInt(document.getElementById('avgCount').value),
    };
    const res = await post('/scope/averaged', body);
    scopePlot(res, 'Averaged (' + body.n_averages + '×)', chartColors.green);
    const badge = document.getElementById('scopeBadge');
    badge.textContent = body.n_averages + ' avg · √N = ' + Math.sqrt(body.n_averages).toFixed(1) + '×';
    badge.style.display = '';
    log('Averaged capture: ' + body.n_averages + ' averages, noise reduced by ' +
      Math.sqrt(body.n_averages).toFixed(1) + '×');
  } catch (e) { alert('Averaged error: ' + e.message); }
  setLoading('btnAvg', false);
}

async function captureMultiPulse() {
  setLoading('btnMultiPulse', true);
  try {
    const body = {
      dose_rate_Gy_per_s: parseFloat(document.getElementById('mpDose').value),
      pulse_duration_s: parseFloat(document.getElementById('mpPulseWidth').value),
      n_pulses: parseInt(document.getElementById('mpCount').value),
      repetition_rate_Hz: parseFloat(document.getElementById('mpRepRate').value),
    };
    const res = await post('/scope/multi-pulse', body);
    scopePlot(res, body.n_pulses + ' pulses @ ' + body.repetition_rate_Hz + ' Hz', chartColors.amber);
    const badge = document.getElementById('scopeBadge');
    badge.textContent = body.n_pulses + ' pulses · ' + res.time_s.length + ' pts';
    badge.style.display = '';
    log('Multi-pulse train: ' + body.n_pulses + ' pulses at ' +
      body.repetition_rate_Hz + ' Hz, duration ' + sci(res.duration_s) + ' s');
  } catch (e) { alert('Multi-pulse error: ' + e.message); }
  setLoading('btnMultiPulse', false);
}

function downloadScopeCSV() {
  window.open('/scope/csv', '_blank');
}

function downloadIvCSV() {
  window.open('/smu/iv-csv', '_blank');
}

function downloadBiasCSV() {
  window.open('/smu/bias-csv', '_blank');
}

/* ============================================================
   NOISE
   ============================================================ */
async function runNoiseSpectrum() {
  try {
    const body = {
      f_start: parseFloat(document.getElementById('noiseStart').value),
      f_stop: parseFloat(document.getElementById('noiseStop').value),
      n_points: parseInt(document.getElementById('noisePoints').value),
      signal_current: 0,
    };
    const res = await post('/noise/spectrum', body);

    const chart = getChart('chartNoise', 'Frequency (Hz)', 'S_I (A²/Hz)', {
      scales: {
        x: {
          type: 'logarithmic',
          grid: { color: 'rgba(99,102,241,0.08)' },
          ticks: { color: '#64748b', font: { family: 'JetBrains Mono', size: 10 } },
          title: { display: true, text: 'Frequency (Hz)', color: '#94a3b8', font: { family: 'Inter', size: 12 } },
        },
        y: {
          type: 'logarithmic',
          grid: { color: 'rgba(99,102,241,0.08)' },
          ticks: { color: '#64748b', font: { family: 'JetBrains Mono', size: 10 } },
          title: { display: true, text: 'S_I (A²/Hz)', color: '#94a3b8', font: { family: 'Inter', size: 12 } },
        },
      },
    });
    plotLine(chart, res.frequency_Hz, res.noise_spectral_density_A2_per_Hz,
      'Noise PSD', chartColors.amber, chartColors.cyanFill);
    log('Noise spectrum computed');
  } catch (e) { alert('Noise error: ' + e.message); }
}

/* ============================================================
   EXPERIMENTS
   ============================================================ */
async function runExpDarkIV() {
  try {
    log('Running Dark IV experiment…');
    const res = await post('/experiment/dark-iv');
    const chart = getChart('chartExp', 'Voltage (V)', 'Current (A)');
    plotLine(chart, res.data.voltage_V, res.data.current_A,
      'Dark IV', chartColors.cyan, chartColors.cyanFill);
    log('Dark IV done — I_dark = ' + sci(res.figures_of_merit.dark_current_at_bias_A) + ' A');
  } catch (e) { alert('Experiment error: ' + e.message); }
}

async function runExpLightIV() {
  try {
    log('Running Light IV experiment…');
    const res = await post('/experiment/light-iv');
    const chart = getChart('chartExp', 'Voltage (V)', 'Current (A)');
    plotLine(chart, res.data.voltage_V, res.data.current_A,
      'Light IV', chartColors.amber, chartColors.cyanFill);
    log('Light IV done — sensitivity = ' + sci(res.figures_of_merit.sensitivity_uC_per_Gy_cm2) + ' µC/(Gy·cm²)');
  } catch (e) { alert('Experiment error: ' + e.message); }
}

async function runFullCharacterization() {
  try {
    log('Running full characterization suite…');
    const res = await post('/experiment/full-characterization');
    res.experiments.forEach(exp => {
      log('  ✓ ' + exp.name + ': ' + JSON.stringify(exp.figures_of_merit));
    });
    log('Full characterization completed (' + res.experiments.length + ' experiments)');
  } catch (e) { alert('Experiment error: ' + e.message); }
}

/* ============================================================
   CHARACTERIZATION (v1.1)
   ============================================================ */
async function runCharacterization() {
  try {
    setLoading('btnRunChar', true);
    const energy = parseFloat(document.getElementById('charEnergy').value);
    const bw = parseFloat(document.getElementById('charBandwidth').value);

    const res = await post('/characterization/run?energy_keV=' + energy + '&bandwidth_Hz=' + bw);

    // --- Chart 1: Signal vs Dose Rate (log-log) ---
    const ch1 = getChart('chartSignalDose', 'Dose Rate (Gy/s)', 'J_photo (A/cm²)', {
      scales: {
        x: { type: 'logarithmic', title: { display: true, text: 'Dose Rate (Gy/s)' } },
        y: { type: 'logarithmic', title: { display: true, text: 'J_photo (A/cm²)' } },
      }
    });
    // Filter out zeros for log scale
    const validIdx = res.signal_vs_dose.photocurrent_densities.map((v, i) => v > 0 ? i : -1).filter(i => i >= 0);
    const doseFiltered = validIdx.map(i => res.signal_vs_dose.dose_rates[i]);
    const jFiltered = validIdx.map(i => res.signal_vs_dose.photocurrent_densities[i]);
    plotLine(ch1, doseFiltered, jFiltered,
      'Photocurrent Density', chartColors.cyan, chartColors.cyanFill);

    // --- Chart 2: NED vs Energy ---
    const ch2 = getChart('chartNedEnergy', 'Energy (keV)', 'NED (µGy)', {
      scales: {
        x: { type: 'linear', title: { display: true, text: 'Energy (keV)' } },
        y: { type: 'logarithmic', title: { display: true, text: 'NED (µGy)' } },
      }
    });
    plotLine(ch2, res.ned_vs_energy.energies_keV, res.ned_vs_energy.ned_uGy,
      'NED', chartColors.amber, 'rgba(251,191,36,0.08)');

    // --- Chart 3: DQE vs Dose (log-x, linear-y) ---
    const ch3 = getChart('chartDqeDose', 'Dose (Gy)', 'DQE', {
      scales: {
        x: { type: 'logarithmic', title: { display: true, text: 'Dose (Gy)' } },
        y: {
          type: 'linear', min: 0, max: Math.min(1.0, res.dqe_vs_dose.DE * 1.3),
          title: { display: true, text: 'DQE' }
        },
      }
    });
    plotLine(ch3, res.dqe_vs_dose.doses_Gy, res.dqe_vs_dose.dqe,
      'DQE(D)', chartColors.green, chartColors.greenFill);
    // Add DE asymptote as horizontal reference
    ch3.data.datasets.push({
      label: 'DE = ' + res.dqe_vs_dose.DE.toFixed(4),
      data: res.dqe_vs_dose.doses_Gy.map(() => res.dqe_vs_dose.DE),
      borderColor: 'rgba(251,113,133,0.5)',
      borderDash: [6, 4],
      pointRadius: 0,
      fill: false,
    });
    ch3.update();

    // --- Chart 4: DQE vs Energy ---
    const ch4 = getChart('chartDqeEnergy', 'Energy (keV)', 'DQE', {
      scales: {
        x: { type: 'linear', title: { display: true, text: 'Energy (keV)' } },
        y: { type: 'linear', min: 0, title: { display: true, text: 'DQE' } },
      }
    });
    plotLine(ch4, res.dqe_vs_energy.energies_keV, res.dqe_vs_energy.dqe,
      'DQE @ ' + sci(res.dqe_vs_energy.dose_Gy) + ' Gy',
      chartColors.violet, chartColors.violetFill);
    // Also plot DE(E) for reference
    ch4.data.datasets.push({
      label: 'DE(E)',
      data: res.dqe_vs_energy.DE_values,
      borderColor: 'rgba(251,113,133,0.5)',
      borderDash: [6, 4],
      pointRadius: 0,
      fill: false,
    });
    ch4.update();

    // --- Chart 5: σ² vs n_photon (DE extraction) ---
    const ch5 = getChart('chartNoiseDose', 'n_photon (per pixel per frame)', 'σ² (photon equiv.)', {
      scales: {
        x: { type: 'logarithmic', title: { display: true, text: 'n_photon (per pixel per frame)' } },
        y: { type: 'logarithmic', title: { display: true, text: 'σ² (photon equivalent)' } },
      }
    });
    plotLine(ch5, res.detection_efficiency.n_photons, res.detection_efficiency.noise_sq,
      'σ² measured', chartColors.rose, 'rgba(251,113,133,0.08)');
    // Add the DE·n_photon fit line
    const nMin = Math.min(...res.detection_efficiency.n_photons);
    const nMax = Math.max(...res.detection_efficiency.n_photons);
    const fitX = [nMin, nMax];
    const DE = res.detection_efficiency.DE;
    const darkSq = Math.max(0, res.detection_efficiency.noise_sq[0] - DE * nMin);
    const fitY = fitX.map(n => DE * n + darkSq);
    ch5.data.datasets.push({
      label: 'Fit: slope = DE = ' + DE.toFixed(4),
      data: fitX.map((x, i) => ({ x: x, y: fitY[i] })),
      borderColor: chartColors.cyan,
      borderDash: [6, 4],
      pointRadius: 0,
      fill: false,
    });
    ch5.update();
    // --- Summary panel ---
    const info = res.detector_info;
    const summaryHtml =
      '<b>Material:</b> ' + info.material + '<br>' +
      '<b>Thickness:</b> ' + (info.thickness_cm * 10).toFixed(1) + ' mm<br>' +
      '<b>Bias:</b> ' + info.bias_voltage_V.toFixed(0) + ' V<br>' +
      '<b>Energy:</b> ' + info.energy_keV.toFixed(0) + ' keV<br>' +
      '<hr style="border-color:var(--border-color);margin:8px 0">' +
      '<b>Sensitivity:</b> ' + res.signal_vs_dose.sensitivity_uC.toFixed(1) + ' µC/(Gy·cm²)<br>' +
      '<b>Linearity R²:</b> ' + res.signal_vs_dose.r_squared.toFixed(6) + '<br>' +
      '<b>NED:</b> ' + res.ned.ned_uGy.toFixed(4) + ' µGy<br>' +
      '<b>DE:</b> ' + (res.detection_efficiency.DE * 100).toFixed(1) + '%<br>' +
      '<hr style="border-color:var(--border-color);margin:8px 0">' +
      '<b>DQE @ 1 µGy:</b> ' + (res.dqe_vs_dose.DE / (1 + res.dqe_vs_dose.ned_Gy / 1e-6)).toFixed(4) + '<br>' +
      '<b>DQE @ 10 µGy:</b> ' + (res.dqe_vs_dose.DE / (1 + res.dqe_vs_dose.ned_Gy / 10e-6)).toFixed(4) + '<br>' +
      '<b>DQE @ 1 mGy:</b> ' + (res.dqe_vs_dose.DE / (1 + res.dqe_vs_dose.ned_Gy / 1e-3)).toFixed(4) + '<br>';

    document.getElementById('charSummary').innerHTML = summaryHtml;
    document.getElementById('charSummaryCard').style.display = 'block';

  } catch (e) { alert('Characterization error: ' + e.message); }
  finally { setLoading('btnRunChar', false); }
}

/* ---------- log helper ---------- */
function log(msg) {
  const el = document.getElementById('expLog');
  const ts = new Date().toLocaleTimeString();
  el.innerHTML += '\n[' + ts + '] ' + msg;
  el.scrollTop = el.scrollHeight;
}

/* ============================================================
   INIT
   ============================================================ */
async function init() {
  try {
    const health = await get('/health');
    document.getElementById('statusDot').style.background = '#34d399';
    document.getElementById('statusDot').style.boxShadow = '0 0 8px #34d399';
    document.getElementById('statusLabel').textContent = 'Connected v' + health.version;

    // Fetch initial FOM
    const fom = await get('/detector/figures-of-merit');
    updateFOM(fom);
  } catch (e) {
    document.getElementById('statusDot').style.background = '#fb7185';
    document.getElementById('statusDot').style.boxShadow = '0 0 8px #fb7185';
    document.getElementById('statusLabel').textContent = 'Disconnected';
  }
}

init();
