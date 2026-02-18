# Perovskite Detector Digital Twin — API Reference (v1)

> FastAPI backend for simulating perovskite X-ray detectors.  
> Base URL: `http://127.0.0.1:3000` · Interactive docs: `/docs`

---

## Quick Start

```bash
pip install -r requirements.txt
uvicorn api:app --host 127.0.0.1 --port 3000
```

Open `http://127.0.0.1:3000` in a browser for the interactive UI.

---

## 1. X-Ray Source

### `POST /source/configure`
Configure the X-ray source (tube or monoenergetic).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `kvp` | float | 80.0 | Tube voltage in kV (10–500) |
| `target` | str | "W" | Anode target: W, Mo, Rh, Cu, Cr, Ag, Au |
| `anode_angle` | float | 12.0 | Anode angle in degrees |
| `filtration` | dict | {"Al": 2.5} | Filtration in mm, e.g. `{"Al": 2.5, "Cu": 0.1}` |
| `physics_model` | str | "casim" | SpekPy model: casim, kqp, spekcalc |
| `monoenergetic` | bool | false | Use monoenergetic line at kvp energy |
| `fluence_per_mAs` | float | 1e6 | Fluence for monoenergetic mode |
| `distance_cm` | float | 100.0 | Source-to-detector distance in cm |

### `GET /source/spectrum`
Returns the current X-ray spectrum.

**Response:**
```json
{
  "energies_keV": [10.0, 10.5, ...],
  "fluence": [0.0, 1234.5, ...],
  "mean_energy_keV": 52.3,
  "total_fluence": 1e6
}
```

### `GET /source/status`
Returns current source configuration and `spekpy_available` flag.

---

## 2. Detector

### `POST /detector/configure`
Configure the detector material and geometry.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `material.preset` | str | "MAPbI3" | Material: "MAPbI3" or "CsPbBr3" |
| `material.W_pair_eV` | float? | null | Override: pair creation energy |
| `material.mu_e` | float? | null | Override: electron mobility (cm²/V·s) |
| `material.tau_e` | float? | null | Override: electron lifetime (s) |
| `material.mu_h` | float? | null | Override: hole mobility (cm²/V·s) |
| `material.tau_h` | float? | null | Override: hole lifetime (s) |
| `material.resistivity_ohm_cm` | float? | null | Override: bulk resistivity (Ω·cm) |
| `thickness_cm` | float | 0.1 | Active layer thickness (cm) |
| `area_cm2` | float | 0.04 | Active area (cm²) |
| `bias_voltage` | float | 10.0 | Applied bias (V) |
| `temperature_K` | float | 300.0 | Temperature (K) |

### `GET /detector/figures?energy_keV=50.0`
Returns all key figures of merit at the given photon energy.

**Response (`FiguresOfMerit`):**
```json
{
  "material": "MAPbI₃ (single crystal)",
  "thickness_cm": 0.1,
  "area_cm2": 0.04,
  "bias_voltage_V": 10.0,
  "temperature_K": 300.0,
  "CCE": 0.139,
  "sensitivity_uC_per_Gy_cm2": 390,
  "dark_current_A": 4e-11,
  "NED_Gy": 1.2e-8,
  "mu_tau_e_cm2_per_V": 2.3e-4,
  "mu_tau_h_cm2_per_V": 5.0e-5
}
```

### `GET /detector/status`
Returns current detector configuration as a dictionary.

---

## 3. Virtual SMU (Source-Measure Unit)

### `POST /smu/configure`
| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `compliance_A` | float | 0.1 | Current compliance (A) |
| `nplc` | float | 1.0 | Integration time (NPLC) |

### `POST /smu/sweep` → `IVCurveResult`
Perform an IV sweep (dark or under X-ray illumination).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `start_V` | float | -5.0 | Start voltage |
| `stop_V` | float | 5.0 | Stop voltage |
| `n_points` | int | 101 | Number of measurement points |
| `dose_rate_Gy_per_s` | float | 0.0 | Dose rate in Gy_air/s (0 = dark) |
| `energy_keV` | float | 50.0 | Photon energy |
| `double_sweep` | bool | false | Forward + reverse sweep |

**Response:**
```json
{
  "voltage_V": [-5.0, -4.9, ...],
  "current_A": [-5e-9, -4.9e-9, ...],
  "sweep_type": "single",
  "n_points": 101,
  "nplc": 1.0
}
```

### `POST /smu/bias` → `BiasResult`
Hold a fixed bias and measure current over time.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `voltage` | float | 0.0 | Bias voltage (V) |
| `duration_s` | float | 1.0 | Measurement duration (s) |
| `sample_interval_s` | float | 0.1 | Time between samples (s) |
| `dose_rate_Gy_per_s` | float | 0.0 | Dose rate (0 = dark) |
| `energy_keV` | float | 50.0 | Photon energy |

**Response:**
```json
{
  "time_s": [0.0, 0.1, 0.2, ...],
  "current_A": [1.2e-9, 1.3e-9, ...],
  "voltage_V": 10.0
}
```

### `GET /smu/status`
Returns SMU configuration and compliance state.

### `GET /smu/iv-csv`
Downloads the last IV sweep as a CSV file (`voltage_V, current_A`).

### `GET /smu/bias-csv`
Downloads the last bias measurement as a CSV file (`time_s, current_A`).

---

## 4. Virtual Oscilloscope

### `POST /scope/configure`
| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `sample_rate_Hz` | float | 1e6 | Sample rate |
| `record_length` | int | 10000 | Samples per capture |
| `bandwidth_Hz` | float | 500e3 | Analog bandwidth |
| `coupling` | str | "DC" | AC or DC coupling |
| `tia_gain_V_per_A` | float? | null | Transimpedance amplifier gain (V/A) |

### `POST /scope/capture` → `TemporalTraceResult`
Capture a temporal trace (step response or continuous exposure).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `dose_rate_Gy_per_s` | float | 1e-3 | Dose rate during X-ray on |
| `t_on` | float? | null | X-ray turn-on time (s) |
| `t_off` | float? | null | X-ray turn-off time (s) |
| `duration_s` | float? | null | Total capture duration (s) |
| `energy_keV` | float | 50.0 | Photon energy |

### `POST /scope/pulse` → `TemporalTraceResult`
Capture a single X-ray pulse response.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `dose_rate_Gy_per_s` | float | 1e-3 | Dose rate during pulse |
| `pulse_duration_s` | float | 1e-3 | Pulse width (s) |
| `pre_trigger_fraction` | float | 0.1 | Pre-trigger fraction (0–0.5) |
| `duration_s` | float? | null | Total duration |

### `POST /scope/averaged` → `TemporalTraceResult`
Capture N pulses and average them (noise reduced by √N).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `n_averages` | int | 64 | Number of pulses to average |
| `dose_rate_Gy_per_s` | float | 1e-3 | Dose rate |
| `pulse_duration_s` | float | 1e-3 | Pulse width |
| `duration_s` | float? | null | Duration per capture |

### `POST /scope/multi-pulse` → `TemporalTraceResult`
Capture a repeating pulse train in a single long trace.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `n_pulses` | int | 20 | Number of pulses |
| `rep_rate_Hz` | float | 100 | Repetition rate |
| `pulse_duration_s` | float | 1e-3 | Pulse width |
| `dose_rate_Gy_per_s` | float | 1e-3 | Dose rate |

### `POST /scope/dark`
Capture a dark trace for noise analysis. Query param: `duration_s`.

### `GET /scope/status`
Returns oscilloscope configuration (sample rate, bandwidth, TIA gain, etc.).

### `GET /scope/csv`
Downloads the last captured scope trace as CSV (`time_s, current_A`).

**`TemporalTraceResult` common fields:**
```json
{
  "time_s": [0.0, 1e-6, ...],
  "current_A": [-2.3e-10, 1.5e-9, ...],
  "voltage_V": [-2.3e-4, 1.5e-3, ...],
  "sample_rate_Hz": 1e6,
  "bandwidth_Hz": 500000,
  "coupling": "DC",
  "tia_gain_V_per_A": 1e6
}
```

---

## 5. Noise Analysis

### `POST /noise/spectrum` → `NoiseSpectrumResult`
Compute the noise spectral density S_I(f).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `f_start_Hz` | float | 1.0 | Start frequency |
| `f_stop_Hz` | float | 1e6 | Stop frequency |
| `n_points` | int | 200 | Number of frequency points |

**Response:**
```json
{
  "frequencies_Hz": [1.0, 1.26, ...],
  "noise_density_A2_per_Hz": [1e-22, 9e-23, ...],
  "shot_noise_A2_per_Hz": [...],
  "thermal_noise_A2_per_Hz": [...],
  "flicker_noise_A2_per_Hz": [...]
}
```

---

## 6. Experiments (Pre-Built Protocols)

### `POST /experiment/dark-iv`
Run dark IV characterization. Returns IV data + extracted dark current.

### `POST /experiment/light-iv`
Run light IV characterization. Returns IV data + sensitivity at operating bias.

### `POST /experiment/full-characterization`
Run complete characterization suite: dark IV, light IV, sensitivity vs voltage, temporal response, noise, and dose linearity.

---

## 7. System

### `GET /health`
Health check. Returns `{"status": "ok", "version": "1.0.0"}`.

### `GET /`
Serves the HTML/JS frontend UI.

---

## Material Presets

| Property | MAPbI₃ | CsPbBr₃ |
|----------|--------|---------|
| Bandgap (eV) | 1.55 | 2.25 |
| Density (g/cm³) | 4.09 | 4.83 |
| Z_eff | 67 | 55 |
| W_pair (eV) | 4.53 | 5.93 |
| µ_e (cm²/V·s) | 115 | 52 |
| τ_e (s) | 2×10⁻⁶ | 3×10⁻⁶ |
| µ_h (cm²/V·s) | 50 | 11 |
| τ_h (s) | 1×10⁻⁶ | 1.5×10⁻⁶ |
| ε_r | 32 | 20 |
| ρ (Ω·cm) | 10¹¹ | 5×10⁹ |

---

## Units Convention

| Quantity | Unit | Notes |
|----------|------|-------|
| Dose rate | Gy_air/s | Air kerma rate (standard dosimetric unit) |
| Sensitivity | µC/(Gy_air·cm²) | Per unit area, per unit air kerma |
| Photocurrent | A | Absolute current |
| Voltage | V | |
| Thickness | cm | |
| Area | cm² | |
| Energy | keV | Photon energy |
| Time | s | |
| Noise density | A²/Hz | Current noise power spectral density |
| TIA gain | V/A | Transimpedance amplifier conversion |
