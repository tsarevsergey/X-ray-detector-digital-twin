# Perovskite Detector Digital Twin — Development Notes (v1)

> Architecture, design decisions, and development log for future developers and AI agents.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    Browser UI (index.html)                  │
│              HTML + CSS + Chart.js + app.js                 │
└──────────────────────┬──────────────────────────────────────┘
                       │ REST/JSON
┌──────────────────────▼──────────────────────────────────────┐
│                     api.py (FastAPI)                         │
│  Endpoints organized by section:                            │
│  /source/*  /detector/*  /smu/*  /scope/*  /noise/*         │
│  /experiment/*  /health                                     │
└──┬───────────┬───────────┬───────────┬──────────────────────┘
   │           │           │           │
   ▼           ▼           ▼           ▼
┌──────┐  ┌────────┐  ┌─────────┐  ┌───────────────┐
│XRay  │  │Virtual │  │Virtual  │  │Experiment     │
│Source│  │SMU     │  │Oscillo- │  │Runner         │
│      │  │        │  │scope    │  │(protocols)    │
└──┬───┘  └───┬────┘  └────┬────┘  └───────┬───────┘
   │          │            │               │
   ▼          ▼            ▼               ▼
┌────────────────────────────────────────────────────┐
│              PerovskiteDetector (detector.py)       │
│  Composes all physics into a single facade         │
└──┬──────────────┬───────────────┬──────────────────┘
   │              │               │
   ▼              ▼               ▼
┌──────────┐ ┌──────────┐  ┌──────────────┐
│charge_   │ │noise_    │  │temporal_     │
│transport │ │model     │  │response      │
│.py       │ │.py       │  │.py           │
└──────────┘ └──────────┘  └──────────────┘
        \         |         /
         \        |        /
          ▼       ▼       ▼
     ┌──────────────────────────┐
     │  detector_material.py    │
     │  PerovskiteMaterial      │
     │  (MAPbI3, CsPbBr3)      │
     └──────────────────────────┘
```

---

## Module Descriptions

### `detector_material.py` — Material Properties
- `PerovskiteMaterial` dataclass: bandgap, density, Z_eff, W_pair, mobilities, lifetimes, resistivity
- Derived properties: `mu_tau_e`, `mu_tau_h`
- X-ray absorption: power-law model calibrated to NIST XCOM data
- Beer-Lambert absorbed fraction: `1 - exp(-µ·d)`
- Two presets: `MAPbI3` and `CsPbBr3`

### `charge_transport.py` — Charge Transport Physics
- **Hecht equation**: single-carrier and bipolar CCE
- **Extended Hecht**: includes surface recombination velocity
- **Air kerma conversion**: `mu_en_rho_air()` — NIST mass energy-absorption coefficients for air (10–150 keV), log-log interpolated
- **Sensitivity**: `S = η_abs · CCE / [(µ_en/ρ)_air · W_pair]` — correctly converts from Gy_air
- **Photocurrent**: `I = S · dose_rate · area`
- **IV curves**: dark (ohmic + diode) and light (dark + photocurrent)

### `noise_model.py` — Noise Sources
- Shot noise: `√(2qIΔf)`
- Thermal (Johnson): `√(4kTΔf/R)`
- 1/f flicker: `√(K_f · I^α · ln(f_h/f_l))`
- Total noise: RSS of all sources
- NED (noise-equivalent dose) and SNR calculations
- Frequency-dependent spectral density `S_I(f)`

### `temporal_response.py` — Time-Domain Response
- `TemporalConfig`: rise/fall times, trapping/de-trapping dynamics
- `temporal_config_from_material`: derives time constants from µ, τ, V, L
- Step response: fast rise + slow trap-filling
- Step-off: fast decay + slow de-trapping tail
- Pulse response: combines step-on and step-off
- Rise/fall time extraction (10%–90%)

### `detector.py` — Detector Facade
- `PerovskiteDetector`: composes all physics sub-models
- Single-object interface for instruments to call
- Methods: `get_cce()`, `get_sensitivity()`, `get_dark_current()`, `get_photocurrent()`, `get_noise_rms()`, `get_snr()`, `get_ned()`, `iv_curve()`, `temporal_trace()`, `expose()`

### `virtual_smu.py` — Virtual Source-Measure Unit
- `VirtualSMU`: simulates a Keithley-style SMU
- IV sweep (single/double, dark/light)
- Bias-and-measure (time-domain at fixed voltage)
- NPLC-based noise scaling
- Current compliance enforcement

### `virtual_oscilloscope.py` — Virtual Oscilloscope
- `VirtualOscilloscope`: simulates a digital scope with TIA
- Capture modes: single, pulse, averaged (√N noise reduction), multi-pulse train, dark
- Bandwidth limiting (Butterworth low-pass)
- AC/DC coupling
- TIA gain (V/A conversion for scope display)
- Trace history

### `xray_source.py` — X-Ray Source
- `XRaySource`: SpekPy tube simulation or monoenergetic mode
- Configurable: kVp, target, filtration, anode angle
- Spectrum, mean energy, fluence, air kerma, dose rate calculations
- Falls back to monoenergetic if SpekPy not installed

### `experiment.py` — Pre-Built Experiments
- `ExperimentRunner`: orchestrates standard characterization protocols
- Dark IV, Light IV, Sensitivity vs Voltage, Temporal Response, Noise Analysis, Dose Rate Linearity
- `full_characterization()`: runs all experiments in sequence

### `schemas.py` — Pydantic Request/Response Models
All Pydantic `BaseModel` classes for API validation:
- Source: `XRaySourceConfig`, `SpectrumResult`
- Detector: `MaterialConfig`, `DetectorConfig`, `FiguresOfMerit`
- SMU: `SMUConfigModel`, `IVSweepRequest`, `IVCurveResult`, `BiasRequest`, `BiasResult`
- Scope: `OscilloscopeConfigModel`, `CaptureRequest`, `PulseCaptureRequest`, `AveragedCaptureRequest`, `MultiPulseCaptureRequest`, `TemporalTraceResult`
- Noise: `NoiseSpectrumRequest`, `NoiseSpectrumResult`

### `api.py` — FastAPI Application
- Stateful: global singleton instances of detector, source, SMU, scope, experiment runner
- 35+ endpoints organized by instrument
- CSV export endpoints for scope, IV, and bias data
- CORS enabled, serves static UI

### `static/` — Frontend
- `index.html`: single-page UI with tabs (Source/Spectrum, SMU/IV, Oscilloscope/Temporal, Noise)
- `app.js`: all fetch logic, Chart.js rendering, download functions
- `index.css`: dark-mode glassmorphism design

---

## Key Physics Decisions

### 1. Sensitivity Formula (Critical Fix in v1)

**Problem**: The original formula treated dose as Gy deposited in the material:
```
S = (ρ·d / W_pair) · η_abs · CCE   → gave ~39 µC/(Gy·cm²)
```

**Fix**: Standard dosimetry uses Gy_air (air kerma). The correct derivation:
```
Φ = K_air / [E · (µ_en/ρ)_air]         → photon fluence from air kerma
N = Φ · η_abs · (E / W_pair)           → e-h pairs generated
S = q · N · CCE / K_air                → sensitivity per Gy_air
```

Photon energy E cancels, giving:
```
S = η_abs · CCE / [(µ_en/ρ)_air · W_pair]   → ~2338 µC/(Gy_air·cm²) at 300V
```

This is a **~60× correction** and now matches literature values.

### 2. Bipolar Hecht CCE
```
CCE = 0.5 · [CCE_e(µτ_e) + CCE_h(µτ_h)]
```
Averages electron and hole collection — appropriate for thick crystal photoconductors with uniform generation.

### 3. Dark Current Model
Combines ohmic (bulk resistivity) and diode (thermal generation) components:
```
I_dark = V·A/(ρ·d) + I_0·[exp(qV/nkT) - 1]
```
At typical operating voltages, ohmic dominates. The resistivity parameter (10¹⁰–10¹² Ω·cm) is the primary knob for dark current.

### 4. Temporal Response
Uses a dual-exponential model with carrier trapping:
- Fast component: `(1 - f_trap) · exp(-t/τ_transit)`
- Slow component: `f_trap · exp(-t/τ_detrap)`

Time constants derived from material properties: `τ_transit = L²/(µ·V)`.

### 5. Noise Model
Three uncorrelated sources added in quadrature:
- Shot noise (dominant at high current)
- Thermal/Johnson noise (dominant at low current)
- 1/f flicker noise (dominant at low frequency)

### 6. Mass Energy-Absorption Coefficients
`mu_en_rho_air()` uses NIST XCOM tabulated values for dry air (10–150 keV), log-log interpolated. This is critical for the Gy_air → photon fluence conversion.

---

## Design Patterns

### Stateful Singleton Pattern
The API uses module-level globals (`_detector`, `_source`, `_smu`, `_scope`) as a session-level state. This is simple but means:
- Only one user session at a time
- State persists between requests
- No database needed

### Facade Pattern
`PerovskiteDetector` is a facade that composes `charge_transport`, `noise_model`, and `temporal_response` into a single interface. Virtual instruments talk to the detector object, never directly to physics functions.

### CSV Export Pattern
Last measurement results are cached in `_last_iv` and `_last_bias` globals. CSV endpoints read from these caches. The scope uses its internal trace history.

---

## Known Limitations (v1)

1. **Absorption model**: Uses simplified power-law µ(E) ∝ Z^3.8/E^3. Does not model K-edges (Pb at 88 keV, I at 33 keV). For precise work, replace with NIST XCOM lookup tables.
2. **No photoconductive gain**: The model does not include gain (G = τ_lifetime/τ_transit > 1). Some literature values may exceed the model's predictions for this reason.
3. **Single session**: No multi-user or persistent state across server restarts.
4. **No polychromatic sensitivity**: Sensitivity is currently monoenergetic. Tube spectra are handled by the source module but not integrated into the sensitivity calculation.
5. **Simplified temporal model**: Uses phenomenological rise/fall times derived from transit time, not full drift-diffusion simulation.

---

## File Listing

```
XrayDigitalTwin/
├── api.py                    # FastAPI backend (535 lines)
├── charge_transport.py       # Hecht CCE, sensitivity, photocurrent, IV curves (369 lines)
├── detector.py               # PerovskiteDetector facade (379 lines)
├── detector_material.py      # PerovskiteMaterial dataclass + presets (199 lines)
├── experiment.py             # ExperimentRunner protocols (312 lines)
├── noise_model.py            # Shot, thermal, 1/f noise models (316 lines)
├── schemas.py                # Pydantic request/response models (202 lines)
├── temporal_response.py      # Time-domain response simulation (372 lines)
├── virtual_oscilloscope.py   # Virtual scope with TIA (467 lines)
├── virtual_smu.py            # Virtual SMU (IV sweep, bias) (300 lines)
├── xray_source.py            # SpekPy X-ray source wrapper (147 lines)
├── test_smoke.py             # Smoke tests
├── requirements.txt          # Dependencies: fastapi, uvicorn, numpy, scipy, pydantic
├── static/
│   ├── index.html            # Main UI page
│   ├── app.js                # Frontend logic
│   └── index.css             # Dark-mode styling
└── literature/               # Reference papers
```

---

## Development Log

### Session 1 — Initial Build (2026-02-05)
- Created full backend: material model, charge transport, noise, temporal response
- Built FastAPI with source, detector, SMU, and scope endpoints
- Implemented HTML/JS frontend with Chart.js visualizations
- Added IV sweep, bias measurement, and oscilloscope capture modes

### Session 2 — Sensitivity Fix & Enhancements (2026-02-18)
- **Critical fix**: Sensitivity formula was off by ~60×. Root cause: treating dose as Gy_material instead of Gy_air. Added `mu_en_rho_air()` NIST lookup and rewrote formula.
- Added transimpedance amplifier (TIA) gain to oscilloscope (voltage output alongside current)
- Added averaged pulse capture (√N noise reduction) and multi-pulse train mode
- Added CSV download endpoints for IV curves and bias measurements
- Changed all dose rate inputs to support scientific notation (e.g. `1e-6`)
- Numerical validation: at 50V, S = 1286 µC/(Gy_air·cm²) — matches literature exactly
