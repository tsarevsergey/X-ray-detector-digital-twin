"""
FastAPI Backend
===============
Text-based API for controlling the perovskite detector digital twin.

Run with:
    uvicorn api:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import numpy as np
import io
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from typing import Dict, Any

from xray_source import XRaySource
from detector_material import PerovskiteMaterial, MAPbI3, CsPbBr3
from detector import PerovskiteDetector
from virtual_smu import VirtualSMU, SMUConfig
from virtual_oscilloscope import VirtualOscilloscope, OscilloscopeConfig
from experiment import ExperimentRunner
from noise_model import noise_spectral_density

from schemas import (
    XRaySourceConfig,
    SpectrumResult,
    DetectorConfig,
    MaterialConfig,
    FiguresOfMerit,
    SMUConfigModel,
    IVSweepRequest,
    IVCurveResult,
    BiasRequest,
    BiasResult,
    OscilloscopeConfigModel,
    CaptureRequest,
    PulseCaptureRequest,
    AveragedCaptureRequest,
    MultiPulseCaptureRequest,
    TemporalTraceResult,
    NoiseSpectrumRequest,
    NoiseSpectrumResult,
)


# ------------------------------------------------------------------ #
#  Application setup
# ------------------------------------------------------------------ #

app = FastAPI(
    title="Perovskite Detector Digital Twin",
    description=(
        "API for simulating perovskite X-ray detectors. "
        "Configure the X-ray source and detector, then use virtual SMU "
        "and oscilloscope instruments to characterize the detector."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static UI files
_static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")


@app.get("/", include_in_schema=False)
def serve_ui():
    """Serve the main UI page."""
    return FileResponse(str(_static_dir / "index.html"))


# ------------------------------------------------------------------ #
#  Global state (session-level singleton)
# ------------------------------------------------------------------ #

MATERIAL_PRESETS = {
    "MAPbI3": MAPbI3,
    "CsPbBr3": CsPbBr3,
}

# Default instances
_source = XRaySource(kvp=80, monoenergetic=True)
_detector = PerovskiteDetector()
_smu = VirtualSMU(_detector)
_scope = VirtualOscilloscope(_detector)
_experiment = ExperimentRunner(_detector, _source)
_last_iv = None      # last IV sweep result (for CSV export)
_last_bias = None    # last bias measurement result (for CSV export)


def _get_source() -> XRaySource:
    return _source


def _get_detector() -> PerovskiteDetector:
    return _detector


def _get_smu() -> VirtualSMU:
    return _smu


def _get_scope() -> VirtualOscilloscope:
    return _scope


# ------------------------------------------------------------------ #
#  Source endpoints
# ------------------------------------------------------------------ #

@app.post("/source/configure", tags=["X-Ray Source"])
def configure_source(config: XRaySourceConfig) -> Dict[str, Any]:
    """Configure the X-ray source."""
    global _source, _experiment
    try:
        _source = XRaySource(
            kvp=config.kvp,
            target=config.target,
            anode_angle=config.anode_angle,
            filtration=config.filtration,
            monoenergetic=config.monoenergetic,
            fluence_per_mAs=config.fluence_per_mAs,
            distance_cm=config.distance_cm,
        )
        _experiment = ExperimentRunner(_detector, _source)
        return {
            "status": "ok",
            "mean_energy_keV": _source.get_mean_energy(),
            "monoenergetic": _source.monoenergetic,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/source/spectrum", tags=["X-Ray Source"], response_model=SpectrumResult)
def get_spectrum():
    """Get the current X-ray spectrum."""
    energies, fluence = _source.get_spectrum()
    return SpectrumResult(
        energies_keV=energies.tolist(),
        fluence=fluence.tolist(),
        mean_energy_keV=_source.get_mean_energy(),
        total_fluence=_source.get_total_fluence(),
    )


@app.get("/source/status", tags=["X-Ray Source"])
def source_status() -> Dict[str, Any]:
    """Get X-ray source status."""
    return {
        "kvp": _source.kvp,
        "target": _source.target,
        "anode_angle": _source.anode_angle,
        "filtration": _source.filtration,
        "monoenergetic": _source.monoenergetic,
        "mean_energy_keV": _source.get_mean_energy(),
    }


# ------------------------------------------------------------------ #
#  Detector endpoints
# ------------------------------------------------------------------ #

@app.post("/detector/configure", tags=["Detector"])
def configure_detector(config: DetectorConfig) -> Dict[str, Any]:
    """Configure the detector."""
    global _detector, _smu, _scope, _experiment

    # Select material preset
    mat_name = config.material.preset
    if mat_name not in MATERIAL_PRESETS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown material: {mat_name}. Available: {list(MATERIAL_PRESETS.keys())}",
        )

    from dataclasses import replace
    material = replace(MATERIAL_PRESETS[mat_name])

    # Apply optional overrides
    if config.material.mu_e is not None:
        material.mu_e = config.material.mu_e
    if config.material.tau_e is not None:
        material.tau_e = config.material.tau_e
    if config.material.mu_h is not None:
        material.mu_h = config.material.mu_h
    if config.material.tau_h is not None:
        material.tau_h = config.material.tau_h
    if config.material.resistivity_ohm_cm is not None:
        material.resistivity_ohm_cm = config.material.resistivity_ohm_cm

    _detector = PerovskiteDetector(
        material=material,
        thickness_cm=config.thickness_cm,
        area_cm2=config.area_cm2,
        bias_voltage=config.bias_voltage,
        temperature_K=config.temperature_K,
    )
    _smu = VirtualSMU(_detector)
    _scope = VirtualOscilloscope(_detector)
    _experiment = ExperimentRunner(_detector, _source)

    return {"status": "ok", **_detector.get_figures_of_merit()}


@app.get(
    "/detector/figures-of-merit",
    tags=["Detector"],
    response_model=FiguresOfMerit,
)
def get_figures_of_merit(energy_keV: float = 50.0):
    """Get all detector figures of merit."""
    return FiguresOfMerit(**_detector.get_figures_of_merit(energy_keV))


@app.get("/detector/status", tags=["Detector"])
def detector_status() -> Dict[str, Any]:
    """Get detector status."""
    return {
        "material": _detector.material.name,
        "thickness_cm": _detector.thickness_cm,
        "area_cm2": _detector.area_cm2,
        "bias_voltage_V": _detector.bias_voltage,
        "temperature_K": _detector.temperature_K,
    }


# ------------------------------------------------------------------ #
#  SMU endpoints
# ------------------------------------------------------------------ #

@app.post("/smu/configure", tags=["Virtual SMU"])
def configure_smu(config: SMUConfigModel) -> Dict[str, Any]:
    """Configure the virtual SMU."""
    _smu.config.compliance_A = config.compliance_A
    _smu.config.nplc = config.nplc
    return {"status": "ok", **_smu.status}


@app.post("/smu/sweep", tags=["Virtual SMU"], response_model=IVCurveResult)
def smu_sweep(req: IVSweepRequest):
    """Perform an IV sweep."""
    global _last_iv
    data = _smu.sweep_iv(
        start_V=req.start_V,
        stop_V=req.stop_V,
        n_points=req.n_points,
        dose_rate_Gy_per_s=req.dose_rate_Gy_per_s,
        energy_keV=req.energy_keV,
        double_sweep=req.double_sweep,
    )
    _last_iv = data
    return IVCurveResult(**data)


@app.post("/smu/bias", tags=["Virtual SMU"], response_model=BiasResult)
def smu_bias(req: BiasRequest):
    """Hold bias and measure current over time."""
    global _last_bias
    data = _smu.bias_and_measure(
        voltage=req.voltage,
        duration_s=req.duration_s,
        sample_interval_s=req.sample_interval_s,
        dose_rate_Gy_per_s=req.dose_rate_Gy_per_s,
        energy_keV=req.energy_keV,
    )
    _last_bias = data
    return BiasResult(**data)


@app.get("/smu/status", tags=["Virtual SMU"])
def smu_status() -> Dict[str, Any]:
    """Get virtual SMU status."""
    return _smu.status


@app.get("/smu/iv-csv", tags=["Virtual SMU"])
def smu_iv_csv():
    """Download the last IV sweep as CSV."""
    if _last_iv is None:
        raise HTTPException(status_code=404, detail="No IV sweep data. Run a sweep first.")
    buf = io.StringIO()
    buf.write("voltage_V,current_A\n")
    for v, c in zip(_last_iv["voltage_V"], _last_iv["current_A"]):
        buf.write(f"{v:.9e},{c:.9e}\n")
    buf.seek(0)
    return StreamingResponse(
        buf, media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=iv_curve.csv"},
    )


@app.get("/smu/bias-csv", tags=["Virtual SMU"])
def smu_bias_csv():
    """Download the last bias measurement as CSV."""
    if _last_bias is None:
        raise HTTPException(status_code=404, detail="No bias data. Run a bias measurement first.")
    buf = io.StringIO()
    buf.write("time_s,current_A\n")
    for t, c in zip(_last_bias["time_s"], _last_bias["current_A"]):
        buf.write(f"{t:.9e},{c:.9e}\n")
    buf.seek(0)
    return StreamingResponse(
        buf, media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=bias_measurement.csv"},
    )


# ------------------------------------------------------------------ #
#  Oscilloscope endpoints
# ------------------------------------------------------------------ #

@app.post("/scope/configure", tags=["Virtual Oscilloscope"])
def configure_scope(config: OscilloscopeConfigModel) -> Dict[str, Any]:
    """Configure the virtual oscilloscope."""
    _scope.set_sample_rate(config.sample_rate_Hz)
    _scope.set_record_length(config.record_length)
    _scope.set_bandwidth(config.bandwidth_Hz)
    _scope.set_coupling(config.coupling)
    if config.tia_gain_V_per_A is not None:
        _scope.set_tia_gain(config.tia_gain_V_per_A)
    return {"status": "ok", **_scope.status}


@app.post(
    "/scope/capture",
    tags=["Virtual Oscilloscope"],
    response_model=TemporalTraceResult,
)
def scope_capture(req: CaptureRequest):
    """Capture a temporal trace."""
    data = _scope.capture(
        xray_source=_source,
        dose_rate_Gy_per_s=req.dose_rate_Gy_per_s,
        t_on=req.t_on,
        t_off=req.t_off,
        duration_s=req.duration_s,
    )
    return TemporalTraceResult(**data)


@app.post(
    "/scope/pulse",
    tags=["Virtual Oscilloscope"],
    response_model=TemporalTraceResult,
)
def scope_pulse(req: PulseCaptureRequest):
    """Capture a pulse response."""
    data = _scope.capture_pulse(
        xray_source=_source,
        dose_rate_Gy_per_s=req.dose_rate_Gy_per_s,
        pulse_duration_s=req.pulse_duration_s,
        pre_trigger_fraction=req.pre_trigger_fraction,
        duration_s=req.duration_s,
    )
    return TemporalTraceResult(**data)


@app.post(
    "/scope/dark",
    tags=["Virtual Oscilloscope"],
    response_model=TemporalTraceResult,
)
def scope_dark(duration_s: float = None):
    """Capture a dark trace for noise analysis."""
    data = _scope.capture_dark(duration_s=duration_s)
    return TemporalTraceResult(**data)


@app.get("/scope/status", tags=["Virtual Oscilloscope"])
def scope_status() -> Dict[str, Any]:
    """Get virtual oscilloscope status."""
    return _scope.status


@app.post(
    "/scope/averaged",
    tags=["Virtual Oscilloscope"],
    response_model=TemporalTraceResult,
)
def scope_averaged(req: AveragedCaptureRequest):
    """Capture N pulses and return the averaged trace (noise reduced by sqrt(N))."""
    data = _scope.capture_averaged(
        xray_source=_source,
        dose_rate_Gy_per_s=req.dose_rate_Gy_per_s,
        pulse_duration_s=req.pulse_duration_s,
        pre_trigger_fraction=req.pre_trigger_fraction,
        n_averages=req.n_averages,
        duration_s=req.duration_s,
    )
    return TemporalTraceResult(**data)


@app.post(
    "/scope/multi-pulse",
    tags=["Virtual Oscilloscope"],
    response_model=TemporalTraceResult,
)
def scope_multi_pulse(req: MultiPulseCaptureRequest):
    """Capture a pulse train (multiple repeating pulses in one long trace)."""
    data = _scope.capture_multi_pulse(
        xray_source=_source,
        dose_rate_Gy_per_s=req.dose_rate_Gy_per_s,
        pulse_duration_s=req.pulse_duration_s,
        n_pulses=req.n_pulses,
        repetition_rate_Hz=req.repetition_rate_Hz,
    )
    return TemporalTraceResult(**data)


@app.get("/scope/csv", tags=["Virtual Oscilloscope"])
def scope_csv():
    """Download the last captured trace as CSV."""
    traces = _scope.get_traces()
    if not traces:
        raise HTTPException(status_code=404, detail="No traces captured yet.")
    trace = traces[-1]
    buf = io.StringIO()
    buf.write("time_s,current_A\n")
    for t, c in zip(trace["time_s"], trace["current_A"]):
        buf.write(f"{t:.9e},{c:.9e}\n")
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=scope_trace.csv"},
    )


# ------------------------------------------------------------------ #
#  Noise endpoints
# ------------------------------------------------------------------ #

@app.post(
    "/noise/spectrum",
    tags=["Noise Analysis"],
    response_model=NoiseSpectrumResult,
)
def get_noise_spectrum(req: NoiseSpectrumRequest):
    """Compute noise spectral density."""
    frequencies = np.logspace(
        np.log10(req.f_start), np.log10(req.f_stop), req.n_points
    )
    psd = _detector.get_noise_spectrum(frequencies, req.signal_current)
    return NoiseSpectrumResult(
        frequency_Hz=frequencies.tolist(),
        noise_spectral_density_A2_per_Hz=psd.tolist(),
    )


# ------------------------------------------------------------------ #
#  Experiment endpoints
# ------------------------------------------------------------------ #

@app.post("/experiment/dark-iv", tags=["Experiments"])
def run_dark_iv(
    v_start: float = -10.0,
    v_stop: float = 10.0,
    n_points: int = 201,
) -> Dict[str, Any]:
    """Run dark IV characterization."""
    result = _experiment.dark_iv(v_start=v_start, v_stop=v_stop, n_points=n_points)
    return {
        "name": result.name,
        "parameters": result.parameters,
        "data": result.data,
        "figures_of_merit": result.figures_of_merit,
    }


@app.post("/experiment/light-iv", tags=["Experiments"])
def run_light_iv(
    v_start: float = -10.0,
    v_stop: float = 10.0,
    n_points: int = 201,
    dose_rate_Gy_per_s: float = 1e-3,
) -> Dict[str, Any]:
    """Run light IV characterization."""
    result = _experiment.light_iv(
        v_start=v_start, v_stop=v_stop, n_points=n_points,
        dose_rate_Gy_per_s=dose_rate_Gy_per_s,
    )
    return {
        "name": result.name,
        "parameters": result.parameters,
        "data": result.data,
        "figures_of_merit": result.figures_of_merit,
    }


@app.post("/experiment/full-characterization", tags=["Experiments"])
def run_full_characterization(dose_rate_Gy_per_s: float = 1e-3) -> Dict[str, Any]:
    """Run a complete characterization suite."""
    results = _experiment.full_characterization(dose_rate_Gy_per_s)
    return {
        "experiments": [
            {
                "name": r.name,
                "parameters": r.parameters,
                "figures_of_merit": r.figures_of_merit,
            }
            for r in results
        ]
    }



# ------------------------------------------------------------------ #
#  Characterization endpoints (v1.1)
# ------------------------------------------------------------------ #

from characterization import DetectorCharacterization

@app.post("/characterization/run", tags=["Characterization"])
def run_characterization(
    energy_keV: float = 80.0,
    bandwidth_Hz: float = 1000.0,
) -> Dict[str, Any]:
    """
    Run the full DQE characterization protocol (Sakhatskyi et al. 2025).
    Returns signal-vs-dose, NED, DE, and DQE data for plotting.
    """
    char = DetectorCharacterization(_detector, _source)
    r = char.full_characterization(
        energy_keV=energy_keV,
        bandwidth_Hz=bandwidth_Hz,
    )

    return {
        "detector_info": r.detector_info,
        "signal_vs_dose": {
            "dose_rates": r.signal_vs_dose.dose_rates_Gy_per_s.tolist(),
            "photocurrent_densities": r.signal_vs_dose.photocurrent_densities_A_per_cm2.tolist(),
            "sensitivity_uC": r.signal_vs_dose.sensitivity_uC_per_Gy_cm2,
            "r_squared": r.signal_vs_dose.r_squared,
            "dark_current_A": r.signal_vs_dose.dark_current_A,
        },
        "ned": {
            "ned_Gy": r.ned.ned_Gy,
            "ned_uGy": r.ned.ned_uGy,
            "dark_noise_rms_A": r.ned.dark_noise_rms_A,
        },
        "ned_vs_energy": {
            "energies_keV": r.ned_vs_energy.energies_keV.tolist(),
            "ned_uGy": r.ned_vs_energy.ned_uGy.tolist(),
            "sensitivities": r.ned_vs_energy.sensitivities_uC_per_Gy_cm2.tolist(),
        },
        "detection_efficiency": {
            "DE": r.detection_efficiency.DE,
            "n_photons": r.detection_efficiency.n_photons_per_pixel.tolist(),
            "noise_sq": r.detection_efficiency.noise_squared_photon_equiv.tolist(),
        },
        "dqe_vs_dose": {
            "doses_Gy": r.dqe_vs_dose.doses_Gy.tolist(),
            "dqe": r.dqe_vs_dose.dqe.tolist(),
            "DE": r.dqe_vs_dose.DE,
            "ned_Gy": r.dqe_vs_dose.ned_Gy,
        },
        "dqe_vs_energy": {
            "energies_keV": r.dqe_vs_energy.energies_keV.tolist(),
            "dqe": r.dqe_vs_energy.dqe.tolist(),
            "DE_values": r.dqe_vs_energy.DE_values.tolist(),
            "ned_Gy_values": r.dqe_vs_energy.ned_Gy_values.tolist(),
            "dose_Gy": r.dqe_vs_energy.dose_Gy,
        },
    }


# ------------------------------------------------------------------ #
#  Health check
# ------------------------------------------------------------------ #

@app.get("/health", tags=["System"])
def health_check() -> Dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok", "version": "1.1.0"}


# ------------------------------------------------------------------ #
#  Main
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
