"""
Pydantic Schemas
================
Request/response models for the FastAPI backend.
"""

from __future__ import annotations

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any


# ------------------------------------------------------------------ #
#  X-Ray Source
# ------------------------------------------------------------------ #

class XRaySourceConfig(BaseModel):
    """Configuration for the X-ray source."""
    kvp: float = Field(80.0, ge=10, le=500, description="Tube voltage in kV")
    target: str = Field("W", description="Anode target material")
    anode_angle: float = Field(12.0, ge=1, le=30, description="Anode angle in degrees")
    filtration: Dict[str, float] = Field(
        default_factory=lambda: {"Al": 2.5},
        description="Filtration materials and thicknesses in mm",
    )
    monoenergetic: bool = Field(False, description="Use monoenergetic source")
    fluence_per_mAs: float = Field(1e6, description="Fluence for monoenergetic mode")
    distance_cm: float = Field(100.0, ge=1, description="Source-to-detector distance in cm")


class SpectrumResult(BaseModel):
    """X-ray spectrum data."""
    energies_keV: List[float]
    fluence: List[float]
    mean_energy_keV: float
    total_fluence: float


# ------------------------------------------------------------------ #
#  Detector
# ------------------------------------------------------------------ #

class MaterialConfig(BaseModel):
    """Detector material configuration."""
    preset: str = Field(
        "MAPbI3",
        description="Material preset: 'MAPbI3' or 'CsPbBr3'",
    )
    # Optional overrides
    mu_e: Optional[float] = Field(None, description="Electron mobility (cm²/V·s)")
    tau_e: Optional[float] = Field(None, description="Electron lifetime (s)")
    mu_h: Optional[float] = Field(None, description="Hole mobility (cm²/V·s)")
    tau_h: Optional[float] = Field(None, description="Hole lifetime (s)")
    resistivity_ohm_cm: Optional[float] = Field(None, description="Bulk resistivity (Ω·cm)")


class DetectorConfig(BaseModel):
    """Detector configuration."""
    material: MaterialConfig = Field(default_factory=MaterialConfig)
    thickness_cm: float = Field(0.1, gt=0, description="Active layer thickness in cm")
    area_cm2: float = Field(0.04, gt=0, description="Active area in cm²")
    bias_voltage: float = Field(10.0, description="Applied bias in V")
    temperature_K: float = Field(300.0, gt=0, description="Temperature in K")


class FiguresOfMerit(BaseModel):
    """Detector figures of merit."""
    material: str
    thickness_cm: float
    area_cm2: float
    bias_voltage_V: float
    temperature_K: float
    CCE: float
    sensitivity_uC_per_Gy_cm2: float
    dark_current_A: float
    NED_Gy: float
    mu_tau_e_cm2_per_V: float
    mu_tau_h_cm2_per_V: float


# ------------------------------------------------------------------ #
#  SMU
# ------------------------------------------------------------------ #

class SMUConfigModel(BaseModel):
    """SMU configuration."""
    compliance_A: float = Field(0.1, gt=0, description="Current compliance in A")
    nplc: float = Field(1.0, gt=0, description="Integration time in NPLC")


class IVSweepRequest(BaseModel):
    """Request for an IV sweep."""
    start_V: float = Field(-5.0, description="Start voltage")
    stop_V: float = Field(5.0, description="Stop voltage")
    n_points: int = Field(101, ge=2, description="Number of points")
    dose_rate_Gy_per_s: float = Field(0.0, ge=0, description="X-ray dose rate (0 for dark)")
    energy_keV: float = Field(50.0, gt=0, description="Photon energy in keV")
    double_sweep: bool = Field(False, description="Forward + reverse sweep")


class IVCurveResult(BaseModel):
    """IV curve measurement result."""
    voltage_V: List[float]
    current_A: List[float]
    sweep_type: str
    n_points: int
    nplc: float


class BiasRequest(BaseModel):
    """Request for bias-and-measure."""
    voltage: float = Field(0.0, description="Bias voltage in V")
    duration_s: float = Field(1.0, gt=0, description="Measurement duration in s")
    sample_interval_s: float = Field(0.1, gt=0, description="Time between samples in s")
    dose_rate_Gy_per_s: float = Field(0.0, ge=0, description="X-ray dose rate")
    energy_keV: float = Field(50.0, gt=0, description="Photon energy in keV")


class BiasResult(BaseModel):
    """Bias-and-measure result."""
    time_s: List[float]
    current_A: List[float]
    voltage_V: float


# ------------------------------------------------------------------ #
#  Oscilloscope
# ------------------------------------------------------------------ #

class OscilloscopeConfigModel(BaseModel):
    """Oscilloscope configuration."""
    sample_rate_Hz: float = Field(1e6, gt=0, description="Sample rate in Hz")
    record_length: int = Field(10000, ge=100, description="Samples per capture")
    bandwidth_Hz: float = Field(500e3, gt=0, description="Analog bandwidth in Hz")
    coupling: str = Field("DC", description="AC or DC coupling")
    tia_gain_V_per_A: Optional[float] = Field(None, gt=0, description="TIA gain in V/A")


class CaptureRequest(BaseModel):
    """Request for an oscilloscope capture."""
    dose_rate_Gy_per_s: float = Field(1e-3, ge=0, description="X-ray dose rate")
    t_on: Optional[float] = Field(None, description="X-ray on time (s)")
    t_off: Optional[float] = Field(None, description="X-ray off time (s)")
    duration_s: Optional[float] = Field(None, gt=0, description="Capture duration (s)")
    energy_keV: float = Field(50.0, gt=0, description="Photon energy in keV")


class PulseCaptureRequest(BaseModel):
    """Request for a pulse capture."""
    dose_rate_Gy_per_s: float = Field(1e-3, ge=0, description="Dose rate during pulse")
    pulse_duration_s: float = Field(1e-3, gt=0, description="Pulse duration in s")
    pre_trigger_fraction: float = Field(0.1, ge=0, le=0.5)
    duration_s: Optional[float] = Field(None, gt=0, description="Total capture duration")


class AveragedCaptureRequest(BaseModel):
    """Request for averaged pulse capture (N-pulse average)."""
    dose_rate_Gy_per_s: float = Field(1e-3, ge=0, description="Dose rate during pulse")
    pulse_duration_s: float = Field(1e-3, gt=0, description="Pulse duration in s")
    n_averages: int = Field(16, ge=1, le=1024, description="Number of averages")
    pre_trigger_fraction: float = Field(0.1, ge=0, le=0.5)
    duration_s: Optional[float] = Field(None, gt=0, description="Single capture duration")


class MultiPulseCaptureRequest(BaseModel):
    """Request for multi-pulse train capture."""
    dose_rate_Gy_per_s: float = Field(1e-3, ge=0, description="Dose rate during each pulse")
    pulse_duration_s: float = Field(1e-3, gt=0, description="Duration of each pulse")
    n_pulses: int = Field(10, ge=1, le=1000, description="Number of pulses")
    repetition_rate_Hz: float = Field(100.0, gt=0, description="Pulse repetition rate in Hz")


class TemporalTraceResult(BaseModel):
    """Temporal trace result."""
    model_config = {"extra": "allow"}
    time_s: List[float]
    current_A: List[float]
    voltage_V: Optional[List[float]] = None
    sample_rate_Hz: float
    bandwidth_Hz: float
    coupling: str
    duration_s: float
    tia_gain_V_per_A: Optional[float] = None


# ------------------------------------------------------------------ #
#  Noise
# ------------------------------------------------------------------ #

class NoiseSpectrumRequest(BaseModel):
    """Request for noise spectral density."""
    f_start: float = Field(1.0, gt=0, description="Start frequency in Hz")
    f_stop: float = Field(1e6, gt=0, description="Stop frequency in Hz")
    n_points: int = Field(200, ge=10, description="Number of frequency points")
    signal_current: float = Field(0.0, ge=0, description="Signal current for total noise")


class NoiseSpectrumResult(BaseModel):
    """Noise spectral density result."""
    frequency_Hz: List[float]
    noise_spectral_density_A2_per_Hz: List[float]
