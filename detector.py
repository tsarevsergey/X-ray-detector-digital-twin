"""
Detector Module
===============
Top-level PerovskiteDetector object composing all physics sub-models into a
single interface for simulating a perovskite X-ray detector.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Tuple

from detector_material import PerovskiteMaterial, MAPbI3
from xray_source import XRaySource
from charge_transport import (
    hecht_cce_bipolar,
    sensitivity,
    photocurrent,
    iv_curve_dark,
    iv_curve_light,
)
from noise_model import (
    dark_current,
    total_noise_rms,
    noise_equivalent_dose,
    signal_to_noise,
    noise_spectral_density,
)
from temporal_response import (
    TemporalConfig,
    temporal_config_from_material,
    step_response,
    pulse_response,
    step_off_response,
    extract_rise_time,
    extract_fall_time,
    add_noise_to_trace,
)


@dataclass
class PerovskiteDetector:
    """
    A complete perovskite X-ray detector digital twin.

    Combines material properties, charge transport, noise, and temporal
    response into a single object that can be driven by virtual instruments.

    Parameters
    ----------
    material : PerovskiteMaterial
        Detector material (default: MAPbI₃ single crystal).
    thickness_cm : float
        Active layer thickness in cm (default: 0.1 cm = 1 mm).
    area_cm2 : float
        Active area in cm² (default: 0.04 cm² = 2mm × 2mm).
    bias_voltage : float
        Applied bias voltage in V (default: 10 V).
    temperature_K : float
        Operating temperature in K (default: 300 K).
    """

    material: PerovskiteMaterial = field(default_factory=lambda: MAPbI3)
    thickness_cm: float = 0.1
    area_cm2: float = 0.04
    bias_voltage: float = 10.0
    temperature_K: float = 300.0

    # Internal state
    _temporal_config: Optional[TemporalConfig] = field(
        default=None, init=False, repr=False
    )
    _rng: np.random.Generator = field(
        default_factory=np.random.default_rng, init=False, repr=False
    )

    def __post_init__(self):
        self._update_temporal_config()

    def _update_temporal_config(self):
        """Recompute temporal configuration from current state."""
        self._temporal_config = temporal_config_from_material(
            self.material, self.bias_voltage, self.thickness_cm
        )

    # ------------------------------------------------------------------ #
    #  Configuration methods
    # ------------------------------------------------------------------ #

    def set_bias(self, voltage: float):
        """Set bias voltage and update temporal parameters."""
        self.bias_voltage = voltage
        self._update_temporal_config()

    def set_temperature(self, temperature_K: float):
        """Set operating temperature."""
        self.temperature_K = temperature_K

    def set_material(self, material: PerovskiteMaterial):
        """Replace detector material and update all derived quantities."""
        self.material = material
        self._update_temporal_config()

    def set_geometry(self, thickness_cm: float = None, area_cm2: float = None):
        """Update detector geometry."""
        if thickness_cm is not None:
            self.thickness_cm = thickness_cm
        if area_cm2 is not None:
            self.area_cm2 = area_cm2
        self._update_temporal_config()

    # ------------------------------------------------------------------ #
    #  Steady-state characteristics
    # ------------------------------------------------------------------ #

    def get_cce(self, voltage: float = None) -> float:
        """Charge Collection Efficiency at given (or current) bias."""
        V = voltage if voltage is not None else self.bias_voltage
        return hecht_cce_bipolar(
            V, self.material.mu_tau_e, self.material.mu_tau_h, self.thickness_cm
        )

    def get_sensitivity(self, voltage: float = None, energy_keV: float = 50.0) -> float:
        """X-ray sensitivity in µC/(Gy·cm²)."""
        V = voltage if voltage is not None else self.bias_voltage
        return sensitivity(self.material, V, self.thickness_cm, energy_keV)

    def get_dark_current(self, voltage: float = None) -> float:
        """Dark current in Amperes."""
        V = voltage if voltage is not None else self.bias_voltage
        return dark_current(
            self.material, V, self.thickness_cm, self.area_cm2, self.temperature_K
        )

    def get_photocurrent(
        self,
        dose_rate_Gy_per_s: float,
        energy_keV: float = 50.0,
        voltage: float = None,
    ) -> float:
        """Photocurrent in Amperes."""
        V = voltage if voltage is not None else self.bias_voltage
        return photocurrent(
            self.material, V, self.thickness_cm, self.area_cm2,
            dose_rate_Gy_per_s, energy_keV,
        )

    def get_noise_rms(
        self,
        bandwidth_Hz: float = 1000.0,
        signal_current: float = 0.0,
    ) -> float:
        """Total RMS noise current in A."""
        return total_noise_rms(
            self.material, self.bias_voltage, self.thickness_cm, self.area_cm2,
            bandwidth_Hz, self.temperature_K, signal_current,
        )

    def get_snr(
        self,
        dose_rate_Gy_per_s: float,
        bandwidth_Hz: float = 1000.0,
        energy_keV: float = 50.0,
    ) -> float:
        """Signal-to-noise ratio at a given dose rate."""
        I_signal = self.get_photocurrent(dose_rate_Gy_per_s, energy_keV)
        I_noise = self.get_noise_rms(bandwidth_Hz, I_signal)
        return signal_to_noise(I_signal, I_noise)

    def get_ned(
        self,
        bandwidth_Hz: float = 1000.0,
        energy_keV: float = 50.0,
    ) -> float:
        """Noise-Equivalent Dose in Gy."""
        S = self.get_sensitivity(energy_keV=energy_keV)
        return noise_equivalent_dose(
            self.material, self.bias_voltage, self.thickness_cm, self.area_cm2,
            bandwidth_Hz, S, self.temperature_K,
        )

    def get_noise_spectrum(
        self,
        frequencies: np.ndarray,
        signal_current: float = 0.0,
    ) -> np.ndarray:
        """Noise spectral density S_I(f) in A²/Hz."""
        return noise_spectral_density(
            self.material, self.bias_voltage, self.thickness_cm, self.area_cm2,
            frequencies, self.temperature_K, signal_current,
        )

    def get_figures_of_merit(self, energy_keV: float = 50.0) -> Dict[str, Any]:
        """
        Compute and return all key figures of merit as a dictionary.
        """
        S = self.get_sensitivity(energy_keV=energy_keV)
        return {
            "material": self.material.name,
            "thickness_cm": self.thickness_cm,
            "area_cm2": self.area_cm2,
            "bias_voltage_V": self.bias_voltage,
            "temperature_K": self.temperature_K,
            "CCE": self.get_cce(),
            "sensitivity_uC_per_Gy_cm2": S,
            "dark_current_A": self.get_dark_current(),
            "NED_Gy": self.get_ned(energy_keV=energy_keV),
            "mu_tau_e_cm2_per_V": self.material.mu_tau_e,
            "mu_tau_h_cm2_per_V": self.material.mu_tau_h,
        }

    # ------------------------------------------------------------------ #
    #  IV curve generation
    # ------------------------------------------------------------------ #

    def iv_curve(
        self,
        v_start: float = -5.0,
        v_stop: float = 5.0,
        n_points: int = 101,
        dose_rate_Gy_per_s: float = 0.0,
        energy_keV: float = 50.0,
        add_noise: bool = True,
        nplc: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate an IV curve (dark or under illumination).

        Parameters
        ----------
        v_start, v_stop : float
            Voltage sweep range in V.
        n_points : int
            Number of measurement points.
        dose_rate_Gy_per_s : float
            X-ray dose rate. Use 0 for dark IV.
        energy_keV : float
            Effective photon energy.
        add_noise : bool
            Whether to add measurement noise.
        nplc : float
            Number of Power Line Cycles for integration (affects noise level).

        Returns
        -------
        voltages : np.ndarray
        currents : np.ndarray
        """
        voltages = np.linspace(v_start, v_stop, n_points)

        if dose_rate_Gy_per_s <= 0:
            currents = iv_curve_dark(
                self.material, self.thickness_cm, self.area_cm2,
                voltages, self.temperature_K,
            )
        else:
            currents = iv_curve_light(
                self.material, self.thickness_cm, self.area_cm2,
                voltages, dose_rate_Gy_per_s, energy_keV, self.temperature_K,
            )

        if add_noise:
            # Noise level inversely proportional to sqrt(NPLC)
            # At NPLC=1 (50/60 Hz), bandwidth ≈ 50 Hz
            bw = 50.0 / nplc  # effective bandwidth
            for i, v in enumerate(voltages):
                noise = total_noise_rms(
                    self.material, v, self.thickness_cm, self.area_cm2,
                    bw, self.temperature_K, abs(currents[i]),
                )
                currents[i] += self._rng.normal(0, noise)

        return voltages, currents

    # ------------------------------------------------------------------ #
    #  Temporal response
    # ------------------------------------------------------------------ #

    def temporal_trace(
        self,
        t_array: np.ndarray,
        dose_rate_Gy_per_s: float,
        energy_keV: float = 50.0,
        t_on: float = 0.0,
        t_off: float = None,
        add_noise: bool = True,
        bandwidth_Hz: float = 1e6,
    ) -> np.ndarray:
        """
        Generate a temporal current trace for X-ray exposure.

        Parameters
        ----------
        t_array : np.ndarray
            Time points in seconds.
        dose_rate_Gy_per_s : float
            X-ray dose rate during 'on' period.
        energy_keV : float
            Effective photon energy.
        t_on : float
            Time when X-ray turns on (s).
        t_off : float or None
            Time when X-ray turns off. None = stays on.
        add_noise : bool
            Whether to add temporal noise.
        bandwidth_Hz : float
            Measurement bandwidth for noise calculation.

        Returns
        -------
        np.ndarray
            Current at each time point in A.
        """
        I_ss = self.get_photocurrent(dose_rate_Gy_per_s, energy_keV)
        I_dark = self.get_dark_current()
        config = self._temporal_config

        if t_off is None:
            # Step on only
            signal = step_response(I_ss, t_array, t_on, config)
        else:
            # Pulse: on then off
            signal = pulse_response(
                I_ss, t_array, t_on, t_off - t_on, config
            )

        # Add dark current baseline
        total_current = I_dark + signal

        if add_noise:
            noise_rms = self.get_noise_rms(bandwidth_Hz, I_ss)
            total_current = add_noise_to_trace(total_current, noise_rms, self._rng)

        return total_current

    def expose(
        self,
        xray_source: XRaySource,
        dose_rate_Gy_per_s: float,
        duration_s: float,
        sample_rate_Hz: float = 1e6,
        add_noise: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate continuous X-ray exposure and return time-resolved current.

        Parameters
        ----------
        xray_source : XRaySource
            Configured X-ray source.
        dose_rate_Gy_per_s : float
            Dose rate at the detector.
        duration_s : float
            Total exposure duration in seconds.
        sample_rate_Hz : float
            Sampling rate for the output trace.
        add_noise : bool
            Whether to add noise.

        Returns
        -------
        t_array : np.ndarray
            Time points in s.
        current : np.ndarray
            Current trace in A.
        """
        n_samples = int(duration_s * sample_rate_Hz)
        t_array = np.linspace(0, duration_s, n_samples)
        energy_keV = xray_source.get_mean_energy()

        current = self.temporal_trace(
            t_array, dose_rate_Gy_per_s, energy_keV,
            t_on=0.0, t_off=None, add_noise=add_noise,
            bandwidth_Hz=sample_rate_Hz / 2.0,
        )

        return t_array, current
