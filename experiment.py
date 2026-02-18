"""
Experiment Orchestrator
=======================
Pre-built characterization protocols that combine the virtual instruments
to run standard detector measurements.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple

from detector import PerovskiteDetector
from xray_source import XRaySource
from virtual_smu import VirtualSMU, SMUConfig
from virtual_oscilloscope import VirtualOscilloscope, OscilloscopeConfig


@dataclass
class ExperimentResult:
    """Container for experiment results."""
    name: str
    parameters: Dict[str, Any]
    data: Dict[str, Any]
    figures_of_merit: Dict[str, Any] = field(default_factory=dict)


class ExperimentRunner:
    """
    Orchestrates standard characterization experiments on a detector digital twin.

    Parameters
    ----------
    detector : PerovskiteDetector
        The detector under test.
    xray_source : XRaySource
        The X-ray source for illumination experiments.
    """

    def __init__(
        self,
        detector: PerovskiteDetector,
        xray_source: XRaySource = None,
    ):
        self.detector = detector
        self.xray_source = xray_source or XRaySource(kvp=80, monoenergetic=True)
        self.smu = VirtualSMU(detector)
        self.scope = VirtualOscilloscope(detector)
        self.results: List[ExperimentResult] = []

    # ------------------------------------------------------------------ #
    #  Standard experiments
    # ------------------------------------------------------------------ #

    def dark_iv(
        self,
        v_start: float = -10.0,
        v_stop: float = 10.0,
        n_points: int = 201,
        nplc: float = 1.0,
    ) -> ExperimentResult:
        """
        Dark IV curve characterization.

        Returns IV sweep data and extracted dark current at operating bias.
        """
        self.smu.config.nplc = nplc
        data = self.smu.sweep_iv(
            start_V=v_start, stop_V=v_stop, n_points=n_points,
            dose_rate_Gy_per_s=0.0,
        )

        result = ExperimentResult(
            name="Dark IV",
            parameters={
                "v_start": v_start,
                "v_stop": v_stop,
                "n_points": n_points,
                "nplc": nplc,
            },
            data=data,
            figures_of_merit={
                "dark_current_at_bias_A": self.detector.get_dark_current(),
            },
        )
        self.results.append(result)
        return result

    def light_iv(
        self,
        v_start: float = -10.0,
        v_stop: float = 10.0,
        n_points: int = 201,
        dose_rate_Gy_per_s: float = 1e-3,
        nplc: float = 1.0,
    ) -> ExperimentResult:
        """
        IV curve under X-ray illumination.

        Returns IV data and sensitivity at the operating bias.
        """
        energy_keV = self.xray_source.get_mean_energy()
        self.smu.config.nplc = nplc

        data = self.smu.sweep_iv(
            start_V=v_start, stop_V=v_stop, n_points=n_points,
            dose_rate_Gy_per_s=dose_rate_Gy_per_s,
            energy_keV=energy_keV,
        )

        result = ExperimentResult(
            name="Light IV",
            parameters={
                "v_start": v_start,
                "v_stop": v_stop,
                "n_points": n_points,
                "dose_rate_Gy_per_s": dose_rate_Gy_per_s,
                "energy_keV": energy_keV,
                "nplc": nplc,
            },
            data=data,
            figures_of_merit={
                "sensitivity_uC_per_Gy_cm2": self.detector.get_sensitivity(
                    energy_keV=energy_keV
                ),
                "photocurrent_A": self.detector.get_photocurrent(
                    dose_rate_Gy_per_s, energy_keV
                ),
                "CCE": self.detector.get_cce(),
            },
        )
        self.results.append(result)
        return result

    def sensitivity_vs_voltage(
        self,
        voltages: List[float] = None,
        energy_keV: float = 50.0,
    ) -> ExperimentResult:
        """
        Measure sensitivity as a function of bias voltage.

        Useful for extracting µτ product via Hecht equation fitting.
        """
        if voltages is None:
            voltages = np.linspace(0.1, 100, 50).tolist()

        sensitivities = []
        cce_values = []
        for v in voltages:
            sensitivities.append(
                self.detector.get_sensitivity(voltage=v, energy_keV=energy_keV)
            )
            cce_values.append(self.detector.get_cce(voltage=v))

        result = ExperimentResult(
            name="Sensitivity vs Voltage",
            parameters={"voltages_V": voltages, "energy_keV": energy_keV},
            data={
                "voltage_V": voltages,
                "sensitivity_uC_per_Gy_cm2": sensitivities,
                "CCE": cce_values,
            },
            figures_of_merit={
                "mu_tau_e_cm2_per_V": self.detector.material.mu_tau_e,
                "mu_tau_h_cm2_per_V": self.detector.material.mu_tau_h,
            },
        )
        self.results.append(result)
        return result

    def temporal_response(
        self,
        dose_rate_Gy_per_s: float = 1e-3,
        pulse_duration_s: float = 1e-3,
        sample_rate_Hz: float = 1e6,
        duration_s: float = None,
    ) -> ExperimentResult:
        """
        Measure temporal response to an X-ray pulse.

        Extracts rise and fall times.
        """
        self.scope.set_sample_rate(sample_rate_Hz)

        data = self.scope.capture_pulse(
            xray_source=self.xray_source,
            dose_rate_Gy_per_s=dose_rate_Gy_per_s,
            pulse_duration_s=pulse_duration_s,
            duration_s=duration_s,
        )

        # Extract rise and fall times from the trace
        from temporal_response import extract_rise_time, extract_fall_time
        t = np.array(data["time_s"])
        I = np.array(data["current_A"])

        rise_time = extract_rise_time(t, I)
        fall_time = extract_fall_time(t, I)

        result = ExperimentResult(
            name="Temporal Response",
            parameters={
                "dose_rate_Gy_per_s": dose_rate_Gy_per_s,
                "pulse_duration_s": pulse_duration_s,
                "sample_rate_Hz": sample_rate_Hz,
            },
            data=data,
            figures_of_merit={
                "rise_time_s": rise_time,
                "fall_time_s": fall_time,
            },
        )
        self.results.append(result)
        return result

    def noise_analysis(
        self,
        f_start: float = 1.0,
        f_stop: float = 1e6,
        n_points: int = 200,
    ) -> ExperimentResult:
        """
        Noise spectral density analysis.

        Computes noise spectrum and dark noise trace.
        """
        frequencies = np.logspace(
            np.log10(f_start), np.log10(f_stop), n_points
        )

        noise_psd = self.detector.get_noise_spectrum(frequencies)

        # Also capture a dark trace for time-domain noise
        dark_trace = self.scope.capture_dark()

        result = ExperimentResult(
            name="Noise Analysis",
            parameters={
                "f_start_Hz": f_start,
                "f_stop_Hz": f_stop,
                "n_points": n_points,
            },
            data={
                "frequency_Hz": frequencies.tolist(),
                "noise_psd_A2_per_Hz": noise_psd.tolist(),
                "dark_trace": dark_trace,
            },
            figures_of_merit={
                "dark_current_A": self.detector.get_dark_current(),
                "noise_rms_1kHz_A": self.detector.get_noise_rms(1000.0),
                "NED_Gy": self.detector.get_ned(),
            },
        )
        self.results.append(result)
        return result

    def dose_rate_response(
        self,
        dose_rates: List[float] = None,
        energy_keV: float = 50.0,
    ) -> ExperimentResult:
        """
        Measure photocurrent vs dose rate (linearity / LDR characterization).
        """
        if dose_rates is None:
            dose_rates = np.logspace(-9, -1, 50).tolist()  # nGy/s to 100 mGy/s

        currents = []
        snr_values = []
        for dr in dose_rates:
            I = self.detector.get_photocurrent(dr, energy_keV)
            currents.append(I)
            snr = self.detector.get_snr(dr, energy_keV=energy_keV)
            snr_values.append(snr)

        result = ExperimentResult(
            name="Dose Rate Response",
            parameters={"dose_rates_Gy_per_s": dose_rates, "energy_keV": energy_keV},
            data={
                "dose_rate_Gy_per_s": dose_rates,
                "photocurrent_A": currents,
                "SNR": snr_values,
            },
            figures_of_merit={
                "dynamic_range_decades": np.log10(
                    max(dose_rates) / min(dose_rates)
                ) if dose_rates else 0,
            },
        )
        self.results.append(result)
        return result

    def full_characterization(
        self,
        dose_rate_Gy_per_s: float = 1e-3,
    ) -> List[ExperimentResult]:
        """
        Run a complete characterization suite: dark IV, light IV,
        sensitivity vs voltage, temporal response, noise, and dose linearity.
        """
        results = [
            self.dark_iv(),
            self.light_iv(dose_rate_Gy_per_s=dose_rate_Gy_per_s),
            self.sensitivity_vs_voltage(),
            self.temporal_response(dose_rate_Gy_per_s=dose_rate_Gy_per_s),
            self.noise_analysis(),
            self.dose_rate_response(),
        ]
        return results
