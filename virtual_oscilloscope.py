"""
Virtual Oscilloscope Module
============================
Emulates a digital oscilloscope for capturing temporal current/voltage traces
from the perovskite detector digital twin.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Tuple

from detector import PerovskiteDetector
from xray_source import XRaySource


@dataclass
class OscilloscopeConfig:
    """Oscilloscope measurement configuration."""
    sample_rate_Hz: float = 1e6       # samples per second
    record_length: int = 10000        # number of samples per capture
    bandwidth_Hz: float = 500e3       # analog bandwidth in Hz
    coupling: str = "DC"              # "AC" or "DC"
    trigger_level_A: float = 0.0      # trigger level in A
    trigger_edge: str = "rising"      # "rising" or "falling"
    trigger_mode: str = "auto"        # "auto", "normal", "single"
    vertical_scale_A: float = 1e-6    # V/div equivalent (for display only)
    input_impedance_ohm: float = 1e6  # input impedance
    tia_gain_V_per_A: float = 1e6     # transimpedance amplifier gain (V/A)


@dataclass
class VirtualOscilloscope:
    """
    Virtual Oscilloscope.

    Captures time-resolved current traces from the detector,
    simulating the behavior of a real digital oscilloscope.

    Parameters
    ----------
    detector : PerovskiteDetector
        The detector to measure.
    config : OscilloscopeConfig
        Oscilloscope settings.
    """

    detector: PerovskiteDetector
    config: OscilloscopeConfig = field(default_factory=OscilloscopeConfig)

    # State
    _traces: List[Dict[str, Any]] = field(
        default_factory=list, init=False, repr=False
    )

    # ------------------------------------------------------------------ #
    #  Configuration helpers
    # ------------------------------------------------------------------ #

    def set_sample_rate(self, rate_Hz: float):
        """Set sample rate in Hz."""
        self.config.sample_rate_Hz = rate_Hz

    def set_record_length(self, n_samples: int):
        """Set record length (number of samples per capture)."""
        self.config.record_length = n_samples

    def set_bandwidth(self, bw_Hz: float):
        """Set analog bandwidth in Hz."""
        self.config.bandwidth_Hz = bw_Hz

    def set_coupling(self, mode: str):
        """Set coupling mode: 'AC' or 'DC'."""
        if mode.upper() not in ("AC", "DC"):
            raise ValueError("Coupling must be 'AC' or 'DC'.")
        self.config.coupling = mode.upper()

    def set_tia_gain(self, gain_V_per_A: float):
        """Set transimpedance amplifier gain in V/A."""
        if gain_V_per_A <= 0:
            raise ValueError("TIA gain must be positive.")
        self.config.tia_gain_V_per_A = gain_V_per_A

    def set_trigger(self, level_A: float = None, edge: str = None, mode: str = None):
        """Configure trigger."""
        if level_A is not None:
            self.config.trigger_level_A = level_A
        if edge is not None:
            if edge not in ("rising", "falling"):
                raise ValueError("Edge must be 'rising' or 'falling'.")
            self.config.trigger_edge = edge
        if mode is not None:
            if mode not in ("auto", "normal", "single"):
                raise ValueError("Mode must be 'auto', 'normal', or 'single'.")
            self.config.trigger_mode = mode

    # ------------------------------------------------------------------ #
    #  Capture functions
    # ------------------------------------------------------------------ #

    def capture(
        self,
        xray_source: Optional[XRaySource] = None,
        dose_rate_Gy_per_s: float = 0.0,
        t_on: float = None,
        t_off: float = None,
        duration_s: float = None,
    ) -> Dict[str, Any]:
        """
        Capture a temporal trace.

        Parameters
        ----------
        xray_source : XRaySource, optional
            X-ray source (used for mean energy calculation).
        dose_rate_Gy_per_s : float
            X-ray dose rate during 'on' period.
        t_on : float, optional
            X-ray turn-on time within the capture window (s).
            Default: 10% of capture duration.
        t_off : float, optional
            X-ray turn-off time (s). None = stays on for rest of capture.
        duration_s : float, optional
            Override capture duration (otherwise computed from config).

        Returns
        -------
        dict
            {
                "time_s": [...],
                "current_A": [...],
                "sample_rate_Hz": float,
                "bandwidth_Hz": float,
                "coupling": str,
                "duration_s": float,
            }
        """
        if duration_s is None:
            duration_s = self.config.record_length / self.config.sample_rate_Hz

        n_samples = int(duration_s * self.config.sample_rate_Hz)
        t_array = np.linspace(0, duration_s, n_samples)

        if t_on is None:
            t_on = 0.1 * duration_s

        energy_keV = 50.0
        if xray_source is not None:
            energy_keV = xray_source.get_mean_energy()

        # Generate temporal trace from detector
        current = self.detector.temporal_trace(
            t_array,
            dose_rate_Gy_per_s=dose_rate_Gy_per_s,
            energy_keV=energy_keV,
            t_on=t_on,
            t_off=t_off,
            add_noise=True,
            bandwidth_Hz=min(self.config.bandwidth_Hz, self.config.sample_rate_Hz / 2),
        )

        # Apply bandwidth limitation (low-pass filter)
        current = self._apply_bandwidth(current, self.config.sample_rate_Hz)

        # Apply AC coupling if selected
        if self.config.coupling == "AC":
            current = current - np.mean(current)

        # TIA: convert current to voltage (what the real scope measures)
        voltage = current * self.config.tia_gain_V_per_A

        result = {
            "time_s": t_array.tolist(),
            "current_A": current.tolist(),
            "voltage_V": voltage.tolist(),
            "sample_rate_Hz": self.config.sample_rate_Hz,
            "bandwidth_Hz": self.config.bandwidth_Hz,
            "coupling": self.config.coupling,
            "duration_s": duration_s,
            "tia_gain_V_per_A": self.config.tia_gain_V_per_A,
        }

        self._traces.append(result)
        return result

    def capture_pulse(
        self,
        xray_source: Optional[XRaySource] = None,
        dose_rate_Gy_per_s: float = 1e-3,
        pulse_duration_s: float = 1e-3,
        pre_trigger_fraction: float = 0.1,
        duration_s: float = None,
    ) -> Dict[str, Any]:
        """
        Capture a single X-ray pulse response.

        Parameters
        ----------
        xray_source : XRaySource, optional
        dose_rate_Gy_per_s : float
            Dose rate during pulse.
        pulse_duration_s : float
            Pulse duration.
        pre_trigger_fraction : float
            Fraction of record before pulse starts (for pre-trigger view).
        duration_s : float, optional
            Total capture duration.

        Returns
        -------
        dict
            Same format as capture().
        """
        if duration_s is None:
            # Capture enough to see rise + pulse + decay
            duration_s = pulse_duration_s * 5.0

        t_on = duration_s * pre_trigger_fraction
        t_off = t_on + pulse_duration_s

        return self.capture(
            xray_source=xray_source,
            dose_rate_Gy_per_s=dose_rate_Gy_per_s,
            t_on=t_on,
            t_off=t_off,
            duration_s=duration_s,
        )

    def capture_dark(self, duration_s: float = None) -> Dict[str, Any]:
        """
        Capture a dark (no X-ray) trace for noise analysis.

        Returns
        -------
        dict
            Same format as capture().
        """
        if duration_s is None:
            duration_s = self.config.record_length / self.config.sample_rate_Hz

        n_samples = int(duration_s * self.config.sample_rate_Hz)
        t_array = np.linspace(0, duration_s, n_samples)

        I_dark = self.detector.get_dark_current()
        bw = min(self.config.bandwidth_Hz, self.config.sample_rate_Hz / 2)
        noise_rms = self.detector.get_noise_rms(bw)

        current = I_dark + np.random.normal(0, noise_rms, size=n_samples)

        if self.config.coupling == "AC":
            current = current - np.mean(current)

        result = {
            "time_s": t_array.tolist(),
            "current_A": current.tolist(),
            "voltage_V": (current * self.config.tia_gain_V_per_A).tolist(),
            "sample_rate_Hz": self.config.sample_rate_Hz,
            "bandwidth_Hz": self.config.bandwidth_Hz,
            "coupling": self.config.coupling,
            "duration_s": duration_s,
            "tia_gain_V_per_A": self.config.tia_gain_V_per_A,
        }

        self._traces.append(result)
        return result

    def capture_averaged(
        self,
        xray_source: Optional[XRaySource] = None,
        dose_rate_Gy_per_s: float = 1e-3,
        pulse_duration_s: float = 1e-3,
        pre_trigger_fraction: float = 0.1,
        n_averages: int = 16,
        duration_s: float = None,
    ) -> Dict[str, Any]:
        """
        Capture N single pulses and return averaged trace.

        Averaging reduces noise by √N while preserving the signal shape.

        Parameters
        ----------
        n_averages : int
            Number of captures to average (noise reduction = √n_averages).
        (other parameters same as capture_pulse)

        Returns
        -------
        dict
            Same format as capture(), plus 'n_averages' key.
        """
        if duration_s is None:
            duration_s = pulse_duration_s * 5.0

        if duration_s is None:
            duration_s = pulse_duration_s * 5.0

        t_on = duration_s * pre_trigger_fraction
        t_off = t_on + pulse_duration_s

        n_samples = int(duration_s * self.config.sample_rate_Hz)
        accumulated = np.zeros(n_samples)

        for _ in range(n_averages):
            single = self.capture(
                xray_source=xray_source,
                dose_rate_Gy_per_s=dose_rate_Gy_per_s,
                t_on=t_on,
                t_off=t_off,
                duration_s=duration_s,
            )
            accumulated += np.array(single["current_A"])
            # Remove from traces list (we only want the averaged result)
            if self._traces:
                self._traces.pop()

        averaged = accumulated / n_averages
        t_array = np.linspace(0, duration_s, n_samples)

        voltage = averaged * self.config.tia_gain_V_per_A

        result = {
            "time_s": t_array.tolist(),
            "current_A": averaged.tolist(),
            "voltage_V": voltage.tolist(),
            "sample_rate_Hz": self.config.sample_rate_Hz,
            "bandwidth_Hz": self.config.bandwidth_Hz,
            "coupling": self.config.coupling,
            "duration_s": duration_s,
            "n_averages": n_averages,
            "tia_gain_V_per_A": self.config.tia_gain_V_per_A,
        }

        self._traces.append(result)
        return result

    def capture_multi_pulse(
        self,
        xray_source: Optional[XRaySource] = None,
        dose_rate_Gy_per_s: float = 1e-3,
        pulse_duration_s: float = 1e-3,
        n_pulses: int = 10,
        repetition_rate_Hz: float = 100.0,
    ) -> Dict[str, Any]:
        """
        Capture a long trace containing multiple repeating X-ray pulses.

        Useful for FFT analysis, averaging in post-processing, and
        persistence measurements.

        Parameters
        ----------
        dose_rate_Gy_per_s : float
            Dose rate during each pulse.
        pulse_duration_s : float
            Duration of each X-ray pulse.
        n_pulses : int
            Number of pulses in the train.
        repetition_rate_Hz : float
            Pulse repetition rate (Hz).

        Returns
        -------
        dict
            Same format as capture(), plus 'n_pulses' and
            'repetition_rate_Hz' keys.
        """
        period_s = 1.0 / repetition_rate_Hz
        total_duration = period_s * n_pulses + period_s * 0.5  # extra half period for settling

        n_samples = int(total_duration * self.config.sample_rate_Hz)
        t_array = np.linspace(0, total_duration, n_samples)

        energy_keV = 50.0
        if xray_source is not None:
            energy_keV = xray_source.get_mean_energy()

        # Build the multi-pulse signal by superposition
        I_ss = self.detector.get_photocurrent(dose_rate_Gy_per_s, energy_keV)
        I_dark = self.detector.get_dark_current()
        config = self.detector._temporal_config

        from temporal_response import pulse_response

        signal = np.zeros(n_samples, dtype=float)
        for i in range(n_pulses):
            t_on_i = period_s * 0.25 + i * period_s  # start after 25% of first period
            pulse_sig = pulse_response(I_ss, t_array, t_on_i, pulse_duration_s, config)
            signal += pulse_sig

        total_current = I_dark + signal

        # Add noise
        bw = min(self.config.bandwidth_Hz, self.config.sample_rate_Hz / 2)
        noise_rms = self.detector.get_noise_rms(bw, I_ss)
        total_current += np.random.normal(0, noise_rms, size=n_samples)

        # Apply bandwidth filter
        total_current = self._apply_bandwidth(total_current, self.config.sample_rate_Hz)

        # AC coupling
        if self.config.coupling == "AC":
            total_current = total_current - np.mean(total_current)

        voltage = total_current * self.config.tia_gain_V_per_A

        result = {
            "time_s": t_array.tolist(),
            "current_A": total_current.tolist(),
            "voltage_V": voltage.tolist(),
            "sample_rate_Hz": self.config.sample_rate_Hz,
            "bandwidth_Hz": self.config.bandwidth_Hz,
            "coupling": self.config.coupling,
            "duration_s": total_duration,
            "n_pulses": n_pulses,
            "repetition_rate_Hz": repetition_rate_Hz,
            "tia_gain_V_per_A": self.config.tia_gain_V_per_A,
        }

        self._traces.append(result)
        return result


    # ------------------------------------------------------------------ #
    #  Signal processing
    # ------------------------------------------------------------------ #

    def _apply_bandwidth(
        self, signal: np.ndarray, sample_rate: float
    ) -> np.ndarray:
        """
        Apply bandwidth limitation via simple first-order RC low-pass filter.
        """
        nyquist = sample_rate / 2.0
        cutoff_normalized = self.config.bandwidth_Hz / nyquist

        if cutoff_normalized >= 1.0:
            return signal  # No filtering needed

        # Simple exponential moving average approximation
        alpha = 2.0 * np.pi * self.config.bandwidth_Hz / sample_rate
        alpha = min(alpha, 1.0)

        filtered = np.zeros_like(signal)
        filtered[0] = signal[0]
        for i in range(1, len(signal)):
            filtered[i] = alpha * signal[i] + (1 - alpha) * filtered[i - 1]

        return filtered

    # ------------------------------------------------------------------ #
    #  Utilities
    # ------------------------------------------------------------------ #

    def get_traces(self) -> List[Dict[str, Any]]:
        """Return all captured traces."""
        return self._traces

    def clear_traces(self):
        """Clear trace history."""
        self._traces.clear()

    @property
    def status(self) -> Dict[str, Any]:
        """Current oscilloscope state."""
        return {
            "sample_rate_Hz": self.config.sample_rate_Hz,
            "bandwidth_Hz": self.config.bandwidth_Hz,
            "record_length": self.config.record_length,
            "coupling": self.config.coupling,
            "trigger_level_A": self.config.trigger_level_A,
            "trigger_edge": self.config.trigger_edge,
            "trigger_mode": self.config.trigger_mode,
            "n_stored_traces": len(self._traces),
        }
