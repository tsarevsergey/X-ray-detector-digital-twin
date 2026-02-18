"""
Virtual SMU Module
==================
Emulates a Source Measure Unit (e.g., Keithley 2400 / Keysight B2901) for
electrical characterization of the perovskite detector digital twin.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple

from detector import PerovskiteDetector


@dataclass
class SMUConfig:
    """SMU measurement configuration."""
    compliance_A: float = 0.1      # current compliance in A
    compliance_V: float = 200.0    # voltage compliance in V
    nplc: float = 1.0              # integration time in power-line cycles
    four_wire: bool = False        # 4-wire sensing
    auto_range: bool = True        # auto-range current measurement


@dataclass
class VirtualSMU:
    """
    Virtual Source Measure Unit.

    Wraps a PerovskiteDetector and provides measurement functions
    analogous to a real SMU.

    Parameters
    ----------
    detector : PerovskiteDetector
        The detector to measure.
    config : SMUConfig
        Measurement configuration.
    """

    detector: PerovskiteDetector
    config: SMUConfig = field(default_factory=SMUConfig)

    # Internal state
    _output_on: bool = field(default=False, init=False)
    _voltage: float = field(default=0.0, init=False)
    _current: float = field(default=0.0, init=False)
    _measurement_log: List[Dict[str, Any]] = field(
        default_factory=list, init=False, repr=False
    )

    # ------------------------------------------------------------------ #
    #  Output control
    # ------------------------------------------------------------------ #

    def output_on(self):
        """Enable SMU output."""
        self._output_on = True

    def output_off(self):
        """Disable SMU output and reset to 0 V."""
        self._output_on = False
        self._voltage = 0.0
        self._current = 0.0

    # ------------------------------------------------------------------ #
    #  Source functions
    # ------------------------------------------------------------------ #

    def set_voltage(self, voltage: float) -> float:
        """
        Set source voltage and measure resulting current.

        Parameters
        ----------
        voltage : float
            Source voltage in V.

        Returns
        -------
        float
            Measured current in A.
        """
        self._voltage = voltage
        if not self._output_on:
            self.output_on()

        # Get detector response at this voltage
        self.detector.set_bias(voltage)
        I_dark = self.detector.get_dark_current(voltage)

        # Add measurement noise based on NPLC
        bw = 50.0 / self.config.nplc
        noise = self.detector.get_noise_rms(bw)
        I_measured = I_dark + np.random.normal(0, noise)

        # Apply compliance
        I_measured = np.clip(
            I_measured, -self.config.compliance_A, self.config.compliance_A
        )

        self._current = I_measured
        self._log_measurement(voltage, I_measured, mode="voltage_source")
        return float(I_measured)

    def set_current(self, current: float) -> float:
        """
        Set source current and measure resulting voltage.

        Simplified model: V = I · R_detector.

        Parameters
        ----------
        current : float
            Source current in A.

        Returns
        -------
        float
            Measured voltage in V.
        """
        self._current = current
        if not self._output_on:
            self.output_on()

        R = (
            self.detector.material.resistivity_ohm_cm
            * self.detector.thickness_cm
            / self.detector.area_cm2
        )
        V_measured = current * R

        # Apply compliance
        V_measured = np.clip(
            V_measured, -self.config.compliance_V, self.config.compliance_V
        )

        self._voltage = V_measured
        self._log_measurement(V_measured, current, mode="current_source")
        return float(V_measured)

    def measure_current(self) -> float:
        """Measure current at current bias point."""
        return self.set_voltage(self._voltage)

    def measure_voltage(self) -> float:
        """Read the voltage at current state."""
        return float(self._voltage)

    # ------------------------------------------------------------------ #
    #  Sweep functions
    # ------------------------------------------------------------------ #

    def sweep_iv(
        self,
        start_V: float,
        stop_V: float,
        n_points: int = 101,
        dose_rate_Gy_per_s: float = 0.0,
        energy_keV: float = 50.0,
        double_sweep: bool = False,
    ) -> Dict[str, Any]:
        """
        Perform an IV sweep.

        Parameters
        ----------
        start_V, stop_V : float
            Voltage range.
        n_points : int
            Number of points.
        dose_rate_Gy_per_s : float
            X-ray dose rate (0 for dark IV).
        energy_keV : float
            Effective photon energy.
        double_sweep : bool
            If True, sweep forward then backward.

        Returns
        -------
        dict
            {
                "voltage_V": [...],
                "current_A": [...],
                "sweep_type": "dark" | "light",
                "n_points": int,
                "nplc": float,
            }
        """
        self.output_on()

        voltages, currents = self.detector.iv_curve(
            v_start=start_V,
            v_stop=stop_V,
            n_points=n_points,
            dose_rate_Gy_per_s=dose_rate_Gy_per_s,
            energy_keV=energy_keV,
            add_noise=True,
            nplc=self.config.nplc,
        )

        # Apply compliance
        currents = np.clip(currents, -self.config.compliance_A, self.config.compliance_A)

        if double_sweep:
            # Append reverse sweep
            v_rev, c_rev = self.detector.iv_curve(
                v_start=stop_V,
                v_stop=start_V,
                n_points=n_points,
                dose_rate_Gy_per_s=dose_rate_Gy_per_s,
                energy_keV=energy_keV,
                add_noise=True,
                nplc=self.config.nplc,
            )
            c_rev = np.clip(c_rev, -self.config.compliance_A, self.config.compliance_A)
            voltages = np.concatenate([voltages, v_rev])
            currents = np.concatenate([currents, c_rev])

        result = {
            "voltage_V": voltages.tolist(),
            "current_A": currents.tolist(),
            "sweep_type": "dark" if dose_rate_Gy_per_s <= 0 else "light",
            "n_points": len(voltages),
            "nplc": self.config.nplc,
        }

        self._measurement_log.append(
            {"type": "iv_sweep", "config": result}
        )

        return result

    def bias_and_measure(
        self,
        voltage: float,
        duration_s: float = 1.0,
        sample_interval_s: float = 0.1,
        dose_rate_Gy_per_s: float = 0.0,
        energy_keV: float = 50.0,
    ) -> Dict[str, Any]:
        """
        Hold bias and take repeated measurements over time.

        Parameters
        ----------
        voltage : float
            Bias voltage in V.
        duration_s : float
            Total measurement duration in s.
        sample_interval_s : float
            Time between samples in s.
        dose_rate_Gy_per_s : float
            X-ray dose rate.
        energy_keV : float

        Returns
        -------
        dict
            {"time_s": [...], "current_A": [...], "voltage_V": voltage}
        """
        self.output_on()
        self.detector.set_bias(voltage)

        n_samples = max(1, int(duration_s / sample_interval_s))
        times = np.linspace(0, duration_s, n_samples)
        currents = []

        bw = 50.0 / self.config.nplc

        for _ in times:
            I = self.detector.get_dark_current(voltage)
            if dose_rate_Gy_per_s > 0:
                I += self.detector.get_photocurrent(
                    dose_rate_Gy_per_s, energy_keV, voltage
                )
            noise = self.detector.get_noise_rms(bw, abs(I))
            I += np.random.normal(0, noise)
            I = np.clip(I, -self.config.compliance_A, self.config.compliance_A)
            currents.append(float(I))

        return {
            "time_s": times.tolist(),
            "current_A": currents,
            "voltage_V": voltage,
        }

    # ------------------------------------------------------------------ #
    #  Utilities
    # ------------------------------------------------------------------ #

    def _log_measurement(self, voltage, current, mode="voltage_source"):
        """Log a single measurement to history."""
        self._measurement_log.append({
            "type": "single",
            "mode": mode,
            "voltage_V": float(voltage),
            "current_A": float(current),
        })

    def get_log(self) -> List[Dict[str, Any]]:
        """Return measurement history."""
        return self._measurement_log

    def clear_log(self):
        """Clear measurement history."""
        self._measurement_log.clear()

    @property
    def status(self) -> Dict[str, Any]:
        """Current SMU state."""
        return {
            "output_on": self._output_on,
            "voltage_V": self._voltage,
            "current_A": self._current,
            "compliance_A": self.config.compliance_A,
            "nplc": self.config.nplc,
        }
