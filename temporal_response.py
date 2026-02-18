"""
Temporal Response Module
========================
Time-domain detector response: step response, pulse response, rise/fall time
extraction, and carrier trapping/de-trapping dynamics.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from detector_material import PerovskiteMaterial

ELECTRON_CHARGE = 1.602176634e-19  # C


@dataclass
class TemporalConfig:
    """
    Configuration for temporal response simulation.

    Parameters
    ----------
    tau_rise : float
        Effective rise time constant in seconds.
    tau_fall : float
        Effective fall time constant in seconds (can differ from rise due to de-trapping).
    tau_trap : float
        Carrier trapping time constant in seconds.
    tau_detrap : float
        Carrier de-trapping time constant in seconds (causes slow tails).
    trap_fraction : float
        Fraction of carriers that get trapped (0–1).
    """

    tau_rise: float = 1e-6    # 1 µs
    tau_fall: float = 5e-6    # 5 µs (slower due to de-trapping)
    tau_trap: float = 2e-6    # 2 µs
    tau_detrap: float = 50e-6  # 50 µs (slow de-trapping tail)
    trap_fraction: float = 0.1  # 10% of carriers trapped


def temporal_config_from_material(
    material: "PerovskiteMaterial",
    voltage: float,
    thickness_cm: float,
) -> TemporalConfig:
    """
    Derive temporal response parameters from material properties.

    The transit time τ_transit = L² / (µ·V) sets the fundamental time scale.
    Trapping time is related to carrier lifetime.

    Parameters
    ----------
    material : PerovskiteMaterial
    voltage : float
        Applied bias in V.
    thickness_cm : float
        Active layer thickness in cm.

    Returns
    -------
    TemporalConfig
    """
    V = abs(voltage) if voltage != 0 else 0.01  # avoid division by zero
    L = thickness_cm

    # Transit times (using average of electron and hole)
    tau_transit_e = L ** 2 / (material.mu_e * V) if material.mu_e > 0 else 1e-3
    tau_transit_h = L ** 2 / (material.mu_h * V) if material.mu_h > 0 else 1e-3

    # Effective rise time ≈ shorter transit time (fast carrier)
    tau_rise = min(tau_transit_e, tau_transit_h)

    # Fall time ≈ longer transit time (slow carrier, plus de-trapping)
    tau_fall = max(tau_transit_e, tau_transit_h) * 2.0

    # Trapping time ~ carrier lifetime (shorter of the two)
    tau_trap = min(material.tau_e, material.tau_h)

    # De-trapping time ~ typically 10–100× trapping time
    tau_detrap = tau_trap * 30.0

    # Trap fraction depends on transit time vs trap time
    avg_transit = (tau_transit_e + tau_transit_h) / 2.0
    trap_fraction = min(0.5, avg_transit / (avg_transit + tau_trap))

    return TemporalConfig(
        tau_rise=tau_rise,
        tau_fall=tau_fall,
        tau_trap=tau_trap,
        tau_detrap=tau_detrap,
        trap_fraction=trap_fraction,
    )


def step_response(
    steady_state_current: float,
    t_array: np.ndarray,
    t_on: float,
    config: TemporalConfig,
) -> np.ndarray:
    """
    Step response: X-ray turns on at t_on, remains on.

    The response has:
    - Fast rise component: (1 − f_trap) · (1 − exp(−(t−t_on)/τ_rise))
    - Slow trap-filling component: f_trap · (1 − exp(−(t−t_on)/τ_trap))

    Parameters
    ----------
    steady_state_current : float
        Final steady-state photocurrent in A.
    t_array : np.ndarray
        Time points in seconds.
    t_on : float
        Time when X-ray turns on, in seconds.
    config : TemporalConfig

    Returns
    -------
    np.ndarray
        Current at each time point in A.
    """
    I_ss = steady_state_current
    f = config.trap_fraction
    current = np.zeros_like(t_array)

    mask_on = t_array >= t_on
    dt = t_array[mask_on] - t_on

    # Fast component
    fast = (1.0 - f) * (1.0 - np.exp(-dt / config.tau_rise))

    # Slow trap-filling component (reduces available current initially)
    slow = f * (1.0 - np.exp(-dt / config.tau_trap))

    current[mask_on] = I_ss * (fast + slow)
    return current


def step_off_response(
    steady_state_current: float,
    t_array: np.ndarray,
    t_off: float,
    config: TemporalConfig,
) -> np.ndarray:
    """
    Step-off response: X-ray turns off at t_off after steady-state irradiation.

    Decay has:
    - Fast decay: (1 − f_trap) · exp(−(t−t_off)/τ_fall)
    - Slow de-trapping tail: f_trap · exp(−(t−t_off)/τ_detrap)

    Parameters
    ----------
    steady_state_current : float
        Photocurrent just before turn-off, in A.
    t_array : np.ndarray
        Time points in seconds.
    t_off : float
        Time when X-ray turns off, in seconds.
    config : TemporalConfig

    Returns
    -------
    np.ndarray
        Current at each time point in A.
    """
    I_ss = steady_state_current
    f = config.trap_fraction
    current = np.full_like(t_array, I_ss)

    mask_off = t_array >= t_off
    dt = t_array[mask_off] - t_off

    # Fast decay
    fast = (1.0 - f) * np.exp(-dt / config.tau_fall)

    # Slow de-trapping tail
    slow = f * np.exp(-dt / config.tau_detrap)

    current[mask_off] = I_ss * (fast + slow)
    return current


def pulse_response(
    steady_state_current: float,
    t_array: np.ndarray,
    t_on: float,
    pulse_duration: float,
    config: TemporalConfig,
) -> np.ndarray:
    """
    Response to a single X-ray pulse.

    Combines step_response (on phase) and step_off_response (decay phase).

    Parameters
    ----------
    steady_state_current : float
        Steady-state photocurrent (would be reached if pulse were infinitely long).
    t_array : np.ndarray
        Time points in seconds.
    t_on : float
        Pulse start time in seconds.
    pulse_duration : float
        Pulse duration in seconds.
    config : TemporalConfig

    Returns
    -------
    np.ndarray
        Current at each time point in A.
    """
    t_off = t_on + pulse_duration
    current = np.zeros_like(t_array)

    # Phase 1: rising (t_on ≤ t < t_off)
    mask_rise = (t_array >= t_on) & (t_array < t_off)
    if np.any(mask_rise):
        rise = step_response(steady_state_current, t_array, t_on, config)
        current[mask_rise] = rise[mask_rise]

    # Current at moment of turn-off
    if np.any(mask_rise):
        # Find the current just before turn-off
        dt_at_off = pulse_duration
        f = config.trap_fraction
        I_at_off = steady_state_current * (
            (1.0 - f) * (1.0 - np.exp(-dt_at_off / config.tau_rise))
            + f * (1.0 - np.exp(-dt_at_off / config.tau_trap))
        )
    else:
        I_at_off = steady_state_current

    # Phase 2: decay (t ≥ t_off)
    mask_decay = t_array >= t_off
    if np.any(mask_decay):
        decay = step_off_response(I_at_off, t_array, t_off, config)
        current[mask_decay] = decay[mask_decay]

    return current


def extract_rise_time(
    t_array: np.ndarray,
    current: np.ndarray,
    low_pct: float = 0.1,
    high_pct: float = 0.9,
) -> float:
    """
    Extract rise time (10%–90% by default) from a response trace.

    Parameters
    ----------
    t_array : np.ndarray
        Time points.
    current : np.ndarray
        Current values.
    low_pct, high_pct : float
        Percentiles for rise time definition.

    Returns
    -------
    float
        Rise time in seconds. Returns NaN if not determinable.
    """
    I_max = np.max(current)
    I_min = np.min(current[current >= 0]) if np.any(current >= 0) else 0.0
    I_range = I_max - I_min

    if I_range == 0:
        return float("nan")

    threshold_low = I_min + low_pct * I_range
    threshold_high = I_min + high_pct * I_range

    idx_low = np.argmax(current >= threshold_low)
    idx_high = np.argmax(current >= threshold_high)

    if idx_high <= idx_low:
        return float("nan")

    return float(t_array[idx_high] - t_array[idx_low])


def extract_fall_time(
    t_array: np.ndarray,
    current: np.ndarray,
    high_pct: float = 0.9,
    low_pct: float = 0.1,
) -> float:
    """
    Extract fall time (90%–10% by default) from a decay trace.

    Parameters
    ----------
    t_array : np.ndarray
        Time points.
    current : np.ndarray
        Current values (should contain a decay).
    high_pct, low_pct : float
        Percentiles for fall time definition.

    Returns
    -------
    float
        Fall time in seconds. Returns NaN if not determinable.
    """
    I_max = np.max(current)
    I_min = current[-1]  # assume decayed to final value at end
    I_range = I_max - I_min

    if I_range == 0:
        return float("nan")

    threshold_high = I_min + high_pct * I_range
    threshold_low = I_min + low_pct * I_range

    # Find the peak and search after it for decay
    peak_idx = np.argmax(current)

    # Search from peak onward
    decay = current[peak_idx:]
    t_decay = t_array[peak_idx:]

    if len(decay) < 2:
        return float("nan")

    # Time when signal drops below high threshold
    idx_high = np.argmax(decay <= threshold_high)
    # Time when signal drops below low threshold
    idx_low = np.argmax(decay <= threshold_low)

    if idx_low <= idx_high:
        return float("nan")

    return float(t_decay[idx_low] - t_decay[idx_high])


def add_noise_to_trace(
    current_trace: np.ndarray,
    noise_rms: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Add Gaussian noise to a temporal current trace.

    Parameters
    ----------
    current_trace : np.ndarray
        Clean signal trace in A.
    noise_rms : float
        RMS noise amplitude in A.
    rng : np.random.Generator, optional
        Random number generator for reproducibility.

    Returns
    -------
    np.ndarray
        Noisy signal trace.
    """
    if rng is None:
        rng = np.random.default_rng()
    noise = rng.normal(0, noise_rms, size=current_trace.shape)
    return current_trace + noise
