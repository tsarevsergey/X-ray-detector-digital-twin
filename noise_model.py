"""
Noise Model Module
==================
Dark current, shot noise, thermal (Johnson) noise, 1/f (flicker) noise,
and total noise calculations for perovskite X-ray detectors.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from detector_material import PerovskiteMaterial

# Physical constants
ELECTRON_CHARGE = 1.602176634e-19  # C
BOLTZMANN = 1.380649e-23  # J/K


def dark_current(
    material: "PerovskiteMaterial",
    voltage: float,
    thickness_cm: float,
    area_cm2: float,
    temperature_K: float = 300.0,
) -> float:
    """
    Estimate dark current in Amperes.

    Combines bulk resistivity (ohmic) and thermal generation (diode) terms.

    Parameters
    ----------
    material : PerovskiteMaterial
    voltage : float
        Applied bias in V.
    thickness_cm : float
        Active layer thickness in cm.
    area_cm2 : float
        Detector area in cm².
    temperature_K : float

    Returns
    -------
    float
        Dark current magnitude in A (always positive).
    """
    # Bulk resistivity contribution (ohmic leakage)
    R = material.resistivity_ohm_cm * thickness_cm / area_cm2  # Ω
    I_bulk = abs(voltage) / R

    # Diode reverse saturation current (thermal generation)
    kBT_eV = 8.617333e-5 * temperature_K  # eV
    n_ideal = 1.8

    # I_0 derived from bandgap: I_0 ∝ exp(-Eg / 2kT)
    Eg_eV = material.bandgap_eV
    I_0 = (
        area_cm2 * 1e2 * ELECTRON_CHARGE  # geometric prefactor
        * np.exp(-Eg_eV / (2 * kBT_eV))   # thermal activation
    )
    # Clamp I_0 floor to avoid numerical issues (but keep it small)
    I_0 = max(I_0, 1e-30)

    # Clamp exponent to prevent overflow
    qV_nkT = abs(voltage) / (n_ideal * kBT_eV)
    qV_nkT = min(qV_nkT, 40.0)
    I_diode = I_0 * (np.exp(qV_nkT) - 1.0)

    return float(I_bulk + abs(I_diode))


def shot_noise_rms(current: float, bandwidth_Hz: float) -> float:
    """
    Shot noise RMS current.

    I_shot = √(2 · q · I · Δf)

    Parameters
    ----------
    current : float
        DC current in Amperes.
    bandwidth_Hz : float
        Measurement bandwidth in Hz.

    Returns
    -------
    float
        RMS shot noise current in A.
    """
    return float(np.sqrt(2.0 * ELECTRON_CHARGE * abs(current) * bandwidth_Hz))


def thermal_noise_rms(
    resistance_ohm: float,
    temperature_K: float,
    bandwidth_Hz: float,
) -> float:
    """
    Thermal (Johnson-Nyquist) noise RMS current.

    I_thermal = √(4 · kB · T · Δf / R)

    Parameters
    ----------
    resistance_ohm : float
        Equivalent resistance in Ω.
    temperature_K : float
    bandwidth_Hz : float

    Returns
    -------
    float
        RMS thermal noise current in A.
    """
    if resistance_ohm <= 0:
        return 0.0
    return float(
        np.sqrt(4.0 * BOLTZMANN * temperature_K * bandwidth_Hz / resistance_ohm)
    )


def flicker_noise_rms(
    current: float,
    f_low: float,
    f_high: float,
    K_f: float = 1e-12,
    alpha: float = 1.0,
) -> float:
    """
    1/f (flicker) noise RMS current.

    S_I(f) = K_f · I^α / f
    I_1f = √(K_f · I^α · ln(f_high / f_low))

    Parameters
    ----------
    current : float
        DC current in A.
    f_low : float
        Lower frequency bound in Hz (> 0).
    f_high : float
        Upper frequency bound in Hz.
    K_f : float
        Flicker noise magnitude coefficient.
    alpha : float
        Current exponent (typically 1–2).

    Returns
    -------
    float
        RMS 1/f noise current in A.
    """
    if current == 0 or f_low <= 0 or f_high <= f_low:
        return 0.0
    return float(
        np.sqrt(K_f * (abs(current) ** alpha) * np.log(f_high / f_low))
    )


def total_noise_rms(
    material: "PerovskiteMaterial",
    voltage: float,
    thickness_cm: float,
    area_cm2: float,
    bandwidth_Hz: float,
    temperature_K: float = 300.0,
    signal_current: float = 0.0,
    f_low: float = 1.0,
    K_f: float = 1e-12,
) -> float:
    """
    Total RMS noise current combining all noise sources.

    I_total = √(I_shot² + I_thermal² + I_1f²)

    Parameters
    ----------
    material : PerovskiteMaterial
    voltage : float
        Applied bias in V.
    thickness_cm, area_cm2 : float
        Detector geometry.
    bandwidth_Hz : float
        Measurement bandwidth in Hz.
    temperature_K : float
    signal_current : float
        Photocurrent (added to dark current for total shot noise calculation).
    f_low : float
        Lower frequency for 1/f noise integration (Hz).
    K_f : float
        Flicker noise coefficient.

    Returns
    -------
    float
        Total RMS noise current in A.
    """
    I_dark = dark_current(material, voltage, thickness_cm, area_cm2, temperature_K)
    I_total_dc = I_dark + abs(signal_current)

    # Detector resistance
    R = material.resistivity_ohm_cm * thickness_cm / area_cm2

    i_shot = shot_noise_rms(I_total_dc, bandwidth_Hz)
    i_thermal = thermal_noise_rms(R, temperature_K, bandwidth_Hz)
    i_flicker = flicker_noise_rms(I_total_dc, f_low, bandwidth_Hz, K_f)

    return float(np.sqrt(i_shot**2 + i_thermal**2 + i_flicker**2))


def noise_equivalent_dose(
    material: "PerovskiteMaterial",
    voltage: float,
    thickness_cm: float,
    area_cm2: float,
    bandwidth_Hz: float,
    sensitivity_uC_per_Gy_cm2: float,
    temperature_K: float = 300.0,
) -> float:
    """
    Noise-Equivalent Dose (NED) in Gy.

    NED = I_noise / (S · A · bandwidth)

    where S is sensitivity in C/(Gy·cm²).

    Parameters
    ----------
    material : PerovskiteMaterial
    voltage, thickness_cm, area_cm2 : float
    bandwidth_Hz : float
    sensitivity_uC_per_Gy_cm2 : float
        Detector sensitivity in µC/(Gy·cm²).
    temperature_K : float

    Returns
    -------
    float
        NED in Gy.
    """
    I_noise = total_noise_rms(
        material, voltage, thickness_cm, area_cm2, bandwidth_Hz, temperature_K
    )
    S_C = sensitivity_uC_per_Gy_cm2 * 1e-6  # µC → C

    if S_C == 0 or area_cm2 == 0:
        return float("inf")

    # NED = noise charge / (sensitivity · area)
    # noise charge = I_noise / bandwidth (charge per integration)
    Q_noise = I_noise / bandwidth_Hz  # C per count
    NED = Q_noise / (S_C * area_cm2)
    return float(NED)


def signal_to_noise(signal_current: float, noise_rms: float) -> float:
    """Signal-to-noise ratio."""
    if noise_rms == 0:
        return float("inf")
    return float(abs(signal_current) / noise_rms)


def noise_spectral_density(
    material: "PerovskiteMaterial",
    voltage: float,
    thickness_cm: float,
    area_cm2: float,
    frequencies: np.ndarray,
    temperature_K: float = 300.0,
    signal_current: float = 0.0,
    K_f: float = 1e-12,
    alpha: float = 1.0,
) -> np.ndarray:
    """
    Current noise spectral density S_I(f) in A²/Hz.

    S_I(f) = S_shot + S_thermal + S_flicker(f)

    Parameters
    ----------
    material : PerovskiteMaterial
    voltage, thickness_cm, area_cm2 : float
    frequencies : np.ndarray
        Frequency array in Hz.
    temperature_K : float
    signal_current : float
    K_f : float
        Flicker noise coefficient.
    alpha : float
        Flicker noise current exponent.

    Returns
    -------
    np.ndarray
        Noise spectral density in A²/Hz at each frequency.
    """
    I_dark = dark_current(material, voltage, thickness_cm, area_cm2, temperature_K)
    I_total_dc = I_dark + abs(signal_current)

    R = material.resistivity_ohm_cm * thickness_cm / area_cm2

    # White noise components (frequency-independent)
    S_shot = 2.0 * ELECTRON_CHARGE * I_total_dc  # A²/Hz
    S_thermal = 4.0 * BOLTZMANN * temperature_K / R if R > 0 else 0.0  # A²/Hz

    # 1/f noise (frequency-dependent)
    S_flicker = np.where(
        frequencies > 0,
        K_f * (I_total_dc ** alpha) / frequencies,
        0.0,
    )

    return S_shot + S_thermal + S_flicker
