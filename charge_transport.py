"""
Charge Transport Module
=======================
Hecht equation, charge collection efficiency, sensitivity, and photocurrent
calculations for perovskite X-ray detectors.
"""

from __future__ import annotations

import numpy as np
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from detector_material import PerovskiteMaterial

# Physical constants
ELECTRON_CHARGE = 1.602176634e-19  # C


def hecht_cce(
    voltage: float,
    mu_tau: float,
    thickness_cm: float,
) -> float:
    """
    Charge Collection Efficiency using the single-carrier Hecht equation.

    CCE = (V·µτ / L²) · [1 − exp(−L² / (V·µτ))]

    Parameters
    ----------
    voltage : float
        Applied bias voltage in V (absolute value used).
    mu_tau : float
        Carrier mobility-lifetime product in cm²/V.
    thickness_cm : float
        Active layer thickness in cm.

    Returns
    -------
    float
        CCE in range [0, 1].
    """
    V = abs(voltage)
    L = thickness_cm

    if V == 0 or mu_tau == 0 or L == 0:
        return 0.0

    x = V * mu_tau / (L ** 2)
    # Avoid overflow for very large arguments
    if x > 500:
        return 1.0
    cce = x * (1.0 - np.exp(-1.0 / x))
    return float(min(cce, 1.0))


def hecht_cce_bipolar(
    voltage: float,
    mu_tau_e: float,
    mu_tau_h: float,
    thickness_cm: float,
) -> float:
    """
    Bipolar Hecht CCE: average of electron and hole collection efficiencies.

    For a detector irradiated uniformly, on average electrons drift one way
    and holes drift the other.  A simple model averages both contributions.

    Parameters
    ----------
    voltage : float
        Applied bias in V.
    mu_tau_e, mu_tau_h : float
        Electron and hole µτ products in cm²/V.
    thickness_cm : float
        Active layer thickness in cm.

    Returns
    -------
    float
        Effective CCE ∈ [0, 1].
    """
    cce_e = hecht_cce(voltage, mu_tau_e, thickness_cm)
    cce_h = hecht_cce(voltage, mu_tau_h, thickness_cm)
    return 0.5 * (cce_e + cce_h)


def hecht_cce_with_surface(
    voltage: float,
    mu_tau: float,
    thickness_cm: float,
    surface_recomb_velocity: float,
) -> float:
    """
    Extended Hecht equation including surface recombination.

    CCE_eff = CCE_bulk / (1 + s·µ / (L·V))

    Parameters
    ----------
    voltage : float
        Applied bias voltage in V.
    mu_tau : float
        µτ product in cm²/V.
    thickness_cm : float
        Active layer thickness in cm.
    surface_recomb_velocity : float
        Surface recombination velocity s in cm/s.

    Returns
    -------
    float
        Effective CCE including surface losses.
    """
    V = abs(voltage)
    L = thickness_cm

    cce_bulk = hecht_cce(voltage, mu_tau, thickness_cm)

    if V == 0 or L == 0:
        return 0.0

    # Extract mobility from mu_tau (approximate: mu ≈ mu_tau / tau)
    # For the surface term, we use mu directly embedded in the ratio s·mu/(L·V)
    # Here we parameterize it as:  denominator = 1 + surface_recomb_velocity * mu_tau / (L * V * tau)
    # Simplification: group s*mu_tau as an effective parameter
    # The user-facing formula: CCE_eff = CCE_bulk / (1 + s*mu_tau / (L*V))
    # Note: this is a simplification where s has units of V/cm (effective)
    denominator = 1.0 + surface_recomb_velocity * mu_tau / (L * V)
    return float(cce_bulk / denominator)


def mu_en_rho_air(energy_keV: float) -> float:
    """
    Mass energy-absorption coefficient of air (µ_en/ρ) in cm²/g.

    Log-log interpolation of NIST XCOM tabulated values for dry air
    at standard conditions.  Valid range: 10–150 keV.

    Parameters
    ----------
    energy_keV : float
        Photon energy in keV.

    Returns
    -------
    float
        (µ_en/ρ)_air in cm²/g.
    """
    # NIST XCOM data for dry air (Z_eff ≈ 7.6)
    # Energy [keV], mu_en/rho [cm²/g]
    _table = np.array([
        [10.0,  4.742],
        [15.0,  1.334],
        [20.0,  0.5389],
        [30.0,  0.1537],
        [40.0,  0.06833],
        [50.0,  0.04098],
        [60.0,  0.03041],
        [80.0,  0.02407],
        [100.0, 0.02325],
        [150.0, 0.02496],
    ])
    E = np.clip(energy_keV, _table[0, 0], _table[-1, 0])
    return float(np.exp(
        np.interp(np.log(E), np.log(_table[:, 0]), np.log(_table[:, 1]))
    ))


def sensitivity(
    material: "PerovskiteMaterial",
    voltage: float,
    thickness_cm: float,
    energy_keV: float,
) -> float:
    """
    X-ray sensitivity in µC / (Gy_air · cm²).

    Derivation from air kerma K_air:

        Φ  = K_air / [E · (µ_en/ρ)_air]        photon fluence
        N  = Φ · η_abs(E,d) · (E / W_pair)      e-h pairs / cm²
        S  = q · N · CCE / K_air                 sensitivity

    Photon energy E cancels, giving:

        S = η_abs(E, d) · CCE(V) / [(µ_en/ρ)_air · W_pair_eV]

    where (µ_en/ρ)_air must be in m²/kg (SI) and S comes out in C/(Gy·cm²).

    Parameters
    ----------
    material : PerovskiteMaterial
        Detector material.
    voltage : float
        Bias voltage in V.
    thickness_cm : float
        Active layer thickness in cm.
    energy_keV : float
        Monoenergetic photon energy in keV.

    Returns
    -------
    float
        Sensitivity in µC / (Gy_air · cm²).
    """
    # Absorbed fraction of photons in the detector layer
    eta_abs = material.absorbed_fraction(thickness_cm, energy_keV)

    # Charge collection efficiency (bipolar Hecht)
    cce = hecht_cce_bipolar(
        voltage, material.mu_tau_e, material.mu_tau_h, thickness_cm
    )

    # (µ_en/ρ)_air in m²/kg  (1 cm²/g = 0.1 m²/kg)
    mu_en_air_SI = mu_en_rho_air(energy_keV) * 0.1  # cm²/g → m²/kg

    # S [C/(Gy_air · cm²)] = η_abs · CCE / [(µ_en/ρ)_air [m²/kg] · 1e4 · W [eV]]
    # The 1e4 converts from m² to cm² in the fluence denominator.
    S_C = eta_abs * cce / (mu_en_air_SI * 1e4 * material.W_pair_eV)

    # Convert to µC/(Gy·cm²)
    return float(S_C * 1e6)


def photocurrent(
    material: "PerovskiteMaterial",
    voltage: float,
    thickness_cm: float,
    area_cm2: float,
    dose_rate_Gy_per_s: float,
    energy_keV: float = 50.0,
) -> float:
    """
    Steady-state photocurrent in Amperes under continuous X-ray exposure.

    I_photo = S · dose_rate · area

    Parameters
    ----------
    material : PerovskiteMaterial
    voltage : float
        Bias voltage in V.
    thickness_cm : float
        Active layer thickness in cm.
    area_cm2 : float
        Detector active area in cm².
    dose_rate_Gy_per_s : float
        Dose rate at the detector in Gy/s.
    energy_keV : float
        Effective photon energy for sensitivity calculation.

    Returns
    -------
    float
        Photocurrent in Amperes.
    """
    S = sensitivity(material, voltage, thickness_cm, energy_keV)
    # S is in µC/(Gy·cm²), convert to C/(Gy·cm²)
    S_C = S * 1e-6
    return float(S_C * dose_rate_Gy_per_s * area_cm2)


def iv_curve_dark(
    material: "PerovskiteMaterial",
    thickness_cm: float,
    area_cm2: float,
    voltages: np.ndarray,
    temperature_K: float = 300.0,
) -> np.ndarray:
    """
    Simulated dark IV curve (ohmic + diode model).

    Combines:
    - Ohmic (bulk resistivity) component: I = V·A / (ρ·d)
    - Diode component: I = I_0 · [exp(qV / nkT) − 1]

    Parameters
    ----------
    material : PerovskiteMaterial
    thickness_cm, area_cm2 : float
    voltages : np.ndarray
        Bias voltages in V.
    temperature_K : float

    Returns
    -------
    np.ndarray
        Dark current in Amperes at each voltage.
    """
    kBT_eV = 8.617333e-5 * temperature_K  # eV (thermal voltage)
    n_ideal = 1.8  # ideality factor for perovskite

    # Ohmic component (bulk resistivity)
    R = material.resistivity_ohm_cm * thickness_cm / area_cm2  # Ω
    I_ohmic = voltages / R

    # Diode reverse saturation current (thermal generation)
    # I_0 ∝ A · q · n_i² · D / (L · N) — simplified to scale with bandgap
    # For perovskite detectors: I_0 typically ~pA–nA range
    Eg_eV = material.bandgap_eV
    I_0 = (
        area_cm2 * 1e2 * ELECTRON_CHARGE  # geometric prefactor
        * np.exp(-Eg_eV / (2 * kBT_eV))   # thermal activation
    )
    # Clamp I_0 floor to avoid numerical issues (but keep it small)
    I_0 = np.clip(I_0, 1e-30, 1e-6)

    # Diode current with clipping for numerical stability
    # Clamp exponent to prevent overflow (max ~40 gives exp(40) ≈ 2e17)
    exponent = np.clip(voltages / (n_ideal * kBT_eV), -40, 40)
    I_diode = I_0 * (np.exp(exponent) - 1.0)

    return I_ohmic + I_diode


def iv_curve_light(
    material: "PerovskiteMaterial",
    thickness_cm: float,
    area_cm2: float,
    voltages: np.ndarray,
    dose_rate_Gy_per_s: float,
    energy_keV: float = 50.0,
    temperature_K: float = 300.0,
) -> np.ndarray:
    """
    Simulated IV curve under X-ray illumination.

    For a photoconductor (thick crystal with ohmic contacts):
    I_total = I_dark(V) + sign(V) · I_photo(|V|)

    The photocurrent increases the total current because X-ray-generated
    carriers add to the conductivity.  The sign follows the applied field
    direction, making the IV curve symmetrically larger than the dark IV.

    Parameters
    ----------
    material : PerovskiteMaterial
    thickness_cm, area_cm2 : float
    voltages : np.ndarray
        Bias voltages in V.
    dose_rate_Gy_per_s : float
        X-ray dose rate at the detector.
    energy_keV : float
        Effective photon energy.
    temperature_K : float

    Returns
    -------
    np.ndarray
        Total current in Amperes at each voltage.
    """
    I_dark = iv_curve_dark(
        material, thickness_cm, area_cm2, voltages, temperature_K
    )

    # Compute photocurrent magnitude at each bias (CCE is |V|-dependent)
    I_photo = np.array([
        photocurrent(material, v, thickness_cm, area_cm2, dose_rate_Gy_per_s, energy_keV)
        for v in voltages
    ])

    # Photoconductor convention: photo-generated carriers increase the
    # conductance, so photocurrent flows in the same direction as the
    # applied voltage (same sign as the dark/ohmic current).
    return I_dark + np.sign(voltages) * I_photo

