"""
Detector Material Module
========================
Perovskite material properties, X-ray absorption, and electron-hole pair generation.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional


# --------------------------------------------------------------------------- #
#  Physical constants
# --------------------------------------------------------------------------- #
ELECTRON_CHARGE = 1.602176634e-19  # C
AVOGADRO = 6.02214076e23  # mol⁻¹


# --------------------------------------------------------------------------- #
#  Material data class
# --------------------------------------------------------------------------- #
@dataclass
class PerovskiteMaterial:
    """
    Container for perovskite detector material properties.

    All mobility values are in cm²/(V·s), lifetimes in seconds,
    and energies in eV unless otherwise noted.

    Parameters
    ----------
    name : str
        Human-readable material name.
    bandgap_eV : float
        Optical bandgap in eV.
    density_g_cm3 : float
        Mass density in g/cm³.
    Z_eff : float
        Effective atomic number for X-ray absorption.
    W_pair_eV : float
        Mean energy to create one electron-hole pair (≈ 2·Eg + 1.43 eV for perovskites).
    mu_e : float
        Electron mobility in cm²/(V·s).
    tau_e : float
        Electron lifetime in s.
    mu_h : float
        Hole mobility in cm²/(V·s).
    tau_h : float
        Hole lifetime in s.
    dielectric_constant : float
        Relative permittivity ε_r.
    resistivity_ohm_cm : float
        Bulk resistivity in Ω·cm (for dark current estimation).
    """

    name: str
    bandgap_eV: float
    density_g_cm3: float
    Z_eff: float
    W_pair_eV: float
    mu_e: float    # cm²/(V·s)
    tau_e: float   # s
    mu_h: float    # cm²/(V·s)
    tau_h: float   # s
    dielectric_constant: float
    resistivity_ohm_cm: float = 1e10

    # ------ Derived helpers ------ #

    @property
    def mu_tau_e(self) -> float:
        """Electron µτ product in cm²/V."""
        return self.mu_e * self.tau_e

    @property
    def mu_tau_h(self) -> float:
        """Hole µτ product in cm²/V."""
        return self.mu_h * self.tau_h

    def absorption_coefficient(self, energy_keV: float) -> float:
        """
        Approximate linear attenuation coefficient µ(E) in cm⁻¹.

        Uses a simplified power-law model calibrated to NIST XCOM data:
            µ(E) = C · ρ · Z_eff^3.8 / E^3

        Calibrated to match:
        - MAPbI₃ at 20 keV: ~150 cm⁻¹
        - MAPbI₃ at 50 keV: ~10 cm⁻¹
        - MAPbI₃ at 80 keV: ~2.5 cm⁻¹

        For more precise work, replace with NIST XCOM lookup tables.
        """
        if energy_keV <= 0:
            return 0.0
        # Empirical prefactor calibrated against NIST XCOM for MAPbI₃ / CsPbBr₃
        C = 0.026  # keV³ / (g/cm³ · Z_eff^3.8)
        mu = C * self.density_g_cm3 * (self.Z_eff ** 3.8) / (energy_keV ** 3)
        return float(mu)

    def absorbed_fraction(self, thickness_cm: float, energy_keV: float) -> float:
        """
        Fraction of X-ray photons absorbed in layer of given thickness.

        Returns 1 − exp(−µ·d).
        """
        mu = self.absorption_coefficient(energy_keV)
        return float(1.0 - np.exp(-mu * thickness_cm))

    def absorbed_fraction_spectrum(
        self,
        thickness_cm: float,
        energies_keV: np.ndarray,
        fluence: np.ndarray,
    ) -> float:
        """
        Fluence-weighted absorbed fraction across a polychromatic spectrum.
        """
        fractions = np.array(
            [self.absorbed_fraction(thickness_cm, e) for e in energies_keV]
        )
        total_fluence = np.sum(fluence)
        if total_fluence == 0:
            return 0.0
        return float(np.sum(fractions * fluence) / total_fluence)

    def electron_hole_pairs_per_photon(self, energy_keV: float) -> float:
        """
        Average number of electron-hole pairs generated per absorbed photon.

        N = E_photon / W_pair
        """
        return (energy_keV * 1e3) / self.W_pair_eV  # keV → eV

    def generated_charge_density(
        self,
        dose_Gy: float,
        thickness_cm: float,
        area_cm2: float,
    ) -> float:
        """
        Total generated charge (Coulombs) from a uniform dose deposition.

        Q = ρ · V · D / W_pair · e

        Parameters
        ----------
        dose_Gy : float
            Absorbed dose in the material in Gy (J/kg).
        thickness_cm, area_cm2 : float
            Detector dimensions.

        Returns
        -------
        float
            Generated charge in Coulombs (before collection losses).
        """
        volume_cm3 = thickness_cm * area_cm2
        mass_kg = self.density_g_cm3 * volume_cm3 * 1e-3  # g → kg
        energy_deposited_J = dose_Gy * mass_kg  # J
        energy_deposited_eV = energy_deposited_J / ELECTRON_CHARGE  # J → eV
        n_pairs = energy_deposited_eV / self.W_pair_eV
        return float(n_pairs * ELECTRON_CHARGE)


# --------------------------------------------------------------------------- #
#  Material presets
# --------------------------------------------------------------------------- #

MAPbI3 = PerovskiteMaterial(
    name="MAPbI₃ (single crystal)",
    bandgap_eV=1.55,
    density_g_cm3=4.09,
    Z_eff=67.0,
    W_pair_eV=2 * 1.55 + 1.43,  # ≈ 4.53 eV
    mu_e=115.0,       # cm²/(V·s)  – literature range 20–200
    tau_e=2e-6,       # 2 µs
    mu_h=50.0,        # cm²/(V·s)
    tau_h=1e-6,       # 1 µs
    dielectric_constant=32.0,
    resistivity_ohm_cm=1e11,
)

CsPbBr3 = PerovskiteMaterial(
    name="CsPbBr₃ (single crystal)",
    bandgap_eV=2.25,
    density_g_cm3=4.83,
    Z_eff=55.0,
    W_pair_eV=2 * 2.25 + 1.43,  # ≈ 5.93 eV
    mu_e=52.0,        # cm²/(V·s)
    tau_e=3e-6,       # 3 µs
    mu_h=11.0,        # cm²/(V·s)
    tau_h=1.5e-6,     # 1.5 µs
    dielectric_constant=20.0,
    resistivity_ohm_cm=5e9,
)
