"""
X-Ray Source Module
===================
Wraps SpekPy to generate X-ray tube spectra, or provides monoenergetic sources
for simplified simulations.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple

try:
    import spekpy
    SPEKPY_AVAILABLE = True
except ImportError:
    SPEKPY_AVAILABLE = False


@dataclass
class XRaySource:
    """
    Configurable X-ray source based on SpekPy tube simulation.

    Parameters
    ----------
    kvp : float
        Peak tube voltage in kV (10–500 for W target).
    target : str
        Anode target material. One of 'W', 'Mo', 'Rh', 'Cu', 'Cr', 'Ag', 'Au'.
    anode_angle : float
        Anode angle in degrees (default 12°).
    filtration : dict
        Added filtration, e.g. {'Al': 2.5, 'Cu': 0.1} in mm.
    physics_model : str
        SpekPy physics model: 'casim' (default), 'kqp', 'spekcalc', 'spekpy-v1'.
    distance_cm : float
        Source-to-detector distance in cm (default 100 cm).
    monoenergetic : bool
        If True, ignore tube model and use a single-energy line at `kvp` keV.
    fluence_per_mAs : float
        For monoenergetic mode: total fluence in photons/cm² per mAs (default 1e6).
    """

    kvp: float = 80.0
    target: str = "W"
    anode_angle: float = 12.0
    filtration: dict = field(default_factory=lambda: {"Al": 2.5})
    physics_model: str = "casim"
    distance_cm: float = 100.0
    monoenergetic: bool = False
    fluence_per_mAs: float = 1e6

    _spek: object = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if not self.monoenergetic:
            self._build_spek()

    def _build_spek(self):
        """Build or rebuild the SpekPy spectrum object."""
        if not SPEKPY_AVAILABLE:
            raise ImportError(
                "spekpy is not installed. Install with: pip install spekpy"
            )
        self._spek = spekpy.Spek(
            kvp=self.kvp,
            th=self.anode_angle,
            physics=self.physics_model,
            targ=self.target,
        )
        # Apply filtration
        for material, thickness_mm in self.filtration.items():
            self._spek.filter(material, thickness_mm)

    def reconfigure(self, **kwargs):
        """Update source parameters and rebuild spectrum."""
        for key, value in kwargs.items():
            if hasattr(self, key):
                object.__setattr__(self, key, value)
            else:
                raise ValueError(f"Unknown parameter: {key}")
        if not self.monoenergetic:
            self._build_spek()

    def get_spectrum(self, energy_bin_width: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return the X-ray spectrum.

        Returns
        -------
        energies : np.ndarray
            Energy bin centres in keV.
        fluence : np.ndarray
            Differential fluence in photons/cm²/mAs/keV.
        """
        if self.monoenergetic:
            energies = np.array([self.kvp])
            fluence = np.array([self.fluence_per_mAs])
            return energies, fluence

        energies, fluence = self._spek.get_spectrum(
            edges=False
        )
        return energies, fluence

    def get_mean_energy(self) -> float:
        """Return mean photon energy in keV."""
        if self.monoenergetic:
            return self.kvp
        energies, fluence = self.get_spectrum()
        return float(np.average(energies, weights=fluence))

    def get_total_fluence(self) -> float:
        """Return total fluence in photons/cm²/mAs (integrated over spectrum)."""
        if self.monoenergetic:
            return self.fluence_per_mAs
        energies, fluence = self.get_spectrum()
        de = energies[1] - energies[0] if len(energies) > 1 else 1.0
        return float(np.sum(fluence * de))

    def get_air_kerma(self) -> float:
        """
        Return air kerma in mGy/mAs at the configured distance.
        Uses SpekPy's built-in calculation if available.
        """
        if self.monoenergetic:
            # Rough estimate: K_air ≈ fluence * E * (mu_en/rho)_air * 1.602e-13
            # For ~80 keV, (mu_en/rho)_air ≈ 0.024 cm²/g
            mu_en_rho = 0.024  # cm²/g, approximate for ~80 keV
            energy_J = self.kvp * 1.602e-16  # keV to J
            return float(self.fluence_per_mAs * energy_J * mu_en_rho * 1e3)  # mGy

        return float(self._spek.get_kerma())

    def get_dose_rate(self, mAs_per_s: float = 1.0) -> float:
        """
        Return dose rate in mGy/s.

        Parameters
        ----------
        mAs_per_s : float
            Tube current-time product per second (effectively tube current in mA).
        """
        return self.get_air_kerma() * mAs_per_s
