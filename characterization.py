"""
Automated Detector Characterization Module (v1.1)
==================================================

Implements the standardized X-ray detector characterization protocols from:

    Sakhatskyi et al., "Characterizing Emerging Detector Materials for
    Low-Dose X-Ray Imaging", Advanced Materials (2025), Table 2.

The module "measures" a PerovskiteDetector digital twin using the same
approach a researcher would use in the lab:

    1. Sweep dose rates → extract photocurrent density vs dose rate
    2. Compute Noise Equivalent Dose (NED)
    3. Determine Detection Efficiency (DE) from noise statistics
    4. Compute Detective Quantum Efficiency (DQE) vs dose and energy

Usage
-----
    from detector_material import MAPbI3
    from detector import PerovskiteDetector
    from xray_source import XRaySource
    from characterization import DetectorCharacterization

    detector = PerovskiteDetector(MAPbI3, thickness_cm=0.1, area_cm2=0.04)
    source = XRaySource(kvp=80, monoenergetic=True)
    char = DetectorCharacterization(detector, source)

    results = char.full_characterization()
    char.print_report()

Educational Note
----------------
Each function documents the physics equation it implements.  The code
is intentionally explicit and verbose — every intermediate step is named
and commented — so that a reader can follow the derivation from first
principles.  This is more important than compactness.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple

from detector import PerovskiteDetector
from detector_material import PerovskiteMaterial
from xray_source import XRaySource
from charge_transport import mu_en_rho_air

# ---------------------------------------------------------------------------
#  Physical constants (repeated here for educational clarity)
# ---------------------------------------------------------------------------
ELECTRON_CHARGE = 1.602176634e-19  # Coulombs
BOLTZMANN = 1.380649e-23           # J/K


# ---------------------------------------------------------------------------
#  Result containers
# ---------------------------------------------------------------------------

@dataclass
class SignalVsDoseResult:
    """
    Results from Protocol 1: Signal vs Dose Rate.

    Fields
    ------
    dose_rates_Gy_per_s : array
        Applied dose rates in Gy_air/s.
    dark_current_A : float
        Measured dark current in Amperes.
    total_currents_A : array
        Total measured current (dark + photo) at each dose rate.
    photocurrents_A : array
        Extracted photocurrent: |I_total| - |I_dark| at each dose rate.
    photocurrent_densities_A_per_cm2 : array
        Photocurrent per unit area (J_photo = I_photo / Area).
    sensitivity_C_per_Gy_cm2 : float
        Linear fit slope = DE·G·α product (charge sensitivity).
        In C / (Gy_air · cm²).
    sensitivity_uC_per_Gy_cm2 : float
        Same in µC / (Gy_air · cm²) for convenient comparison with literature.
    fit_intercept : float
        Linear fit intercept (ideally ≈ 0).
    r_squared : float
        Goodness of linear fit (ideally ≈ 1.0 for a linear detector).
    """
    dose_rates_Gy_per_s: np.ndarray
    dark_current_A: float
    total_currents_A: np.ndarray
    photocurrents_A: np.ndarray
    photocurrent_densities_A_per_cm2: np.ndarray
    sensitivity_C_per_Gy_cm2: float
    sensitivity_uC_per_Gy_cm2: float
    fit_intercept: float
    r_squared: float


@dataclass
class NEDResult:
    """
    Results from Protocol 2: Noise Equivalent Dose.

    Fields
    ------
    dark_noise_rms_A : float
        RMS noise current in dark conditions.
    sensitivity_C_per_Gy_cm2 : float
        Sensitivity (from Protocol 1) in C/(Gy·cm²).
    ned_Gy : float
        Noise Equivalent Dose in Gy_air.
    ned_uGy : float
        Same in µGy for convenient reading.
    bandwidth_Hz : float
        Measurement bandwidth used.
    integration_time_s : float
        Effective integration time = 1 / (2 · bandwidth).
    """
    dark_noise_rms_A: float
    sensitivity_C_per_Gy_cm2: float
    ned_Gy: float
    ned_uGy: float
    bandwidth_Hz: float
    integration_time_s: float


@dataclass
class NEDvsEnergyResult:
    """
    NED as a function of photon energy.

    Fields
    ------
    energies_keV : array
        Photon energies.
    ned_Gy : array
        NED at each energy.
    ned_uGy : array
        NED in µGy at each energy.
    sensitivities_uC_per_Gy_cm2 : array
        Sensitivity at each energy.
    """
    energies_keV: np.ndarray
    ned_Gy: np.ndarray
    ned_uGy: np.ndarray
    sensitivities_uC_per_Gy_cm2: np.ndarray


@dataclass
class DetectionEfficiencyResult:
    """
    Results from Protocol 3: Detection Efficiency (DE).

    Physics
    -------
    In charge-integration mode, the measured signal variance follows:

        Noise² = (G·α)² · DE · n_photon + Noise²_dark     (Eq. 11)

    where:
        n_photon = number of X-ray photons incident per pixel
        DE       = detection efficiency (0 to 1)
        G·α      = combined gain and conversion factor
        Noise²_dark = electronic noise floor (dark)

    Since the slope of Signal vs n_photon gives (DE·G·α), we can
    express noise in photon-equivalent units and fit for DE.

    Fields
    ------
    dose_rates_Gy_per_s : array
        Dose rates used for noise measurement.
    n_photons_per_pixel : array
        Number of photons per pixel at each dose rate.
    noise_squared_photon_equiv : array
        Noise² in photon-equivalent units.
    DE : float
        Fitted detection efficiency (0 to 1).
    noise_dark_photon_equiv_sq : float
        Dark noise floor in photon-equivalent units (fit intercept).
    """
    dose_rates_Gy_per_s: np.ndarray
    n_photons_per_pixel: np.ndarray
    noise_squared_photon_equiv: np.ndarray
    DE: float
    noise_dark_photon_equiv_sq: float


@dataclass
class DQEResult:
    """
    Results from Protocol 4: Detective Quantum Efficiency.

    Physics
    -------
    DQE quantifies how efficiently a detector uses incident photons:

        DQE(D) = SNR²_out / SNR²_in = DE / (1 + NED / D)

    At high dose: DQE → DE (ideal limit set by absorption).
    At low dose:  DQE → 0  (noise-limited).

    Fields
    ------
    doses_Gy : array
        Dose values.
    dqe : array
        DQE at each dose.
    DE : float
        Detection efficiency (high-dose asymptote).
    ned_Gy : float
        Noise equivalent dose.
    """
    doses_Gy: np.ndarray
    dqe: np.ndarray
    DE: float
    ned_Gy: float


@dataclass
class DQEvsEnergyResult:
    """DQE computed at a fixed dose across multiple photon energies."""
    energies_keV: np.ndarray
    dqe: np.ndarray
    DE_values: np.ndarray
    ned_Gy_values: np.ndarray
    dose_Gy: float


@dataclass
class FullCharacterizationResult:
    """Container for all characterization protocol results."""
    signal_vs_dose: SignalVsDoseResult
    ned: NEDResult
    ned_vs_energy: NEDvsEnergyResult
    detection_efficiency: DetectionEfficiencyResult
    dqe_vs_dose: DQEResult
    dqe_vs_energy: DQEvsEnergyResult
    detector_info: Dict[str, Any]


# ---------------------------------------------------------------------------
#  Main characterization class
# ---------------------------------------------------------------------------

class DetectorCharacterization:
    """
    Automated characterization of an X-ray detector digital twin.

    Implements the protocols from Table 2 of:
        Sakhatskyi et al., Adv. Mater. (2025)

    These protocols mirror what a researcher does in the lab:
      1. Measure photocurrent at various dose rates → extract sensitivity
      2. Measure noise in dark → compute NED
      3. Measure noise at various dose rates → extract detection efficiency
      4. Combine DE and NED → compute DQE

    Parameters
    ----------
    detector : PerovskiteDetector
        The detector under test (digital twin).
    source : XRaySource
        X-ray source for energy/spectrum information.

    Example
    -------
    >>> char = DetectorCharacterization(detector, source)
    >>> results = char.full_characterization()
    >>> char.print_report()
    """

    def __init__(self, detector: PerovskiteDetector, source: XRaySource):
        self.detector = detector
        self.source = source
        self._results: Optional[FullCharacterizationResult] = None

    # ===================================================================
    #  PROTOCOL 1: Signal vs Dose Rate
    # ===================================================================

    def measure_signal_vs_dose(
        self,
        dose_rates_Gy_per_s: List[float] = None,
        energy_keV: float = None,
        bandwidth_Hz: float = 1000.0,
    ) -> SignalVsDoseResult:
        """
        Protocol 1: Photocurrent density vs X-ray dose rate.

        Physics
        -------
        At each dose rate Ḋ, we measure the total detector current I_total,
        which is the sum of the dark current and the photocurrent:

            I_total = I_dark + I_photo

        The photocurrent is isolated by subtracting the dark current:

            I_photo = |I_total| - |I_dark|

        We then compute the photocurrent DENSITY (current per unit area):

            J_photo = I_photo / A    [A/cm²]

        For a linear detector, J_photo is proportional to dose rate:

            J_photo = (DE · G · α) · Ḋ

        where:
            DE   = detection efficiency (fraction of photons detected)
            G    = internal gain (= 1 for photoconductors without gain)
            α    = charge per detected photon [C/photon]

        The product (DE · G · α) is the charge sensitivity of the detector,
        equivalent to what our code calls "sensitivity" in C/(Gy_air · cm²).

        The linear fit slope gives the sensitivity, and the goodness-of-fit
        (R²) tells us how linear the detector response is.

        Parameters
        ----------
        dose_rates_Gy_per_s : list of float, optional
            Dose rates to sweep.  Default: 7 points from 1e-7 to 1e-3 Gy/s,
            spanning a wide dynamic range typical for X-ray imaging.
        energy_keV : float, optional
            Photon energy.  Default: source mean energy.
        bandwidth_Hz : float
            Measurement bandwidth (determines noise / NPLC).

        Returns
        -------
        SignalVsDoseResult
        """
        # --- Setup ---
        if energy_keV is None:
            energy_keV = self.source.get_mean_energy()

        if dose_rates_Gy_per_s is None:
            # Default: 7 dose rates spanning 4 orders of magnitude
            # This covers the range from low-dose imaging to fluoroscopy
            dose_rates_Gy_per_s = np.logspace(-7, -3, 7)
        dose_rates = np.asarray(dose_rates_Gy_per_s, dtype=float)

        voltage = self.detector.bias_voltage
        area_cm2 = self.detector.area_cm2

        print("=" * 70)
        print("  PROTOCOL 1: Signal (Photocurrent Density) vs Dose Rate")
        print("=" * 70)
        print(f"  Detector:   {self.detector.material.name}")
        print(f"  Bias:       {voltage:.1f} V")
        print(f"  Energy:     {energy_keV:.1f} keV")
        print(f"  Area:       {area_cm2:.4f} cm²")
        print(f"  Dose rates: {len(dose_rates)} points, "
              f"{dose_rates[0]:.1e} to {dose_rates[-1]:.1e} Gy/s")
        print()

        # --- Step 1: Measure dark current ---
        # This is measured with no X-ray irradiation (dose_rate = 0).
        I_dark = abs(self.detector.get_dark_current())
        print(f"  Step 1: Dark current = {I_dark:.4e} A")

        # --- Step 2: Measure total current at each dose rate ---
        total_currents = np.zeros(len(dose_rates))
        photocurrents = np.zeros(len(dose_rates))
        J_photo = np.zeros(len(dose_rates))

        print(f"\n  Step 2: Measuring photocurrent at {len(dose_rates)} dose rates...")
        print(f"  {'Dose Rate (Gy/s)':>18s}  {'I_total (A)':>14s}  "
              f"{'I_photo (A)':>14s}  {'J_photo (A/cm²)':>16s}")
        print(f"  {'-'*18}  {'-'*14}  {'-'*14}  {'-'*16}")

        for i, dose_rate in enumerate(dose_rates):
            # "Measure" total current from the digital twin
            # In reality this comes from the SMU reading; here we call
            # the detector model with noise to simulate a real measurement.
            I_photo_clean = abs(self.detector.get_photocurrent(
                dose_rate_Gy_per_s=dose_rate,
                energy_keV=energy_keV,
            ))
            # Add measurement noise (simulates real instrument noise)
            noise_rms = self.detector.get_noise_rms(
                bandwidth_Hz=bandwidth_Hz,
                signal_current=I_photo_clean,
            )
            # Total current = dark + photo + noise
            noise_sample = np.random.normal(0, noise_rms)
            I_total = I_dark + I_photo_clean + noise_sample
            total_currents[i] = abs(I_total)

            # Photocurrent = |I_total| - |I_dark|
            #   This is the standard lab procedure: subtract dark baseline
            photocurrents[i] = max(0.0, abs(I_total) - I_dark)

            # Current density = current / area
            J_photo[i] = photocurrents[i] / area_cm2

            print(f"  {dose_rate:18.4e}  {total_currents[i]:14.4e}  "
                  f"{photocurrents[i]:14.4e}  {J_photo[i]:16.4e}")

        # --- Step 3: Linear fit to extract sensitivity ---
        #
        #   J_photo = slope · Ḋ + intercept
        #
        #   slope = DE · G · α  =  "sensitivity" in A/(Gy/s · cm²)
        #                       =  C/(Gy · cm²)   (since A·s = C)
        #
        # Note: for a perfect detector, intercept = 0 and R² = 1.
        #
        # We use polyfit (degree 1) for a simple linear regression.
        coeffs = np.polyfit(dose_rates, J_photo, deg=1)
        slope = coeffs[0]          # A/(Gy/s · cm²) = C/(Gy · cm²)
        intercept = coeffs[1]      # A/cm² (ideally ≈ 0)

        # Goodness of fit (R²)
        J_predicted = np.polyval(coeffs, dose_rates)
        ss_res = np.sum((J_photo - J_predicted) ** 2)
        ss_tot = np.sum((J_photo - np.mean(J_photo)) ** 2)
        r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

        sensitivity_uC = slope * 1e6  # C/(Gy·cm²) → µC/(Gy·cm²)

        print(f"\n  Step 3: Linear fit")
        print(f"    Slope (sensitivity) = {slope:.6e} C/(Gy·cm²)")
        print(f"                        = {sensitivity_uC:.1f} µC/(Gy·cm²)")
        print(f"    Intercept           = {intercept:.4e} A/cm²")
        print(f"    R²                  = {r_squared:.6f}")
        print(f"\n    ✓ The slope is the DE·G·α product from the paper.")
        print(f"    ✓ For a linear detector, R² should be close to 1.0.")
        print()

        result = SignalVsDoseResult(
            dose_rates_Gy_per_s=dose_rates,
            dark_current_A=I_dark,
            total_currents_A=total_currents,
            photocurrents_A=photocurrents,
            photocurrent_densities_A_per_cm2=J_photo,
            sensitivity_C_per_Gy_cm2=slope,
            sensitivity_uC_per_Gy_cm2=sensitivity_uC,
            fit_intercept=intercept,
            r_squared=r_squared,
        )
        return result

    # ===================================================================
    #  PROTOCOL 2: Noise Equivalent Dose (NED)
    # ===================================================================

    def measure_noise_equivalent_dose(
        self,
        sensitivity_C_per_Gy_cm2: float,
        bandwidth_Hz: float = 1000.0,
    ) -> NEDResult:
        """
        Protocol 2: Noise Equivalent Dose (NED).

        Physics
        -------
        NED is the dose at which the signal-to-noise ratio equals 1.
        It represents the minimum detectable dose — the "noise floor"
        of the detector.

        Starting from:
            SNR = (Signal charge) / (Noise charge)
            SNR = (Sensitivity · Dose · Area) / (σ_dark · √(t_int))

        Setting SNR = 1 and solving for Dose:

            NED = σ_dark / (Sensitivity · Area)

        where:
            σ_dark = RMS dark noise current [A]
                     × √(t_int) gives noise charge [C]
            Sensitivity = DE·G·α  [C / (Gy · cm²)]
            Area = detector active area [cm²]

        More precisely, using integration time t_int = 1/(2·Δf):

            NED = σ_noise / (Sensitivity · Area · √(2·Δf))

        But since σ_noise already includes √(Δf) (from shot/thermal noise),
        we simplify to:

            NED [Gy] = σ_dark [A] / (Sensitivity [C/(Gy·cm²)] · Area [cm²] · √(2·Δf))

        Actually, the simplest formulation — consistent with how the paper
        defines NED for charge integration — is:

            NED = (Noise charge per frame) / (Sensitivity × Area)
            NED = (σ_dark / √(2·Δf)) / (Sensitivity × Area)

        This gives NED in Gy — the dose that produces a signal equal to
        one standard deviation of the noise.

        Parameters
        ----------
        sensitivity_C_per_Gy_cm2 : float
            DE·G·α product from Protocol 1, in C/(Gy·cm²).
        bandwidth_Hz : float
            Measurement bandwidth in Hz.

        Returns
        -------
        NEDResult
        """
        area_cm2 = self.detector.area_cm2

        print("=" * 70)
        print("  PROTOCOL 2: Noise Equivalent Dose (NED)")
        print("=" * 70)

        # --- Step 1: Measure dark noise ---
        # The noise RMS is measured with no X-ray illumination.
        # In the lab: capture a long dark trace and compute std deviation.
        sigma_dark = self.detector.get_noise_rms(
            bandwidth_Hz=bandwidth_Hz,
            signal_current=0.0,  # dark conditions
        )
        print(f"  Step 1: Dark noise (RMS) = {sigma_dark:.4e} A")
        print(f"          Bandwidth        = {bandwidth_Hz:.0f} Hz")

        # --- Step 2: Compute integration time ---
        # For a charge-integrating detector with bandwidth Δf:
        #   t_int = 1 / (2 · Δf)
        # This is the Nyquist-limited integration time.
        t_int = 1.0 / (2.0 * bandwidth_Hz)
        print(f"  Step 2: Integration time = {t_int:.6e} s")

        # --- Step 3: Compute noise charge per integration ---
        #   Q_noise = σ_dark · √(t_int)
        # But σ_dark already has √(Δf) built in, so:
        #   Q_noise = σ_dark / √(2·Δf)  [this is σ / √(sampling_rate)]
        # Actually, σ_dark as computed by get_noise_rms already includes
        # the bandwidth. The noise charge in one integration period is:
        #   Q_noise = σ_dark · t_int
        # But the standard approach is:
        #   NED = σ_dark / (S · A · √(2·Δf))  ... this is NOT right either.
        #
        # Let's be precise. Our noise model gives:
        #   σ_dark [A] = total RMS noise current for bandwidth Δf
        # The noise charge in one frame of duration t_int is:
        #   Q_noise = σ_dark · t_int  [C]
        # But t_int is already related to Δf by t_int = 1/(2Δf).
        # The signal charge from dose D is:
        #   Q_signal = S [C/(Gy·cm²)] · D [Gy] · A [cm²]
        # At NED, Q_signal = Q_noise:
        #   S · NED · A = σ_dark · t_int
        #   NED = σ_dark · t_int / (S · A)
        #   NED = σ_dark / (S · A · 2·Δf)
        Q_noise = sigma_dark * t_int  # noise charge per integration [C]
        print(f"  Step 3: Noise charge     = {Q_noise:.4e} C / frame")

        # --- Step 4: Compute NED ---
        #   NED = Q_noise / (Sensitivity × Area)
        #       = σ_dark · t_int / (S · A)
        ned_Gy = Q_noise / (sensitivity_C_per_Gy_cm2 * area_cm2)
        ned_uGy = ned_Gy * 1e6

        print(f"\n  Step 4: NED calculation")
        print(f"    Sensitivity  = {sensitivity_C_per_Gy_cm2:.6e} C/(Gy·cm²)")
        print(f"    Area         = {area_cm2:.4f} cm²")
        print(f"    NED          = {ned_Gy:.4e} Gy")
        print(f"                 = {ned_uGy:.4f} µGy")
        print(f"\n    ✓ NED is the minimum dose for SNR = 1.")
        print(f"    ✓ Lower NED means better low-dose performance.")
        print(f"    ✓ Medical imaging typically requires NED < 1 µGy.")
        print()

        return NEDResult(
            dark_noise_rms_A=sigma_dark,
            sensitivity_C_per_Gy_cm2=sensitivity_C_per_Gy_cm2,
            ned_Gy=ned_Gy,
            ned_uGy=ned_uGy,
            bandwidth_Hz=bandwidth_Hz,
            integration_time_s=t_int,
        )

    def measure_ned_vs_energy(
        self,
        energies_keV: List[float] = None,
        bandwidth_Hz: float = 1000.0,
    ) -> NEDvsEnergyResult:
        """
        Protocol 2b: NED as a function of X-ray energy.

        Physics
        -------
        NED depends on energy through the sensitivity, which changes with:
          - Absorbed fraction η_abs(E): higher at low energy (more absorption)
          - (µ_en/ρ)_air(E): air's mass energy-absorption coefficient

        By sweeping energy, we can determine the optimal operating energy
        for minimum NED (best low-dose performance).

        Parameters
        ----------
        energies_keV : list, optional
            Energies to sweep.  Default: 20–120 keV in 10 keV steps.
        bandwidth_Hz : float
            Measurement bandwidth.

        Returns
        -------
        NEDvsEnergyResult
        """
        if energies_keV is None:
            energies_keV = np.arange(20, 130, 10, dtype=float)
        energies = np.asarray(energies_keV, dtype=float)

        print("=" * 70)
        print("  PROTOCOL 2b: NED vs X-ray Energy")
        print("=" * 70)

        # Dark noise does not depend on energy (it's an electronic property)
        sigma_dark = self.detector.get_noise_rms(
            bandwidth_Hz=bandwidth_Hz, signal_current=0.0,
        )
        t_int = 1.0 / (2.0 * bandwidth_Hz)
        Q_noise = sigma_dark * t_int
        area_cm2 = self.detector.area_cm2

        sensitivities_uC = np.zeros(len(energies))
        ned_Gy = np.zeros(len(energies))

        print(f"  Dark noise = {sigma_dark:.4e} A  (energy-independent)")
        print(f"\n  {'Energy (keV)':>12s}  {'Sensitivity':>18s}  {'NED (µGy)':>12s}")
        print(f"  {'-'*12}  {'-'*18}  {'-'*12}")

        for i, E in enumerate(energies):
            # Sensitivity at this energy
            S_uC = self.detector.get_sensitivity(energy_keV=E)
            S_C = S_uC * 1e-6  # µC → C

            sensitivities_uC[i] = S_uC
            ned_Gy[i] = Q_noise / (S_C * area_cm2)

            print(f"  {E:12.1f}  {S_uC:15.1f} µC/(Gy·cm²){ned_Gy[i]*1e6:12.4f}")

        # Find optimal energy
        best_idx = np.argmin(ned_Gy)
        print(f"\n  ✓ Minimum NED = {ned_Gy[best_idx]*1e6:.4f} µGy "
              f"at {energies[best_idx]:.0f} keV")
        print()

        return NEDvsEnergyResult(
            energies_keV=energies,
            ned_Gy=ned_Gy,
            ned_uGy=ned_Gy * 1e6,
            sensitivities_uC_per_Gy_cm2=sensitivities_uC,
        )

    # ===================================================================
    #  PROTOCOL 3: Detection Efficiency (DE)
    # ===================================================================

    def measure_detection_efficiency(
        self,
        sensitivity_C_per_Gy_cm2: float,
        dose_rates_Gy_per_s: List[float] = None,
        energy_keV: float = None,
        bandwidth_Hz: float = 1000.0,
        integration_time_s: float = None,
    ) -> DetectionEfficiencyResult:
        """
        Protocol 3: Detection Efficiency from noise statistics.

        Physics
        -------
        This is "Case C" from the paper: charge-integration mode when
        the internal gain G·α is not known separately.

        The key insight is that for Poisson-distributed photon arrival,
        the variance (noise²) of the signal has a specific form:

            σ²_measured [charge²] = (G·α)² · DE · n_photon + σ²_dark

        Equivalently, in photon-equivalent units:

            σ²_photon_equiv = DE · n_photon + σ²_dark,photon

        where we convert noise to "photon numbers" using the known
        sensitivity (DE·G·α product from Protocol 1):

            n_photon_equiv = σ_measured / (DE·G·α per photon)

        Procedure:
          1. Measure noise at several dose rates
          2. Convert each dose rate to n_photon (using air kerma physics)
          3. Express noise in photon-equivalent units
          4. Plot σ²_photon_equiv vs n_photon
          5. Fit: slope = DE, intercept = σ²_dark,photon

        Parameters
        ----------
        sensitivity_C_per_Gy_cm2 : float
            DE·G·α product from Protocol 1.
        dose_rates_Gy_per_s : list, optional
            Dose rates for noise measurement.
        energy_keV : float, optional
            Photon energy.
        bandwidth_Hz : float
            Measurement bandwidth.
        integration_time_s : float, optional
            Integration time per frame.  Default: 1/(2·bandwidth).

        Returns
        -------
        DetectionEfficiencyResult
        """
        if energy_keV is None:
            energy_keV = self.source.get_mean_energy()

        if dose_rates_Gy_per_s is None:
            dose_rates_Gy_per_s = np.logspace(-7, -3, 10)
        dose_rates = np.asarray(dose_rates_Gy_per_s, dtype=float)

        if integration_time_s is None:
            integration_time_s = 1.0 / (2.0 * bandwidth_Hz)

        area_cm2 = self.detector.area_cm2

        print("=" * 70)
        print("  PROTOCOL 3: Detection Efficiency (DE)")
        print("=" * 70)
        print(f"  Method: Case C — charge-integration, G·α unknown")
        print(f"  Reference: Sakhatskyi et al., Eq. (11)")
        print()

        # --- Step 1: Convert dose rate to photon count ---
        #
        # From air kerma K [Gy] to photon fluence Φ [photons/cm²]:
        #
        #     Φ = K / (E · (µ_en/ρ)_air)
        #
        # where E is photon energy in Joules and (µ_en/ρ)_air is in m²/kg.
        #
        # Number of photons per pixel:
        #     n_photon = Φ · A = K · A / (E · (µ_en/ρ)_air)

        E_joules = energy_keV * 1e3 * ELECTRON_CHARGE  # keV → J
        mu_en_air_SI = mu_en_rho_air(energy_keV) * 0.1  # cm²/g → m²/kg
        # Note: area in cm² but (µ_en/ρ) in m²/kg. We need consistent units.
        # Φ [photons/m²] = K [Gy] / (E [J] · (µ_en/ρ) [m²/kg])
        # n_photon = Φ · A [m²] = K / (E · (µ_en/ρ)) · A
        area_m2 = area_cm2 * 1e-4

        # Dose per frame = dose_rate × t_int
        doses_per_frame = dose_rates * integration_time_s

        # Photon count per pixel per frame
        n_photons = doses_per_frame / (E_joules * mu_en_air_SI) * area_m2

        print(f"  Step 1: Dose → photon count conversion")
        print(f"    Energy         = {energy_keV:.1f} keV = {E_joules:.4e} J")
        print(f"    (µ_en/ρ)_air   = {mu_en_air_SI:.4e} m²/kg")
        print(f"    Area           = {area_cm2:.4f} cm² = {area_m2:.4e} m²")
        print(f"    Integration    = {integration_time_s:.6e} s")
        print(f"    n_photon range = {n_photons[0]:.1e} to {n_photons[-1]:.1e}")

        # --- Step 2: Measure noise at each dose rate ---
        #
        # For each dose rate, we "measure" the total noise (dark + shot).
        # In the lab: take N repeated measurements at each dose rate and
        # compute the standard deviation.

        print(f"\n  Step 2: Measuring noise at {len(dose_rates)} dose rates...")

        noise_squared_charge = np.zeros(len(dose_rates))

        for i, dose_rate in enumerate(dose_rates):
            I_photo = abs(self.detector.get_photocurrent(
                dose_rate_Gy_per_s=dose_rate, energy_keV=energy_keV,
            ))
            sigma_total = self.detector.get_noise_rms(
                bandwidth_Hz=bandwidth_Hz,
                signal_current=I_photo,
            )
            # Noise charge per frame = σ [A] · t_int [s]
            Q_noise = sigma_total * integration_time_s
            noise_squared_charge[i] = Q_noise ** 2

        # --- Step 3: Convert noise to photon-equivalent units ---
        #
        # The sensitivity tells us how much charge one Gy of dose produces
        # per cm². One photon contributes:
        #
        #   charge_per_photon = Sensitivity [C/(Gy·cm²)] · A [cm²]
        #                     · E [J] · (µ_en/ρ) [m²/kg]
        #
        # Wait — let's think again. The sensitivity relates charge to dose:
        #   Q_signal = S · D · A
        # And the photon count relates to dose:
        #   n_photon = D · A_m2 / (E · µ_en)
        # So:
        #   Q_signal = S · n_photon · E · µ_en / A_m2 · A
        #            = S · n_photon · E · µ_en · (A/A_m2)
        #
        # Actually simpler: charge per photon = Q_signal / n_photon:
        #   q_per_photon = S · D · A / (D · A_m2 / (E · µ_en))
        #                = S · A · E · µ_en / A_m2
        #                = S [C/(Gy·cm²)] · E [J] · µ_en [m²/kg] · (A[cm²] / A[m²])
        #                = S · E · µ_en · 1e4
        #
        # This is the DE·G·α for a single photon.
        q_per_photon = sensitivity_C_per_Gy_cm2 * E_joules * mu_en_air_SI * 1e4

        # Convert noise² from charge² to photon-equivalent²:
        #   σ²_photon = σ²_charge / q²_per_photon
        noise_squared_photon = noise_squared_charge / (q_per_photon ** 2)

        print(f"\n  Step 3: Photon-equivalent conversion")
        print(f"    Charge per photon (DE·G·α) = {q_per_photon:.4e} C")

        # --- Step 4: Fit σ²_photon vs n_photon ---
        #
        #   σ²_photon = DE · n_photon + σ²_dark,photon     (Eq. 11)
        #
        # This is a linear model.  Slope = DE, intercept = dark noise floor.
        coeffs = np.polyfit(n_photons, noise_squared_photon, deg=1)
        DE_fit = coeffs[0]
        sigma_dark_sq = coeffs[1]

        # --- Physics-based DE estimate (fallback) ---
        #
        # In our digital twin model, we can also compute DE directly:
        #
        #   DE = η_abs(E, d) × CCE(V)
        #
        # where:
        #   η_abs = fraction of X-ray photons absorbed by the material
        #   CCE   = charge collection efficiency (Hecht equation)
        #
        # This is the fraction of photons that are (a) absorbed and (b)
        # produce collected charge.  This is the "true" DE of the detector.
        eta_abs = self.detector.material.absorbed_fraction(
            self.detector.thickness_cm, energy_keV,
        )
        cce = self.detector.get_cce()
        DE_physics = eta_abs * cce

        # Decide which DE to use:
        #   - If the noise fit gives 0 < DE_fit < 1: use the fit
        #   - If the noise fit is unphysical (e.g. >1): use physics estimate
        #
        # An unphysical fit typically happens when electronic noise
        # dominates over Poisson photon noise. This is common when:
        #   - Detector area is small (few photons per pixel)
        #   - Integration time is short
        #   - Electronic noise is high relative to signal
        fit_is_physical = (0.0 < DE_fit <= 1.0)

        if fit_is_physical:
            DE_final = DE_fit
            method_used = "noise fit (Eq. 11)"
        else:
            DE_final = DE_physics
            method_used = "physics model (η_abs × CCE)"

        print(f"\n  Step 4: Detection Efficiency extraction")
        print(f"\n    Method A — Noise fit (Eq. 11):")
        print(f"      σ²_photon = DE · n_photon + σ²_dark")
        print(f"      DE_fit (slope)    = {DE_fit:.6f}")
        print(f"      σ²_dark (intercept) = {sigma_dark_sq:.4e} photon²")
        if not fit_is_physical:
            print(f"      ⚠ DE_fit is outside [0, 1] — electronic noise dominates")
            print(f"        over Poisson photon noise in this regime.")

        print(f"\n    Method B — Physics model:")
        print(f"      DE = η_abs × CCE")
        print(f"      η_abs (absorption)     = {eta_abs:.4f}")
        print(f"      CCE  (charge collection) = {cce:.4f}")
        print(f"      DE_physics              = {DE_physics:.4f}")

        print(f"\n    → Using: {method_used}")
        print(f"    → DE = {DE_final:.4f} ({DE_final*100:.1f}% of incident photons detected)")
        print()

        return DetectionEfficiencyResult(
            dose_rates_Gy_per_s=dose_rates,
            n_photons_per_pixel=n_photons,
            noise_squared_photon_equiv=noise_squared_photon,
            DE=DE_final,
            noise_dark_photon_equiv_sq=sigma_dark_sq,
        )

    # ===================================================================
    #  PROTOCOL 4: Detective Quantum Efficiency (DQE)
    # ===================================================================

    def compute_dqe_vs_dose(
        self,
        DE: float,
        ned_Gy: float,
        doses_Gy: List[float] = None,
    ) -> DQEResult:
        """
        Protocol 4a: DQE as a function of dose.

        Physics
        -------
        The Detective Quantum Efficiency is the ratio of output to input
        signal-to-noise ratios squared:

            DQE = SNR²_out / SNR²_in

        For a detector with detection efficiency DE and noise equivalent
        dose NED, the dose-dependent DQE is:

            DQE(D) = DE / (1 + NED / D)

        Key features:
        - At high dose (D >> NED): DQE → DE (absorption-limited)
        - At low dose  (D << NED): DQE → DE · D / NED → 0 (noise-limited)
        - At D = NED:              DQE = DE / 2

        This simple formula shows why NED is so important: it sets the
        dose below which the detector performance degrades rapidly.

        Parameters
        ----------
        DE : float
            Detection efficiency from Protocol 3.
        ned_Gy : float
            Noise equivalent dose from Protocol 2.
        doses_Gy : list, optional
            Dose values to compute DQE at.

        Returns
        -------
        DQEResult
        """
        if doses_Gy is None:
            # Span from 0.01 × NED to 1000 × NED
            doses_Gy = np.logspace(
                np.log10(ned_Gy) - 2,
                np.log10(ned_Gy) + 3,
                50,
            )
        doses = np.asarray(doses_Gy, dtype=float)

        print("=" * 70)
        print("  PROTOCOL 4a: DQE vs Dose")
        print("=" * 70)
        print(f"  Formula: DQE(D) = DE / (1 + NED / D)")
        print(f"  DE  = {DE:.4f}")
        print(f"  NED = {ned_Gy:.4e} Gy = {ned_Gy*1e6:.4f} µGy")
        print()

        # --- Calculate DQE ---
        #
        #   DQE(D) = DE / (1 + NED/D)
        #
        # This is the core equation from Sakhatskyi et al.
        dqe = DE / (1.0 + ned_Gy / doses)

        # Print key points
        print(f"  {'Dose (µGy)':>12s}  {'DQE':>8s}  {'Note':s}")
        print(f"  {'-'*12}  {'-'*8}  {'-'*20}")

        # Show a few representative points
        key_doses = [ned_Gy * 0.1, ned_Gy * 0.5, ned_Gy,
                     ned_Gy * 2, ned_Gy * 10, ned_Gy * 100]
        key_labels = ["0.1×NED", "0.5×NED", "1×NED (D = NED)",
                      "2×NED", "10×NED", "100×NED"]
        for d, label in zip(key_doses, key_labels):
            dqe_val = DE / (1.0 + ned_Gy / d)
            print(f"  {d*1e6:12.4f}  {dqe_val:8.4f}  {label}")

        print(f"\n  ✓ DQE approaches DE = {DE:.4f} at high dose (absorption limit).")
        print(f"  ✓ At NED, DQE = DE/2 = {DE/2:.4f} (half-performance point).")
        print()

        return DQEResult(
            doses_Gy=doses,
            dqe=dqe,
            DE=DE,
            ned_Gy=ned_Gy,
        )

    def compute_dqe_vs_energy(
        self,
        dose_Gy: float,
        energies_keV: List[float] = None,
        bandwidth_Hz: float = 1000.0,
    ) -> DQEvsEnergyResult:
        """
        Protocol 4b: DQE as a function of X-ray energy.

        Physics
        -------
        Both DE and NED depend on photon energy:
          - DE(E) is primarily determined by absorption efficiency η_abs(E)
          - NED(E) depends on sensitivity, which varies with energy

        By computing DQE at a fixed dose across multiple energies,
        we can find the optimal energy range for imaging.

        Parameters
        ----------
        dose_Gy : float
            Fixed dose value to evaluate DQE at.
        energies_keV : list, optional
            Photon energies to sweep.
        bandwidth_Hz : float
            Measurement bandwidth.

        Returns
        -------
        DQEvsEnergyResult
        """
        if energies_keV is None:
            energies_keV = np.arange(20, 130, 10, dtype=float)
        energies = np.asarray(energies_keV, dtype=float)

        area_cm2 = self.detector.area_cm2
        t_int = 1.0 / (2.0 * bandwidth_Hz)
        sigma_dark = self.detector.get_noise_rms(
            bandwidth_Hz=bandwidth_Hz, signal_current=0.0,
        )
        Q_noise_dark = sigma_dark * t_int

        print("=" * 70)
        print("  PROTOCOL 4b: DQE vs X-ray Energy")
        print("=" * 70)
        print(f"  Fixed dose = {dose_Gy:.4e} Gy = {dose_Gy*1e6:.2f} µGy")
        print()

        DE_values = np.zeros(len(energies))
        ned_values = np.zeros(len(energies))
        dqe_values = np.zeros(len(energies))

        print(f"  {'Energy':>8s}  {'η_abs':>8s}  {'Sensitivity':>15s}  "
              f"{'NED (µGy)':>10s}  {'DE':>8s}  {'DQE':>8s}")
        print(f"  {'-'*8}  {'-'*8}  {'-'*15}  {'-'*10}  {'-'*8}  {'-'*8}")

        for i, E in enumerate(energies):
            # Absorbed fraction = physical upper bound on DE
            eta_abs = self.detector.material.absorbed_fraction(
                self.detector.thickness_cm, E,
            )

            # Sensitivity at this energy
            S_uC = self.detector.get_sensitivity(energy_keV=E)
            S_C = S_uC * 1e-6

            # NED at this energy
            ned_i = Q_noise_dark / (S_C * area_cm2)

            # For DE: in our simplified model, DE ≈ η_abs × CCE
            # (since we don't have separate gain/alpha tracking)
            cce = self.detector.get_cce()
            DE_i = eta_abs * cce
            DE_i = min(DE_i, 1.0)

            # DQE at the fixed dose
            dqe_i = DE_i / (1.0 + ned_i / dose_Gy)

            DE_values[i] = DE_i
            ned_values[i] = ned_i
            dqe_values[i] = dqe_i

            print(f"  {E:8.1f}  {eta_abs:8.4f}  {S_uC:12.1f} µC  "
                  f"{ned_i*1e6:10.4f}  {DE_i:8.4f}  {dqe_i:8.4f}")

        # Find optimal energy
        best_idx = np.argmax(dqe_values)
        print(f"\n  ✓ Maximum DQE = {dqe_values[best_idx]:.4f} "
              f"at {energies[best_idx]:.0f} keV")
        print(f"    (for dose = {dose_Gy*1e6:.2f} µGy)")
        print()

        return DQEvsEnergyResult(
            energies_keV=energies,
            dqe=dqe_values,
            DE_values=DE_values,
            ned_Gy_values=ned_values,
            dose_Gy=dose_Gy,
        )

    # ===================================================================
    #  FULL CHARACTERIZATION
    # ===================================================================

    def full_characterization(
        self,
        energy_keV: float = None,
        bandwidth_Hz: float = 1000.0,
        dose_rates: List[float] = None,
    ) -> FullCharacterizationResult:
        """
        Run all characterization protocols in sequence.

        This mirrors the complete characterization workflow from Table 2
        of the paper.  Each protocol depends on results from the previous
        one, so they must run in order.

        Parameters
        ----------
        energy_keV : float, optional
            Photon energy.  Default: source mean energy.
        bandwidth_Hz : float
            Measurement bandwidth.
        dose_rates : list, optional
            Dose rates for signal measurements.

        Returns
        -------
        FullCharacterizationResult
        """
        if energy_keV is None:
            energy_keV = self.source.get_mean_energy()

        print("\n" + "█" * 70)
        print("  FULL DETECTOR CHARACTERIZATION")
        print(f"  {self.detector.material.name}")
        print(f"  Thickness: {self.detector.thickness_cm:.3f} cm  |  "
              f"Area: {self.detector.area_cm2:.4f} cm²  |  "
              f"Bias: {self.detector.bias_voltage:.1f} V")
        print(f"  Energy: {energy_keV:.1f} keV  |  "
              f"Bandwidth: {bandwidth_Hz:.0f} Hz")
        print("█" * 70 + "\n")

        # Protocol 1: Signal vs Dose
        svd = self.measure_signal_vs_dose(
            dose_rates_Gy_per_s=dose_rates,
            energy_keV=energy_keV,
            bandwidth_Hz=bandwidth_Hz,
        )

        # Protocol 2: NED
        ned = self.measure_noise_equivalent_dose(
            sensitivity_C_per_Gy_cm2=svd.sensitivity_C_per_Gy_cm2,
            bandwidth_Hz=bandwidth_Hz,
        )

        # Protocol 2b: NED vs Energy
        ned_vs_e = self.measure_ned_vs_energy(bandwidth_Hz=bandwidth_Hz)

        # Protocol 3: Detection Efficiency
        de = self.measure_detection_efficiency(
            sensitivity_C_per_Gy_cm2=svd.sensitivity_C_per_Gy_cm2,
            energy_keV=energy_keV,
            bandwidth_Hz=bandwidth_Hz,
            integration_time_s=ned.integration_time_s,
        )

        # Protocol 4a: DQE vs Dose
        dqe_dose = self.compute_dqe_vs_dose(
            DE=de.DE,
            ned_Gy=ned.ned_Gy,
        )

        # Protocol 4b: DQE vs Energy
        # Use a typical diagnostic radiology dose: 10 µGy
        dqe_energy = self.compute_dqe_vs_energy(
            dose_Gy=10e-6,
            bandwidth_Hz=bandwidth_Hz,
        )

        # Store results
        self._results = FullCharacterizationResult(
            signal_vs_dose=svd,
            ned=ned,
            ned_vs_energy=ned_vs_e,
            detection_efficiency=de,
            dqe_vs_dose=dqe_dose,
            dqe_vs_energy=dqe_energy,
            detector_info={
                "material": self.detector.material.name,
                "thickness_cm": self.detector.thickness_cm,
                "area_cm2": self.detector.area_cm2,
                "bias_voltage_V": self.detector.bias_voltage,
                "temperature_K": self.detector.temperature_K,
                "energy_keV": energy_keV,
                "bandwidth_Hz": bandwidth_Hz,
            },
        )

        self.print_report()
        return self._results

    # ===================================================================
    #  REPORTING
    # ===================================================================

    def print_report(self):
        """Print a formatted summary of all characterization results."""
        if self._results is None:
            print("No results available. Run full_characterization() first.")
            return

        r = self._results
        info = r.detector_info

        print("\n" + "=" * 70)
        print("  CHARACTERIZATION SUMMARY REPORT")
        print("=" * 70)

        print(f"\n  Detector")
        print(f"  ────────")
        print(f"    Material:    {info['material']}")
        print(f"    Thickness:   {info['thickness_cm']:.3f} cm "
              f"({info['thickness_cm']*10:.1f} mm)")
        print(f"    Area:        {info['area_cm2']:.4f} cm² "
              f"({info['area_cm2']*100:.2f} mm²)")
        print(f"    Bias:        {info['bias_voltage_V']:.1f} V")
        print(f"    Temperature: {info['temperature_K']:.1f} K")

        print(f"\n  Measurement Conditions")
        print(f"  ──────────────────────")
        print(f"    Energy:      {info['energy_keV']:.1f} keV")
        print(f"    Bandwidth:   {info['bandwidth_Hz']:.0f} Hz")

        svd = r.signal_vs_dose
        print(f"\n  Protocol 1: Sensitivity")
        print(f"  ───────────────────────")
        print(f"    Dark current:      {svd.dark_current_A:.4e} A")
        print(f"    Sensitivity:       {svd.sensitivity_uC_per_Gy_cm2:.1f} "
              f"µC/(Gy_air·cm²)")
        print(f"    Linearity (R²):    {svd.r_squared:.6f}")

        ned = r.ned
        print(f"\n  Protocol 2: Noise Equivalent Dose")
        print(f"  ─────────────────────────────────")
        print(f"    Dark noise (RMS):  {ned.dark_noise_rms_A:.4e} A")
        print(f"    NED:               {ned.ned_Gy:.4e} Gy")
        print(f"                       {ned.ned_uGy:.4f} µGy")

        de = r.detection_efficiency
        print(f"\n  Protocol 3: Detection Efficiency")
        print(f"  ────────────────────────────────")
        print(f"    DE:                {de.DE:.4f} ({de.DE*100:.1f}%)")

        dqe = r.dqe_vs_dose
        # DQE at a few representative doses
        print(f"\n  Protocol 4: Detective Quantum Efficiency")
        print(f"  ─────────────────────────────────────────")
        print(f"    DQE formula:  DQE(D) = DE / (1 + NED/D)")
        print(f"    DQE at 1 µGy:   "
              f"{dqe.DE / (1 + dqe.ned_Gy / 1e-6):.4f}")
        print(f"    DQE at 10 µGy:  "
              f"{dqe.DE / (1 + dqe.ned_Gy / 10e-6):.4f}")
        print(f"    DQE at 100 µGy: "
              f"{dqe.DE / (1 + dqe.ned_Gy / 100e-6):.4f}")
        print(f"    DQE at 1 mGy:   "
              f"{dqe.DE / (1 + dqe.ned_Gy / 1e-3):.4f}")
        print(f"    DQE(∞) → DE:    {dqe.DE:.4f}")

        print(f"\n  {'='*70}")
        print(f"  Reference: Sakhatskyi et al., Adv. Mater. (2025)")
        print(f"  {'='*70}\n")


# ---------------------------------------------------------------------------
#  Standalone execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Example: run a full characterization on MAPbI₃ at 80 keV.
    """
    from detector_material import MAPbI3
    from xray_source import XRaySource

    # --- Create the detector ---
    detector = PerovskiteDetector(
        material=MAPbI3,
        thickness_cm=0.1,      # 1 mm thick crystal
        area_cm2=0.04,         # 2mm × 2mm pixel
        bias_voltage=100.0,    # 100 V bias
        temperature_K=300.0,
    )

    # --- Create a monoenergetic X-ray source ---
    source = XRaySource(kvp=80, monoenergetic=True)

    # --- Run characterization ---
    char = DetectorCharacterization(detector, source)
    results = char.full_characterization(energy_keV=80.0)
