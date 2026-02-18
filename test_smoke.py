"""
Smoke test for the perovskite detector digital twin.
Run with: python test_smoke.py
"""

import sys
import numpy as np

sys.path.insert(0, ".")

# Test 1: Import all modules
print("=== Import Tests ===")
from detector_material import MAPbI3, CsPbBr3

print(f"MAPbI3 bandgap: {MAPbI3.bandgap_eV} eV, mu_tau_e: {MAPbI3.mu_tau_e:.2e} cm2/V")
print(f"CsPbBr3 bandgap: {CsPbBr3.bandgap_eV} eV")

from charge_transport import hecht_cce, hecht_cce_bipolar, sensitivity, photocurrent

cce_10V = hecht_cce_bipolar(10, MAPbI3.mu_tau_e, MAPbI3.mu_tau_h, 0.1)
cce_100V = hecht_cce_bipolar(100, MAPbI3.mu_tau_e, MAPbI3.mu_tau_h, 0.1)
sens = sensitivity(MAPbI3, 10, 0.1, 50.0)
print(f"CCE at 10V, 1mm: {cce_10V:.4f}")
print(f"CCE at 100V, 1mm: {cce_100V:.4f}")
print(f"Sensitivity at 50keV, 10V: {sens:.2f} uC/(Gy*cm2)")

from noise_model import dark_current, shot_noise_rms, total_noise_rms

I_dark = dark_current(MAPbI3, 10, 0.1, 0.04, 300)
noise_rms = total_noise_rms(MAPbI3, 10, 0.1, 0.04, 1000)
print(f"Dark current at 10V: {I_dark:.2e} A")
print(f"Total noise RMS (1kHz BW): {noise_rms:.2e} A")

from detector import PerovskiteDetector

det = PerovskiteDetector()
fom = det.get_figures_of_merit()
print("\n=== Figures of Merit ===")
for k, v in fom.items():
    if isinstance(v, float):
        print(f"  {k}: {v:.4e}")
    else:
        print(f"  {k}: {v}")

# Test 2: IV curve
print("\n=== IV Curve (dark, no noise) ===")
v, i = det.iv_curve(v_start=-5, v_stop=5, n_points=11, add_noise=False)
for vv, ii in zip(v, i):
    print(f"  V={vv:+.1f}: I={ii:.3e} A")

# Test 3: Temporal
print("\n=== Temporal Response ===")
t = np.linspace(0, 1e-3, 100)
trace = det.temporal_trace(
    t, dose_rate_Gy_per_s=1e-3, t_on=1e-4, t_off=5e-4, add_noise=False
)
print(f"  Trace min: {np.min(trace):.3e} A")
print(f"  Trace max: {np.max(trace):.3e} A")

# Test 4: Virtual SMU
from virtual_smu import VirtualSMU

smu = VirtualSMU(det)
result = smu.sweep_iv(-2, 2, 21)
n_pts = result["n_points"]
sweep_type = result["sweep_type"]
print(f"\n=== Virtual SMU IV Sweep ===")
print(f"  Points: {n_pts}")
print(f"  Type: {sweep_type}")

# Test 5: Virtual Oscilloscope
from virtual_oscilloscope import VirtualOscilloscope

scope = VirtualOscilloscope(det)
trace_data = scope.capture_pulse(dose_rate_Gy_per_s=1e-3, pulse_duration_s=1e-4)
n_samples = len(trace_data["time_s"])
dur = trace_data["duration_s"]
print(f"\n=== Virtual Oscilloscope Pulse ===")
print(f"  Samples: {n_samples}")
print(f"  Duration: {dur:.4e} s")

# Test 6: Experiment runner
from experiment import ExperimentRunner

runner = ExperimentRunner(det)
dark_iv_result = runner.dark_iv(v_start=-5, v_stop=5, n_points=51)
dc = dark_iv_result.figures_of_merit["dark_current_at_bias_A"]
print(f"\n=== Experiment: Dark IV ===")
print(f"  Name: {dark_iv_result.name}")
print(f"  Dark current: {dc:.3e} A")

# Test 7: Schemas
from schemas import XRaySourceConfig, DetectorConfig, IVSweepRequest

print("\n=== Schemas ===")
print("  All Pydantic models imported successfully")

# Physical sanity checks
print("\n=== Sanity Checks ===")
assert 0 < cce_10V < 1, f"CCE should be in (0,1), got {cce_10V}"
assert cce_100V > cce_10V, "CCE should increase with voltage"
assert sens > 0, f"Sensitivity should be > 0, got {sens}"
assert I_dark > 0, f"Dark current should be > 0, got {I_dark}"
assert noise_rms > 0, f"Noise should be > 0, got {noise_rms}"
assert n_pts == 21, f"Expected 21 points, got {n_pts}"
print("  All sanity checks passed!")

print("\n=== ALL TESTS PASSED ===")
