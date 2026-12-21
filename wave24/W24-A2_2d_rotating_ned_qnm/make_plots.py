"""
make_plots.py
Generates a 2x2 summary figure (hayward_2d_summary.png) for Wave 24 Agent 2.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

with open("kerr_benchmark_results.json") as f:
    kerr = json.load(f)
with open("hayward_2d_coupled_results.json") as f:
    hay = json.load(f)

spins = np.array(kerr["spins"])
grid = hay["rotating_2d_grid"]
l_ratios = [0.50, 0.90, 0.98]
colors = {0.50: "#2b6cb0", 0.90: "#dd6b20", 0.98: "#c53030"}

fig, axes = plt.subplots(2, 2, figsize=(12, 9.5), dpi=150)
fig.suptitle("Wave 24 Agent 2: Ab Initio 2D Rotating Hayward Magnetic-NED Perturbation Solver",
             fontsize=13, fontweight="bold", y=0.98)

# Panel (a): Kerr 2D Spectral Benchmark vs Exact Leaver
ax = axes[0, 0]
e22 = np.maximum(np.array(kerr["modes"]["(2,2,0)"]["rel_err_pct"]), 1e-16)
e33 = np.maximum(np.array(kerr["modes"]["(3,3,0)"]["rel_err_pct"]), 1e-16)
ax.semilogy(spins, e22, "o-", color="#1a365d", lw=2, label="(2,2,0) 2D vs Leaver")
ax.semilogy(spins, e33, "s--", color="#2f855a", lw=2, label="(3,3,0) 2D vs Leaver")
ax.axhline(0.5, color="#c53030", ls=":", lw=1.5, label="0.5% tolerance")
ax.set_xlabel("Dimensionless spin $a/M$")
ax.set_ylabel("Relative QNM error (%)")
ax.set_title("(a) Vacuum Kerr ($l=0$) 2D Benchmark")
ax.set_ylim(1e-16, 2.0)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8.5, loc="center right")

# Panel (b): Derived parameter-free kappa_rot_ab_initio(a, l)
ax = axes[0, 1]
for lr in l_ratios:
    sub = [r for r in grid if abs(r["l_over_lmax_a"] - lr) < 1e-6]
    a_v = [r["a"] for r in sub]
    kap = [r["kappa_rot_ab_initio"] for r in sub]
    ax.plot(a_v, kap, "o-", color=colors[lr], lw=2, label=f"$l/l_{{\\max}}(a) = {lr:.2f}$")
ax.axhspan(0.5, 1.0, color="gray", alpha=0.22, label=r"W23-A3 $\kappa_{\rm rot} \in [0.5, 1.0]$")
ax.set_xlabel("Dimensionless spin $a/M$")
ax.set_ylabel(r"$\kappa_{\rm rot}^{\rm ab\ initio}(a,l)$")
ax.set_title(r"(b) Derived Effective Rotational Coupling (No Free Params)")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8.5, loc="upper left")

# Panel (c): Polar vs Axial QNM shifts at l/l_max = 0.98
ax = axes[1, 0]
sub98 = [r for r in grid if abs(r["l_over_lmax_a"] - 0.98) < 1e-6]
a_v = [r["a"] for r in sub98]
dp = [r["polar_2d"]["rel_shift_pct"] for r in sub98]
da = [r["axial_2d"]["rel_shift_pct"] for r in sub98]
iso = [abs(r["polar_2d"]["rel_shift_pct"] - r["axial_2d"]["rel_shift_pct"]) for r in sub98]
ax.plot(a_v, dp, "o-", color="#c53030", lw=2, label=r"Polar $|\Delta\omega/\omega_{\rm Kerr}|$")
ax.plot(a_v, da, "s--", color="#2b6cb0", lw=2, label=r"Axial $|\Delta\omega/\omega_{\rm Kerr}|$")
ax.plot(a_v, iso, "^:", color="#6b46c1", lw=2, label=r"$||\Delta\omega_{\rm pol}| - |\Delta\omega_{\rm ax}||$")
ax.set_xlabel("Dimensionless spin $a/M$")
ax.set_ylabel("Relative QNM shift (%)")
ax.set_title(r"(c) Polar vs Axial Shifts ($l/l_{\max}(a)=0.98$)")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8.5, loc="upper left")

# Panel (d): ET-D Marginalized SNR_crit(3-sigma)
ax = axes[1, 1]
for lr in l_ratios:
    sub = [r for r in grid if abs(r["l_over_lmax_a"] - lr) < 1e-6]
    a_v = [r["a"] for r in sub]
    snr = [r["etd_snr_crit_3sigma"] for r in sub]
    ax.semilogy(a_v, snr, "o-", color=colors[lr], lw=2, label=f"$l/l_{{\\max}}(a) = {lr:.2f}$")
ax.axhline(50.0, color="gray", ls="--", lw=1.2, label="ET-D golden ringdown SNR~50")
ax.set_xlabel("Dimensionless spin $a/M$")
ax.set_ylabel(r"$\mathrm{SNR}_{\rm crit}(3\sigma)$ (ET-D, $M=60\,M_\odot$)")
ax.set_title(r"(d) ET-D Marginalized $3\sigma$ Distinguishability")
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8.5, loc="upper right")

plt.tight_layout(rect=[0, 0, 1, 0.955])
plt.savefig("hayward_2d_summary.png", dpi=150)
print("Saved hayward_2d_summary.png")
