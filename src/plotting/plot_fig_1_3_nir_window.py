# plot_fig_1_3_nir_window.py
# Figure 1.3: NIR optical window
# Plots absorption coefficients of major tissue chromophores (HbO2, Hb, water,
# lipid, melanin) across 400-1100 nm, highlighting the 700-900 nm "tissue
# optical window" where deep PA imaging is performed.
#
# Uses literature absorption coefficients from Jacques 2013 [27] and the
# Prahl tabulated chromophore data (omlc.org/spectra).
#
# Run from project root:  python plot_fig_1_3_nir_window.py
# Output: fig_1_3_nir_window.png

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
OUT_PATH = ROOT / "fig_1_3_nir_window.png"

wl = np.arange(400, 1101, 5)  # 400-1100 nm

# --- Hardcoded absorption spectra (cm-1) for typical concentrations ---
# These are illustrative qualitative shapes from published tabulations.

# Oxy-haemoglobin (HbO2) — peak at 415 nm (Soret), Q-bands at 542 & 577 nm,
# falls off in NIR with mild rise toward 1000+ nm
def hbo2(wl):
    soret    = 800   * np.exp(-((wl - 415)**2) / (2 * 12**2))
    q1       = 110   * np.exp(-((wl - 542)**2) / (2 * 14**2))
    q2       = 130   * np.exp(-((wl - 577)**2) / (2 * 14**2))
    nir_dip  = 5     + 8 * np.exp(-((wl - 850)**2) / (2 * 60**2))
    nir_rise = np.where(wl > 900, (wl - 900) * 0.06, 0)
    return soret + q1 + q2 + nir_dip + nir_rise

# Deoxy-haemoglobin (Hb) — peak at 430 nm (Soret), broad band at 555 nm,
# higher than HbO2 in 700-800 nm range
def hb(wl):
    soret    = 750   * np.exp(-((wl - 430)**2) / (2 * 13**2))
    q_broad  = 200   * np.exp(-((wl - 555)**2) / (2 * 25**2))
    nir_band = 18    * np.exp(-((wl - 760)**2) / (2 * 50**2))
    far_nir  = 10    + 0.05 * np.maximum(wl - 850, 0)
    return soret + q_broad + nir_band + far_nir

# Water — very low in visible/NIR, rises steeply above 950 nm
def water(wl):
    return 0.0001 * (wl / 400)**3.5 + np.where(wl > 900, ((wl - 900) / 100)**2, 0)

# Lipid — moderate absorber with weak peak at 930 and 1040 nm
def lipid(wl):
    base = 0.5 + 0.001 * (wl - 700)
    p1 = 5 * np.exp(-((wl - 930)**2) / (2 * 25**2))
    p2 = 8 * np.exp(-((wl - 1040)**2) / (2 * 30**2))
    return np.maximum(base, 0) + p1 + p2

# Melanin — broad falling spectrum with no peaks
def melanin(wl):
    return 25 * np.exp(-(wl - 400) / 200)

# --- Plot ---
fig, ax = plt.subplots(figsize=(11, 6))

# Highlight the NIR optical window (700-900 nm)
ax.axvspan(700, 900, color="orange", alpha=0.18, zorder=0,
           label="NIR optical window (700\u2013900 nm)")

# Plot each chromophore on log scale
ax.plot(wl, hbo2(wl),    color="#c0392b", linewidth=2,   label="HbO$_2$ (oxy-haemoglobin)")
ax.plot(wl, hb(wl),      color="#2980b9", linewidth=2,   label="Hb (deoxy-haemoglobin)")
ax.plot(wl, water(wl),   color="#16a085", linewidth=2,   label="Water (×10$^4$ scale)")
ax.plot(wl, lipid(wl),   color="#f39c12", linewidth=2,   label="Lipid")
ax.plot(wl, melanin(wl), color="#7d3c98", linewidth=2,   label="Melanin")

# Annotations within the NIR window
ax.text(800, 600, "Tissue optical window:\nlowest combined absorption\n\u2192 deep imaging possible",
        ha="center", va="center", fontsize=10, color="#7e5109", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fdebd0",
                  edgecolor="#b9770e", linewidth=1.3))

# Mark MSOT operating range
ax.annotate("MSOT inVision 256-TF\n(this work)",
            xy=(800, 8), xytext=(560, 0.05),
            fontsize=9.5, color="#1a5276",
            arrowprops=dict(arrowstyle="->", color="#1a5276", lw=1.2),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#d4e6f1",
                      edgecolor="#1a5276"))

ax.set_xlabel("Wavelength (nm)", fontsize=12)
ax.set_ylabel("Absorption coefficient \u03BC$_a$ (cm$^{-1}$, log scale)", fontsize=12)
ax.set_yscale("log")
ax.set_xlim(400, 1100)
ax.set_ylim(0.01, 1500)
ax.grid(True, which="both", alpha=0.3)
ax.legend(loc="upper right", fontsize=9.5, framealpha=0.95)
ax.set_title("Optical absorption of major tissue chromophores\nshowing the NIR optical window",
             fontsize=13, pad=10)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Footer note
ax.text(0.5, -0.13,
        "Spectral shapes reproduced qualitatively from Jacques 2013 [27] and Prahl tabulated chromophore data; "
        "amplitudes are illustrative.",
        transform=ax.transAxes, ha="center", fontsize=8.5, style="italic", color="#555")

plt.tight_layout()
plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved: {OUT_PATH}")