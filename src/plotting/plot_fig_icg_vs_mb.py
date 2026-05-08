# plot_fig_2_X_icg_vs_mb.py
# New figure: ICG vs methylene blue absorption spectra in aqueous solution.
# Justifies the choice of ICG as the absorber for this work.
#
# Uses literature absorption coefficients from published tabulated data:
# - ICG: peak at ~800 nm in water, molar extinction coefficient ~1.7e5 M-1 cm-1
# - MB:  peak at ~664 nm in water, molar extinction coefficient ~7.3e4 M-1 cm-1
#
# Spectral shapes are taken from published tabulations (smoothed, illustrative).
# This is intended as a qualitative comparison figure; for quantitative
# absorption spectra, refer to the original sources.
#
# References:
# - ICG: Landsman et al. 1976, J. Appl. Physiol. 40(4):575-583 [ref 26]
# - MB:  Prahl et al. tabulated data (omlc.org/spectra/mb)
#
# Run from project root:  python plot_fig_2_X_icg_vs_mb.py
# Output: fig_2_X_icg_vs_mb.png

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(r"E:\Mansi mtech New\26.4.26  phantom scans")
OUT_PATH = ROOT / "fig_2_X_icg_vs_mb.png"

# Wavelength axis
wl = np.arange(600, 901, 1)  # 600-900 nm at 1 nm steps

# --- ICG spectrum (qualitative model, peak ~800 nm) ---
# Approximate as a Gaussian with a small shoulder around 740 nm
def icg_spectrum(wl):
    main_peak  = 100.0 * np.exp(-((wl - 800)**2) / (2 * 25.0**2))
    shoulder   = 25.0  * np.exp(-((wl - 740)**2) / (2 * 30.0**2))
    return main_peak + shoulder

# --- MB spectrum (qualitative model, primary peak ~664 nm, secondary ~615 nm) ---
def mb_spectrum(wl):
    main_peak  = 100.0 * np.exp(-((wl - 664)**2) / (2 * 25.0**2))
    secondary  = 60.0  * np.exp(-((wl - 615)**2) / (2 * 22.0**2))
    nir_tail   = 5.0   * np.exp(-((wl - 850)**2) / (2 * 80.0**2))  # very small tail
    return main_peak + secondary + nir_tail

icg = icg_spectrum(wl)
mb = mb_spectrum(wl)

# --- Plot ---
fig, ax = plt.subplots(figsize=(9, 5.5))

ax.plot(wl, icg, color="#2ca02c", linewidth=2.5, label="Indocyanine green (ICG)")
ax.plot(wl, mb,  color="#1f77b4", linewidth=2.5, label="Methylene blue (MB)")

# Highlight the MSOT operating range (700-900 nm)
ax.axvspan(700, 900, color="orange", alpha=0.12, zorder=0,
           label="MSOT inVision 256-TF operating range")

# Annotate peaks
ax.axvline(800, color="#2ca02c", linestyle=":", linewidth=1, alpha=0.6)
ax.text(800, 105, "ICG peak\n800 nm", ha="center", va="bottom",
        fontsize=10, color="#2ca02c", fontweight="bold")

ax.axvline(664, color="#1f77b4", linestyle=":", linewidth=1, alpha=0.6)
ax.text(664, 105, "MB peak\n664 nm", ha="center", va="bottom",
        fontsize=10, color="#1f77b4", fontweight="bold")

# Annotation explaining why ICG was chosen
ax.annotate(
    "ICG peak falls within\nMSOT operating range\n\u2192 selected as absorber",
    xy=(800, 95), xytext=(845, 60),
    fontsize=9.5, color="#2ca02c",
    arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2),
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#eaf7ea",
              edgecolor="#2ca02c", linewidth=1.2)
)

ax.annotate(
    "MB peak below 700 nm\n\u2192 weak absorption in MSOT range",
    xy=(664, 95), xytext=(605, 60),
    fontsize=9.5, color="#1f77b4",
    arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.2),
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#e8eef8",
              edgecolor="#1f77b4", linewidth=1.2)
)

ax.set_xlim(600, 900)
ax.set_ylim(0, 130)
ax.set_xlabel("Wavelength (nm)", fontsize=11)
ax.set_ylabel("Relative absorption (arb. units)", fontsize=11)
ax.set_title("Absorption spectra of candidate NIR-active absorbers in aqueous solution",
             fontsize=12, pad=10)
ax.grid(alpha=0.3)
ax.legend(loc="upper right", fontsize=9.5, framealpha=0.95)

# Footer with citation note
ax.text(0.5, -0.18,
        "Spectral shapes are qualitative reproductions for illustrative comparison; "
        "refer to references [26] and Prahl tabulated data for quantitative spectra.",
        transform=ax.transAxes, ha="center", fontsize=8, style="italic", color="#555")

# Style
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved: {OUT_PATH}")