#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov  2 22:00:13 2025

@author: florentcalvayrac
"""

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="RLC • Phasors & Résonance", layout="wide")
st.title("🔌 RLC Série • Phasors & Résonance (GBF)")

# -----------------------------
# Sliders (paramètres)
# -----------------------------
with st.sidebar:
    st.header("Paramètres RLC & GBF")
    R = st.slider("R (Ω)", 0.0, 500.0, 50.0, 1.0)
    L_mH = st.slider("L (mH)", 0.1, 500.0, 50.0, 0.1)
    C_uF = st.slider("C (µF)", 0.01, 1000.0, 10.0, 0.01)

    f = st.slider("Fréquence f (Hz)", 0.1, 50000.0, 1000.0, 0.1)
    Vs = st.slider("Amplitude source Vs (V rms)", 0.1, 50.0, 5.0, 0.1)
    Rg = st.slider("Résistance interne GBF Rg (Ω)", 0.0, 200.0, 50.0, 1.0)

    st.markdown("---")
    st.caption("Astuce : placez f proche de f₀ pour voir X_L ≈ X_C (compensation)")

# conversions d’unités
L = L_mH * 1e-3
C = C_uF * 1e-6
w = 2*np.pi*f
eps = 1e-30  # pour éviter /0

# -----------------------------
# Impédances (phasors)
# -----------------------------
Z_R = R + 0j
Z_L = 1j * w * L
Z_C = 1.0 / (1j * w * C + eps)   # = -j/(wC)
Z_series = Z_R + Z_L + Z_C
Z_total = Z_series + Rg  # vu par la source (Rg en série)

# Réactances
X_L = w*L
X_C = 1.0/(w*C + eps)
X_net = X_L - X_C

# Courant et tensions (rms)
I = Vs / (Z_total if abs(Z_total) > eps else np.inf)   # courant dans la chaîne complète
VR = I * Z_R
VL = I * Z_L
VC = I * Z_C
Vdipole = I * Z_series  # tension aux bornes de RLC (sans Rg)

# Fréquence de résonance (théorique série)
f0 = 1.0 / (2*np.pi*np.sqrt(L*C)) if L > 0 and C > 0 else np.nan

# -----------------------------
# Affichages scalaires
# -----------------------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("X_L = ωL (Ω)", f"{X_L:.2f}")
c2.metric("X_C = 1/(ωC) (Ω)", f"{X_C:.2f}")
c3.metric("X_net = X_L - X_C (Ω)", f"{X_net:.2f}")
c4.metric("f₀ résonance (Hz)", f"{f0:.1f}" if np.isfinite(f0) else "—")

c5, c6, c7, c8 = st.columns(4)
c5.metric("|Z_RLC| (Ω)", f"{abs(Z_series):.2f}")
c6.metric("arg(Z_RLC) (°)", f"{np.degrees(np.angle(Z_series)):.1f}")
c7.metric("I (A rms)", f"{abs(I):.4f}")
c8.metric("|V_RLC| (V rms)", f"{abs(Vdipole):.3f}")

st.markdown("---")

# -----------------------------
# 1) Plan complexe : Z_L, Z_C, Z_L+Z_C, Z_total
# -----------------------------
fig1, ax1 = plt.subplots(figsize=(6.5, 5.5))
ax1.axhline(0, color="gray", linewidth=1)
ax1.axvline(0, color="gray", linewidth=1)

def arrow(ax, z, label, color=None):
    ax.arrow(0, 0, z.real, z.imag, head_width=0.05*max(1, abs(z)),
             head_length=0.05*max(1, abs(z)), length_includes_head=True,
             linewidth=2, color=color)
    ax.text(z.real*1.05, z.imag*1.05, label, color=color, fontsize=10)

arrow(ax1, Z_L, "Z_L = jωL", color="tab:blue")
arrow(ax1, Z_C, "Z_C = 1/(jωC) = -j/(ωC)", color="tab:orange")
arrow(ax1, Z_L + Z_C, "Z_L + Z_C", color="tab:green")
arrow(ax1, Z_series, "Z_RLC = R + (Z_L+Z_C)", color="tab:red")

# repère et mise à l’échelle confortable
all_re = [Z_L.real, Z_C.real, (Z_L+Z_C).real, Z_series.real, 0]
all_im = [Z_L.imag, Z_C.imag, (Z_L+Z_C).imag, Z_series.imag, 0]
mre = max(1.0, np.max(np.abs(all_re)))
mim = max(1.0, np.max(np.abs(all_im)))
m = max(mre, mim)
ax1.set_xlim(-1.2*m, 1.2*m)
ax1.set_ylim(-1.2*m, 1.2*m)
ax1.set_xlabel("Re{Z} (Ω)")
ax1.set_ylabel("Im{Z} (Ω)")
ax1.set_title("Plan complexe (impédances phasorielles)")
ax1.grid(True)
st.pyplot(fig1, clear_figure=True)

# -----------------------------
# 2) Bode "lite" : |Z_RLC| et arg(Z_RLC) vs f
# -----------------------------
fmin, fmax = max(0.1, f/100), max(f*10, f0*10 if np.isfinite(f0) else 1e4)
fvec = np.logspace(np.log10(max(fmin, 0.1)), np.log10(max(fmax, 10)), 600)
wvec = 2*np.pi*fvec
ZL_vec = 1j*wvec*L
ZC_vec = 1.0/(1j*wvec*C + eps)
Zser_vec = R + ZL_vec + ZC_vec
mag = np.abs(Zser_vec)
arg = np.degrees(np.angle(Zser_vec))

colA, colB = st.columns(2)

with colA:
    fig2, ax2 = plt.subplots(figsize=(6,4.2))
    ax2.semilogx(fvec, mag)
    if np.isfinite(f0):
        ax2.axvline(f0, linestyle="--", color="gray", label=f"f₀ ≈ {f0:.1f} Hz")
        ax2.legend()
    ax2.set_xlabel("Fréquence (Hz)")
    ax2.set_ylabel("|Z_RLC| (Ω)")
    ax2.set_title("Module de l'impédance RLC (série)")
    ax2.grid(True, which="both")
    st.pyplot(fig2, clear_figure=True)

with colB:
    fig3, ax3 = plt.subplots(figsize=(6,4.2))
    ax3.semilogx(fvec, arg)
    if np.isfinite(f0):
        ax3.axvline(f0, linestyle="--", color="gray", label=f"f₀ ≈ {f0:.1f} Hz")
        ax3.legend()
    ax3.set_xlabel("Fréquence (Hz)")
    ax3.set_ylabel("Phase(Z_RLC) (°)")
    ax3.set_title("Phase de l'impédance RLC (série)")
    ax3.grid(True, which="both")
    st.pyplot(fig3, clear_figure=True)

# -----------------------------
# 3) Petit rappel théorique
# -----------------------------
with st.expander("📝 Rappel : compensation \(j\omega L\) vs \(1/(j\omega C)\)"):
    st.markdown(r"""
- **Inductance** : \(Z_L = j\omega L\) (vertical **vers le haut** sur le plan complexe).
- **Capacité** : \(Z_C = \frac{1}{j\omega C} = -\,\frac{j}{\omega C}\) (vertical **vers le bas**).
- En série, la **réactance** totale est \(X = X_L - X_C = \omega L - \frac{1}{\omega C}\).
- À la **résonance** \(f_0 = \frac{1}{2\pi\sqrt{LC}}\), on a \(X_L = X_C\) ⇒ \(X=0\).
  Donc \(Z_\text{RLC}(f_0) = R\) (pure résistance, phase 0°).
- Le graphe du **plan complexe** ci-dessus permet de **voir** la somme vectorielle
  \(Z_L + Z_C\) : près de \(f_0\), ces deux vecteurs verticaux **se compensent**.
""")