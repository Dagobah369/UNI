#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UNI — test de Bogomolny–Keating pour phi (correlation des espacements au decalage 1)
==================================================================================

Prediction sans parametre libre (Bogomolny, Bohigas, Leboeuf, Monastra 2006) :
les zeros a la hauteur E se comportent comme un CUE de dimension effective
    N_eff = ln(E / 2 pi) / sqrt(12 Lambda),   Lambda = 1.57314
La prediction de phi a la hauteur E est donc phi du CUE_N pour N = N_eff,
lue dans la table CUE simulee ci-dessous (interpolation lineaire).

Usage :
  python uni_bk_phi.py FICHIER_ZEROS HAUTEUR_T0
    FICHIER_ZEROS : un bloc de zeros d'Odlyzko (valeurs absolues, ou decalages
                    par rapport a T0 : seules les differences servent)
    HAUTEUR_T0    : hauteur du bloc, par exemple 1e21 ou 1e22
  python uni_bk_phi.py zeros6.txt                (balayage des 2 001 052 zeros)

Dependance : numpy
"""
import sys, re
import numpy as np

LAMBDA = 1.57314
TP = 2 * np.pi
# phi du CUE_N (espacements circulaires normalises), simulation Haar, erreur ~0,003
CUE = np.array([[2, -1.0], [3, -0.5], [4, -0.3997], [6, -0.3464], [9, -0.3232],
                [10, -0.3213], [11, -0.3179], [12, -0.3173], [13, -0.3154],
                [20, -0.3163], [40, -0.3099], [80, -0.3096], [160, -0.3073]])
PHI_INF = -0.307794


def n_eff(E):
    return np.log(E / TP) / np.sqrt(12 * LAMBDA)


def phi_bk(E):
    N = n_eff(E)
    if N >= CUE[-1, 0]:
        return PHI_INF
    return float(np.interp(N, CUE[:, 0], CUE[:, 1]))


def load(path):
    txt = open(path, errors="ignore").read()
    v = np.array([float(x) for x in re.findall(r"[-+]?\d+\.\d+", txt)])
    return np.sort(v)


def phi_block(s):
    x = s - s.mean()
    return float(x[:-1] @ x[1:] / (x @ x))


def phi_with_error(s, block=5000):
    nb = len(s) // block
    parts = [phi_block(s[i * block:(i + 1) * block]) for i in range(nb)]
    err = np.std(parts) / np.sqrt(nb) if nb > 1 else float("nan")
    return phi_block(s), err


def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    z = load(sys.argv[1])
    print("=" * 78); print("UNI — Bogomolny–Keating : phi mesure contre CUE de dimension effective"); print("=" * 78)
    if len(sys.argv) >= 3:
        T0 = float(sys.argv[2])
        s = np.diff(z) * np.log(T0 / TP) / TP          # espacements deplies a la hauteur T0
        s = s / s.mean()
        ph, er = phi_with_error(s)
        print(f"  bloc : {len(z):,} zeros a la hauteur ~{T0:.3g}")
        print(f"  N_eff = {n_eff(T0):.2f}")
        print(f"  phi mesure         : {ph:+.4f} +- {er:.4f}")
        print(f"  phi predit (BK)    : {phi_bk(T0):+.4f} +- 0.0030 (incertitude de la table CUE)")
        print(f"  ecart              : {ph - phi_bk(T0):+.4f}  ({abs(ph - phi_bk(T0)) / np.hypot(er, 0.003):.1f} ecarts-types)")
    else:
        rho = np.log(z[:-1] / TP) / TP
        s = np.diff(z) * rho
        edges = np.r_[10 ** np.arange(4.0, 6.06, 0.25), z[-1]]
        print(f"  {'hauteur':>10} {'N_eff':>6} {'phi mesure':>11} {'phi predit BK':>14}")
        for a, b in zip(edges[:-1], edges[1:]):
            m = (z[:-1] >= a) & (z[:-1] < b)
            if m.sum() < 6000: continue
            t = float(np.exp(np.log(z[:-1][m]).mean()))
            ph, er = phi_with_error(s[m])
            print(f"  {t:>10.0f} {n_eff(t):>6.2f} {ph:>+7.4f}+-{er:.4f} {phi_bk(t):>+14.4f}")
        print("  (a ces hauteurs N_eff < 3 : hors du domaine de validite de la prediction)")


if __name__ == "__main__":
    main()
