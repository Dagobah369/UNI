#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UNI — Fermeture finale v8 : événements discrets du champ
========================================================

Objectif
--------
Comparer enfin des objets de même nature :

    zéros de Riemann  -> gaps successifs -> delta_n -> phi_delta

contre

    champ UNI continu -> minima successifs -> gaps entre minima
    -> résidu normalisé -> phi_field

La v7 comparait une ACF calculée sur une grille continue très fine à une
suite discrète de gaps. La v8 corrige ce décalage méthodologique.

Chaîne UNI testée
-----------------
1) même fermeture résiduelle que v6/v7 :
       U D_n = Theta_coh(n) + r_n

2) même champ résiduel :
       Z_P(s)=sum_{p premier} w_p exp(-i s nu_p)
       Z_N(s)=sum_{n entier}  w_n exp(-i s nu_n)

3) extraction des événements :
       m_k = minima successifs de |Z(s)|^2

4) gaps :
       g_k = m_{k+1} - m_k

5) normalisation locale déterministe par blocs :
       g_tilde = g / moyenne_bloc(g)

6) résidu :
       epsilon_k = g_tilde - 1

7) observable comparable :
       phi_field = Corr(epsilon_k, epsilon_{k+1})

Le support entier reste le témoin principal.

Aucun paramètre n'est choisi à partir de delta.

Usage
-----
python uni_final_closure_v8_events.py --zeros zeros6.txt

Options
-------
--C 0.049
--pmax 500
--order 3
--grid 200001
--cycles 80
--norm-block 200
--max-lag 20
--out-prefix uni_final_closure_v8_events
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np


NUMERIC_LINE = re.compile(
    r"^\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\s*$"
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_zeros(path):
    vals = []
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        if NUMERIC_LINE.fullmatch(line):
            vals.append(float(line.strip()))
    z = np.asarray(vals, dtype=float)
    if len(z) < 100:
        raise ValueError("Pas assez de zéros.")
    if not np.all(np.diff(z) > 0):
        raise ValueError("Les zéros ne sont pas strictement croissants.")
    return z


def prime_mask_upto(n):
    m = np.ones(n + 1, dtype=bool)
    m[:2] = False
    for p in range(2, int(n**0.5) + 1):
        if m[p]:
            m[p*p:n+1:p] = False
    return m


def phi_corr(x):
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    den = float(x @ x)
    return float(x[:-1] @ x[1:] / den) if den else float("nan")


def acf(x, max_lag):
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    den = float(x @ x)
    out = [1.0]
    for lag in range(1, max_lag + 1):
        out.append(float(x[:-lag] @ x[lag:] / den) if den else float("nan"))
    return np.asarray(out)


def pearson(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = min(len(a), len(b))
    a = a[:n]
    b = b[:n]
    m = np.isfinite(a) & np.isfinite(b)
    if np.sum(m) < 3:
        return float("nan")
    a = a[m]
    b = b[m]
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def theta_coherent(n, C, order):
    n = np.asarray(n, dtype=float)
    th = 2.0 * math.pi * n
    if order >= 1:
        th -= math.pi * C
    if order >= 2:
        th -= math.pi * C**2 / (6.0 * n)
    if order >= 3:
        th -= math.pi * C**3 / (12.0 * n**2)
    if order >= 4:
        th -= 19.0 * math.pi * C**4 / (360.0 * n**3)
    return th


def uni_modes(indices, C, U, ln2, order):
    n = np.asarray(indices, dtype=float)
    Cn = C / n
    Dn = math.log(0.5) / np.log1p(-Cn)
    inv = Cn * Dn
    wraw = Cn / (1.0 + np.abs(inv - ln2))
    theta = U * Dn
    r = theta - theta_coherent(n, C, order)
    return Dn, inv, wraw, r


def field_power(sgrid, nu, w, chunk=1024):
    out = np.empty(len(sgrid), dtype=float)
    for a in range(0, len(sgrid), chunk):
        b = min(len(sgrid), a + chunk)
        E = np.exp(-1j * sgrid[a:b, None] * nu[None, :])
        Z = E @ w
        out[a:b] = np.abs(Z)**2
    return out


def refine_parabolic(x, y, idx):
    """
    Affine un minimum local y[idx] avec les voisins immédiats.
    """
    if idx <= 0 or idx >= len(y) - 1:
        return float(x[idx])
    xm1, x0, xp1 = x[idx-1], x[idx], x[idx+1]
    ym1, y0, yp1 = y[idx-1], y[idx], y[idx+1]
    h = x0 - xm1
    den = ym1 - 2.0*y0 + yp1
    if abs(den) < 1e-30 or not np.isfinite(den):
        return float(x0)
    shift = 0.5 * h * (ym1 - yp1) / den
    shift = max(-h, min(h, shift))
    return float(x0 + shift)


def extract_minima_positions(x, y):
    idx = np.flatnonzero((y[1:-1] < y[:-2]) & (y[1:-1] < y[2:])) + 1
    return np.asarray([refine_parabolic(x, y, i) for i in idx], dtype=float)


def block_normalize_gaps(gaps, block_size):
    gaps = np.asarray(gaps, dtype=float)
    out = np.empty_like(gaps)
    for a in range(0, len(gaps), block_size):
        b = min(len(gaps), a + block_size)
        m = float(np.mean(gaps[a:b]))
        if m <= 0 or not np.isfinite(m):
            raise RuntimeError("Moyenne de gap invalide.")
        out[a:b] = gaps[a:b] / m
    return out


def gap_pipeline(minima, block_size, max_lag):
    gaps = np.diff(minima)
    if len(gaps) < max(20, block_size):
        raise RuntimeError("Pas assez de minima pour le pipeline.")
    norm = block_normalize_gaps(gaps, block_size)
    eps = norm - 1.0
    return {
        "minima": minima,
        "gaps": gaps,
        "norm_gaps": norm,
        "epsilon": eps,
        "phi": phi_corr(eps),
        "acf": acf(eps, max_lag),
        "gap_mean": float(np.mean(gaps)),
        "gap_std": float(np.std(gaps, ddof=1)),
        "epsilon_std": float(np.std(eps, ddof=1)),
    }


def main():
    ap = argparse.ArgumentParser(description="UNI v8 - événements discrets du champ")
    ap.add_argument("--zeros", required=True)
    ap.add_argument("--C", type=float, default=0.049)
    ap.add_argument("--pmax", type=int, default=500)
    ap.add_argument("--order", type=int, default=3, choices=[0,1,2,3,4])
    ap.add_argument("--grid", type=int, default=200001)
    ap.add_argument("--cycles", type=float, default=80.0)
    ap.add_argument("--norm-block", type=int, default=200)
    ap.add_argument("--max-lag", type=int, default=20)
    ap.add_argument("--out-prefix", default="uni_final_closure_v8_events")
    args = ap.parse_args()

    C = args.C
    ln2 = math.log(2.0)
    Q = ln2 / C
    U = 2.0 * math.pi / Q

    ints = np.arange(2, args.pmax + 1, dtype=float)
    pmask = prime_mask_upto(args.pmax)[2:args.pmax+1]
    primes = ints[pmask]

    Dall, invall, wraw_all, rall = uni_modes(ints, C, U, ln2, args.order)

    # Echelle commune calculée sur les entiers avant sélection des premiers.
    rms = float(np.sqrt(np.mean(rall**2)))
    if rms <= 0:
        raise RuntimeError("RMS résiduel nul.")

    nu_all = rall / rms
    nu_prime = nu_all[pmask]

    w_all = wraw_all / np.sum(wraw_all)
    wraw_prime = wraw_all[pmask]
    w_prime = wraw_prime / np.sum(wraw_prime)

    smax = 2.0 * math.pi * args.cycles
    sgrid = np.linspace(0.0, smax, args.grid)

    P_all = field_power(sgrid, nu_all, w_all)
    P_prime = field_power(sgrid, nu_prime, w_prime)

    minima_all = extract_minima_positions(sgrid, P_all)
    minima_prime = extract_minima_positions(sgrid, P_prime)

    gp_all = gap_pipeline(minima_all, args.norm_block, args.max_lag)
    gp_prime = gap_pipeline(minima_prime, args.norm_block, args.max_lag)

    # Référence delta v3.
    z = read_zeros(args.zeros)

    def F(T):
        return (T * np.log(Q*T) - T) / Q

    def rho_uni(T):
        return np.log(Q*T) / Q

    def rho_rvm(T):
        return np.log(T/(2.0*math.pi)) / (2.0*math.pi)

    eta = np.diff(F(z)) - 1.0
    Tgap = np.sqrt(z[:-1] * z[1:])
    mu = rho_uni(Tgap) / rho_rvm(Tgap) - 1.0
    delta = eta - mu
    acf_delta = acf(delta, args.max_lag)
    phi_delta = phi_corr(delta)

    metrics = {
        "C": C,
        "Q": Q,
        "U": U,
        "QU": Q*U,
        "Pmax": args.pmax,
        "prime_modes": int(len(primes)),
        "integer_modes": int(len(ints)),
        "residual_rms_common": rms,
        "grid": args.grid,
        "cycles": args.cycles,
        "norm_block": args.norm_block,

        "prime_minima_count": int(len(minima_prime)),
        "integer_minima_count": int(len(minima_all)),

        "prime_gap_mean": gp_prime["gap_mean"],
        "integer_gap_mean": gp_all["gap_mean"],

        "prime_phi_events": gp_prime["phi"],
        "integer_phi_events": gp_all["phi"],
        "delta_phi": phi_delta,

        "prime_acf_shape_vs_delta":
            pearson(gp_prime["acf"][1:], acf_delta[1:]),
        "integer_acf_shape_vs_delta":
            pearson(gp_all["acf"][1:], acf_delta[1:]),
        "prime_vs_integer_event_acf":
            pearson(gp_prime["acf"][1:], gp_all["acf"][1:]),

        "prime_phi_distance_to_delta":
            float(abs(gp_prime["phi"] - phi_delta)),
        "integer_phi_distance_to_delta":
            float(abs(gp_all["phi"] - phi_delta)),
    }

    report = {
        "input": {
            "zeros_file": args.zeros,
            "zeros_sha256": sha256_file(args.zeros),
            "zeros_total": int(len(z)),
        },
        "constants": {
            "C": C,
            "Q": Q,
            "U": U,
            "QU": Q*U,
            "Pmax": args.pmax,
            "order": args.order,
            "grid": args.grid,
            "cycles": args.cycles,
            "norm_block": args.norm_block,
        },
        "method": {
            "field_prime": "Z_P(s)=sum_{p prime} w_p exp(-i s nu_p)",
            "field_integer": "Z_N(s)=sum_{n=2..Pmax} w_n exp(-i s nu_n)",
            "event": "minimum local de |Z(s)|^2",
            "event_gap": "g_k = m_(k+1)-m_k",
            "normalization":
                "g_tilde_k = g_k / moyenne du bloc fixe de gaps",
            "residual": "epsilon_k=g_tilde_k-1",
            "observable": "phi=Corr(epsilon_k,epsilon_(k+1))",
            "control":
                "support entier avec même géométrie, même échelle et même normalisation",
        },
        "delta_reference": {
            "phi": phi_delta,
            "acf": acf_delta.tolist(),
        },
        "prime_events": {
            "minima_count": int(len(minima_prime)),
            "gap_mean": gp_prime["gap_mean"],
            "gap_std": gp_prime["gap_std"],
            "epsilon_std": gp_prime["epsilon_std"],
            "phi": gp_prime["phi"],
            "acf": gp_prime["acf"].tolist(),
        },
        "integer_events": {
            "minima_count": int(len(minima_all)),
            "gap_mean": gp_all["gap_mean"],
            "gap_std": gp_all["gap_std"],
            "epsilon_std": gp_all["epsilon_std"],
            "phi": gp_all["phi"],
            "acf": gp_all["acf"].tolist(),
        },
        "metrics": metrics,
        "method_note": (
            "La v8 compare des suites discrètes d'événements. "
            "Aucun paramètre n'est ajusté à delta. "
            "Le support entier constitue le témoin principal."
        ),
    }

    prefix = Path(args.out_prefix)
    json_path = prefix.with_suffix(".json")
    txt_path = prefix.with_suffix(".txt")
    csv_path = prefix.with_suffix(".csv")

    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        cw = csv.writer(f)
        cw.writerow(["lag", "delta", "prime_events", "integer_events"])
        for lag in range(args.max_lag + 1):
            cw.writerow([
                lag,
                acf_delta[lag],
                gp_prime["acf"][lag],
                gp_all["acf"][lag],
            ])

    lines = [
        "UNI — FERMETURE FINALE v8 : EVENEMENTS DISCRETS DU CHAMP",
        "=" * 78,
        f"Zeros                          : {len(z):,}",
        f"C                              : {C:.12f}",
        f"Q                              : {Q:.12f}",
        f"U                              : {U:.12f}",
        f"Q*U                            : {Q*U:.12f}",
        f"Pmax                           : {args.pmax}",
        f"Modes premiers                 : {len(primes)}",
        f"Modes entiers temoin           : {len(ints)}",
        f"Grid                           : {args.grid}",
        f"Cycles                         : {args.cycles}",
        f"Bloc normalisation gaps        : {args.norm_block}",
        "",
        "[1] EVENEMENTS EXTRAITS",
        f"minima champ premiers          : {len(minima_prime)}",
        f"minima champ entiers           : {len(minima_all)}",
        f"gap moyen premiers             : {gp_prime['gap_mean']:.9f}",
        f"gap moyen entiers              : {gp_all['gap_mean']:.9f}",
        "",
        "[2] OBSERVABLE COMPARABLE",
        f"phi delta                      : {phi_delta:+.9f}",
        f"phi gaps minima premiers       : {gp_prime['phi']:+.9f}",
        f"phi gaps minima entiers        : {gp_all['phi']:+.9f}",
        f"|phi_P - phi_delta|            : {metrics['prime_phi_distance_to_delta']:.9f}",
        f"|phi_N - phi_delta|            : {metrics['integer_phi_distance_to_delta']:.9f}",
        "",
        "[3] FORME ACF DES EVENEMENTS",
        f"corr ACF premiers/delta        : {metrics['prime_acf_shape_vs_delta']:+.9f}",
        f"corr ACF entiers/delta         : {metrics['integer_acf_shape_vs_delta']:+.9f}",
        f"corr ACF premiers/entiers      : {metrics['prime_vs_integer_event_acf']:+.9f}",
        "",
        "[4] LECTURE",
        "La comparaison est maintenant événement contre événement :",
        "gaps entre minima du champ contre gaps résiduels des zéros.",
        "Le test principal est de savoir si le support premier se rapproche de delta",
        "davantage que le témoin entier soumis au même pipeline.",
    ]

    txt_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nCSV  : {csv_path}")
    print(f"JSON : {json_path}")
    print(f"TXT  : {txt_path}")


if __name__ == "__main__":
    main()
