#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UNI-epsilon v1 — Origine structurelle de epsilon_n
==================================================

Idée centrale
-------------
On définit

    N0(T) = T/(2*pi) * (ln(T/(2*pi)) - 1)

et, pour le n-ième zéro gamma_n,

    R_n = N0(gamma_n) - n.

Alors, exactement,

    epsilon_n
      = [N0(gamma_{n+1}) - N0(gamma_n)] - 1
      = R_{n+1} - R_n.

Donc epsilon_n n'est pas un objet indépendant :
c'est la dérivée discrète du résidu de comptage R_n.

Cette identité implique aussi, pour une suite R stationnaire au sens local,

    Cov(epsilon_n, epsilon_{n+k})
      = 2 C_R(k) - C_R(k-1) - C_R(k+1),

où C_R(k) = Cov(R_n, R_{n+k}).

Le script teste :
1) l'identité exacte epsilon = diff(R);
2) la fermeture de covariance par laplacien discret;
3) l'identité télescopique
       sum_{j=0}^{m-1} epsilon_{n+j} = R_{n+m} - R_n;
4) la structure de R_n par fenêtres et par lags.

Usage
-----
python uni_epsilon_origin_v1.py --zeros zeros6.txt

Sorties
-------
uni_epsilon_origin_v1.json
uni_epsilon_origin_v1_windows.csv
uni_epsilon_origin_v1_lags.csv
uni_epsilon_origin_v1.txt
"""

from __future__ import annotations
import argparse, csv, hashlib, json, math, re
from pathlib import Path
import numpy as np

NUMERIC_LINE = re.compile(
    r"^\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\s*$"
)

def py(v):
    if isinstance(v, np.integer): return int(v)
    if isinstance(v, np.floating): return float(v)
    if isinstance(v, np.ndarray): return [py(x) for x in v.tolist()]
    if isinstance(v, dict): return {str(k): py(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [py(x) for x in v]
    return v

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
    if len(z) < 1000 or not np.all(np.diff(z) > 0):
        raise ValueError("Fichier de zéros invalide.")
    return z

def cov_lag(x, k):
    x = np.asarray(x, float)
    if k == 0:
        return float(np.mean((x - x.mean())**2))
    a, b = x[:-k], x[k:]
    return float(np.mean((a-a.mean())*(b-b.mean())))

def corr_lag(x, k):
    x = np.asarray(x, float)
    if k <= 0:
        return 1.0
    a, b = x[:-k], x[k:]
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])

def rms(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x*x)))

def main():
    ap = argparse.ArgumentParser(description="UNI-epsilon v1")
    ap.add_argument("--zeros", required=True)
    ap.add_argument("--windows", type=int, default=20)
    ap.add_argument("--max-lag", type=int, default=40)
    ap.add_argument("--max-block", type=int, default=64)
    ap.add_argument("--out-prefix", default="uni_epsilon_origin_v1")
    args = ap.parse_args()

    g = read_zeros(args.zeros)

    def N0(T):
        T = np.asarray(T, float)
        return T/(2.0*math.pi) * (np.log(T/(2.0*math.pi)) - 1.0)

    n = np.arange(1, len(g)+1, dtype=float)
    R = N0(g) - n

    B = np.diff(N0(g))
    eps = B - 1.0
    eps_from_R = np.diff(R)

    identity_err = eps - eps_from_R

    print("UNI-epsilon v1 — ORIGINE STRUCTURELLE DE epsilon_n")
    print("="*84)
    print(f"zeros                      : {len(g):,}")
    print(f"epsilon                    : {len(eps):,}")
    print(f"max |epsilon-diff(R)|      : {np.max(np.abs(identity_err)):.3e}")
    print(f"RMS |epsilon-diff(R)|      : {rms(identity_err):.3e}")
    print(f"mean(R)                    : {np.mean(R):+.9f}")
    print(f"sd(R)                      : {np.std(R, ddof=1):.9f}")
    print(f"mean(epsilon)              : {np.mean(eps):+.3e}")
    print(f"sd(epsilon)                : {np.std(eps, ddof=1):.9f}")

    # Covariance closure
    K = int(args.max_lag)
    lag_rows = []
    closure_errors = []

    for k in range(1, K+1):
        c_eps = cov_lag(eps, k)

        cRm1 = cov_lag(R, k-1)
        cR   = cov_lag(R, k)
        cRp1 = cov_lag(R, k+1)

        c_pred = 2.0*cR - cRm1 - cRp1
        err = c_eps - c_pred
        closure_errors.append(err)

        lag_rows.append({
            "lag": k,
            "corr_epsilon": corr_lag(eps, k),
            "cov_epsilon": c_eps,
            "cov_from_R_laplacian": c_pred,
            "cov_difference": err,
            "relative_difference": (
                abs(err)/abs(c_eps) if c_eps != 0 else float("nan")
            )
        })

    print("\nFERMETURE DE COVARIANCE")
    print(f"max |Cov_eps - Laplacien(C_R)| : {np.max(np.abs(closure_errors)):.3e}")
    print(f"RMS différence covariance       : {rms(closure_errors):.3e}")

    # Telescoping block sums
    block_rows = []
    for m in [1,2,3,4,5,8,16,32,64]:
        if m > args.max_block or m >= len(eps):
            continue

        # rolling sum of epsilon over m steps
        cs = np.concatenate([[0.0], np.cumsum(eps)])
        s = cs[m:] - cs[:-m]
        dR = R[m:] - R[:-m]
        er = s - dR

        block_rows.append({
            "block_m": m,
            "rms_sum_epsilon": rms(s),
            "rms_R_difference": rms(dR),
            "max_identity_error": float(np.max(np.abs(er))),
            "rms_identity_error": rms(er),
        })

    print("\nIDENTITE TELESCOPIQUE")
    for r in block_rows:
        print(
            f"  m={r['block_m']:2d} "
            f"RMS(sum eps)={r['rms_sum_epsilon']:.6f} "
            f"maxerr={r['max_identity_error']:.3e}"
        )

    # Window analysis
    W = int(args.windows)
    edges = np.linspace(0, len(eps), W+1, dtype=int)
    win_rows = []

    for j in range(W):
        lo, hi = int(edges[j]), int(edges[j+1])

        e = eps[lo:hi]
        # R needs one extra endpoint
        rr = R[lo:hi+1]
        gg = g[lo:hi+1]

        # covariance closure lag1 inside window
        c_eps1 = cov_lag(e,1)
        cR0 = cov_lag(rr,0)
        cR1 = cov_lag(rr,1)
        cR2 = cov_lag(rr,2)
        c_pred1 = 2*cR1 - cR0 - cR2

        win_rows.append({
            "window": j+1,
            "i_start": lo+1,
            "i_end": hi,
            "T_rep": float(np.exp(np.mean(np.log(gg)))),
            "R_mean": float(np.mean(rr)),
            "R_sd": float(np.std(rr, ddof=1)),
            "epsilon_mean": float(np.mean(e)),
            "epsilon_sd": float(np.std(e, ddof=1)),
            "epsilon_phi1": corr_lag(e,1),
            "cov_epsilon_lag1": c_eps1,
            "cov_pred_from_R_lag1": c_pred1,
            "cov_lag1_difference": c_eps1-c_pred1,
        })

    print("\nFENETRES")
    for r in win_rows:
        print(
            f"  {r['window']:02d} "
            f"T~{r['T_rep']:.1f} "
            f"sd(R)={r['R_sd']:.6f} "
            f"phi1(eps)={r['epsilon_phi1']:+.6f} "
            f"cov-close={r['cov_lag1_difference']:+.3e}"
        )

    prefix = Path(args.out_prefix)

    win_csv = prefix.with_name(prefix.name+"_windows").with_suffix(".csv")
    with win_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(win_rows[0].keys()))
        w.writeheader()
        w.writerows(win_rows)

    lag_csv = prefix.with_name(prefix.name+"_lags").with_suffix(".csv")
    with lag_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lag_rows[0].keys()))
        w.writeheader()
        w.writerows(lag_rows)

    report = {
        "input": {
            "zeros_file": args.zeros,
            "sha256": sha256_file(args.zeros),
            "zeros": len(g),
            "epsilon_n": len(eps),
        },
        "definitions": {
            "N0": "T/(2*pi)*(ln(T/(2*pi))-1)",
            "R_n": "N0(gamma_n)-n",
            "epsilon_n": "N0(gamma_{n+1})-N0(gamma_n)-1",
            "identity": "epsilon_n = R_{n+1}-R_n",
            "covariance_identity": "Cov(eps_n,eps_{n+k}) = 2 C_R(k)-C_R(k-1)-C_R(k+1)"
        },
        "identity_check": {
            "max_abs_error": float(np.max(np.abs(identity_err))),
            "rms_error": rms(identity_err),
        },
        "global": {
            "R_mean": float(np.mean(R)),
            "R_sd": float(np.std(R, ddof=1)),
            "epsilon_mean": float(np.mean(eps)),
            "epsilon_sd": float(np.std(eps, ddof=1)),
        },
        "covariance_closure": {
            "max_abs_difference": float(np.max(np.abs(closure_errors))),
            "rms_difference": rms(closure_errors),
            "lags": lag_rows,
        },
        "telescoping": block_rows,
        "windows": win_rows,
        "interpretation": [
            "epsilon is exactly the first discrete difference of the smooth counting remainder R_n.",
            "Its anticorrelation is therefore constrained by the curvature of the covariance of R_n.",
            "Block sums of epsilon telescope exactly to increments of R_n.",
            "The next unresolved object is R_n itself, not epsilon_n."
        ]
    }

    json_path = prefix.with_suffix(".json")
    json_path.write_text(
        json.dumps(py(report), ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    txt_path = prefix.with_suffix(".txt")
    lines = [
        "UNI-epsilon v1 — ORIGINE STRUCTURELLE DE epsilon_n",
        "="*84,
        f"zéros                         : {len(g):,}",
        f"epsilon                       : {len(eps):,}",
        f"max |epsilon-diff(R)|         : {np.max(np.abs(identity_err)):.12e}",
        f"RMS |epsilon-diff(R)|         : {rms(identity_err):.12e}",
        "",
        "IDENTITE",
        "R_n = N0(gamma_n)-n",
        "epsilon_n = R_{n+1}-R_n",
        "",
        "FERMETURE COVARIANCE",
        f"max différence                : {np.max(np.abs(closure_errors)):.12e}",
        f"RMS différence                : {rms(closure_errors):.12e}",
        "",
        "CONCLUSION",
        "epsilon_n n'est pas une fluctuation indépendante.",
        "C'est la dérivée discrète du résidu de comptage R_n.",
        "Le prochain objet fondamental à expliquer est donc R_n."
    ]
    txt_path.write_text("\n".join(lines), encoding="utf-8")

    print("\nFichiers:")
    for p in [json_path, txt_path, win_csv, lag_csv]:
        print(" ", p)

if __name__ == "__main__":
    main()
