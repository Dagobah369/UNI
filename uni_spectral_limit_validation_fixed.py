#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UNI — Validation unifiée de la limite spectrale φ
================================================

Objectif
--------
Unifier dans un pipeline reproductible :
  1) l'analyse de φ sur zeros6 ;
  2) l'ajustement des lois UNI et concurrentes ;
  3) la simulation CUE et l'extrapolation de φ_infty ;
  4) la génération de prédictions verrouillées aux rangs 1e21 et 1e22 ;
  5) la validation sur zeros4/zeros5 ;
  6) un test conjoint tenant compte de la covariance des prédictions ;
  7) la génération automatique des rapports JSON/CSV/TXT.

Modes
-----
  python uni_spectral_limit_validation.py prepare --zeros6 zeros6.txt
  python uni_spectral_limit_validation.py validate --zeros4 zeros4 --zeros5 zeros5
  python uni_spectral_limit_validation.py report

Principe méthodologique
-----------------------
Le mode "prepare" NE LIT PAS zeros4/zeros5. Il produit un fichier de verrouillage
contenant les prédictions, les covariances, les critères et un SHA256 du contenu.
Le mode "validate" exige ce fichier et compare ensuite les blocs indépendants.

Dépendances
-----------
  numpy

Notes
-----
- UNI-n : phi = phi_inf + A * n^(log10(0.9))
- UNI-C : phi = phi_inf + A * n^(-C), avec C = 0.049 fixé
- UNI-T : phi = phi_inf + A * T^(log10(0.9))
- RMT-1 : phi = phi_inf + A / ln(T/2pi)
- RMT-2 : phi = phi_inf + A / ln(T/2pi)^2

Le script sépare strictement :
  * mesures,
  * ajustements,
  * prédictions,
  * validation indépendante,
  * interprétation selon seuils fixés.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np


# -----------------------------------------------------------------------------
# CONFIGURATION GLOBALE
# -----------------------------------------------------------------------------

C_UNI = 0.049
TWO_PI = 2.0 * math.pi
LOG10_09 = math.log10(0.9)

# zeros6
SHA_ZEROS6 = "2ef7b752c2f17405222e670a61098250c8e4e09047f823f41e2b41a7b378e7c6"
T_MIN = 1e3
N_TRANCHES = 20
MIN_ZEROS = 5000
BOOT_BLOCK = 200
N_BOOT = 400
T_COUPE = 1e5
RNG_SEED = 1729

# validation haute
TARGET_RANKS = [1e21, 1e22]
VALID_BOOT_BLOCK = 100
VALID_N_BOOT = 2000

# CUE
CUE_SIZES = {
    50: 3000,
    75: 2200,
    100: 1800,
    150: 1200,
    200: 800,
    300: 450,
    400: 300,
}
CUE_SEEDS = [2718, 31415, 16180]

# seuils d'interprétation
SIGMA_COMPAT = 2.0
SIGMA_REFUTE = 3.0
CHI2_COMPAT = 2.0

# sorties
LOCK_FILE = Path("uni_phi_locked_predictions.json")
PREPARE_REPORT = Path("uni_phi_prepare_report.json")
VALIDATE_REPORT = Path("uni_phi_validate_report.json")
RESULTS_CSV = Path("uni_phi_validation_results.csv")
RESULTS_TXT = Path("uni_phi_validation_report.txt")


# -----------------------------------------------------------------------------
# OUTILS
# -----------------------------------------------------------------------------

def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read_numeric_file(path: Path) -> np.ndarray:
    """Read only lines whose entire content is a numeric value.

    Odlyzko files contain descriptive headers with decimal fragments (for example
    the absolute height of the first zero). A global regex over the whole file can
    accidentally ingest those fragments as data. We therefore accept a value only
    when the complete line is numeric.
    """
    txt = path.read_text(errors="ignore")
    number_line = re.compile(
        r"\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\s*"
    )
    raw = [
        float(line.strip())
        for line in txt.splitlines()
        if number_line.fullmatch(line)
    ]
    vals = np.asarray(raw, dtype=float)

    if len(vals) < 3:
        raise ValueError(f"Lecture suspecte du fichier {path}: trop peu de lignes numeriques")
    if np.any(~np.isfinite(vals)) or np.any(vals <= 0):
        raise ValueError(f"Lecture suspecte du fichier {path}: valeurs invalides")
    if np.any(np.diff(vals) <= 0):
        raise ValueError(f"Lecture suspecte du fichier {path}: valeurs non strictement croissantes")

    # Sanity check against accidental header contamination: an injected header
    # number usually creates an enormous isolated gap compared with the dataset.
    gaps = np.diff(vals)
    med = float(np.median(gaps))
    if med > 0 and float(np.max(gaps)) > 1000.0 * med:
        raise ValueError(
            f"Lecture suspecte du fichier {path}: gap maximal anormalement grand "
            f"({np.max(gaps):.6g} vs mediane {med:.6g})"
        )

    return vals


def phi(x: np.ndarray) -> float:
    y = x - x.mean()
    den = float(y @ y)
    if den == 0:
        return float("nan")
    return float(y[:-1] @ y[1:] / den)


def block_bootstrap_phi(x: np.ndarray, block: int, n_boot: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    nb = len(x) // block
    if nb < 2:
        raise ValueError("Pas assez de données pour le bootstrap par blocs")
    blocks = x[: nb * block].reshape(nb, block)
    vals = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, nb, nb)
        vals[i] = phi(blocks[idx].ravel())
    return float(np.std(vals, ddof=1))


def weighted_linear_fit(g: np.ndarray, y: np.ndarray, e: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit y = p0 + A*g by weighted least squares.
    Returns params [p0, A] and covariance matrix.
    """
    X = np.column_stack([np.ones_like(g), g])
    W = np.diag(1.0 / np.square(e))
    XtWX = X.T @ W @ X
    cov = np.linalg.inv(XtWX)
    params = cov @ X.T @ W @ y
    return params, cov


def chi2_reduced(y: np.ndarray, pred: np.ndarray, e: np.ndarray, n_params: int = 2) -> float:
    dof = max(1, len(y) - n_params)
    return float(np.sum(np.square((y - pred) / e)) / dof)


def normal_two_sided_p(z: float) -> float:
    # 2*(1-Phi(|z|)) = erfc(|z|/sqrt(2))
    return math.erfc(abs(z) / math.sqrt(2.0))


def chi2_sf_df2(x: float) -> float:
    # For df=2, survival function is exp(-x/2)
    return math.exp(-0.5 * x)


def verdict_sigma(z: float) -> str:
    a = abs(z)
    if a < SIGMA_COMPAT:
        return "compatible"
    if a < SIGMA_REFUTE:
        return "tension"
    return "REFUTE"


def riemann_count(T: float) -> float:
    return T / TWO_PI * math.log(T / (TWO_PI * math.e)) + 7.0 / 8.0


def invert_riemann_count(n: float) -> float:
    """Newton solve N(T)=n using smooth Riemann-von Mangoldt main term."""
    # initial T ~ 2*pi*n/log(n)
    T = TWO_PI * n / max(2.0, math.log(n))
    for _ in range(30):
        f = riemann_count(T) - n
        # derivative main term: (1/2pi) ln(T/2pi)
        df = math.log(T / TWO_PI) / TWO_PI
        step = f / df
        T -= step
        if T <= TWO_PI:
            T = TWO_PI * 2
        if abs(step) / T < 1e-14:
            break
    return T


# -----------------------------------------------------------------------------
# MODELES
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class Model:
    name: str
    family: str
    formula: str
    fn: Callable[[np.ndarray, np.ndarray], np.ndarray]


MODELS: Dict[str, Model] = {
    "UNI-n": Model(
        "UNI-n", "UNI", "n^(log10(0.9))",
        lambda T, n: np.power(n, LOG10_09),
    ),
    "UNI-C": Model(
        "UNI-C", "UNI", "n^(-0.049)",
        lambda T, n: np.power(n, -C_UNI),
    ),
    "UNI-T": Model(
        "UNI-T", "UNI", "T^(log10(0.9))",
        lambda T, n: np.power(T, LOG10_09),
    ),
    "RMT-1": Model(
        "RMT-1", "RMT", "1/ln(T/2pi)",
        lambda T, n: 1.0 / np.log(T / TWO_PI),
    ),
    "RMT-2": Model(
        "RMT-2", "RMT", "1/ln(T/2pi)^2",
        lambda T, n: 1.0 / np.square(np.log(T / TWO_PI)),
    ),
}


# -----------------------------------------------------------------------------
# ANALYSE zeros6
# -----------------------------------------------------------------------------

def analyze_zeros6(path: Path) -> dict:
    z = read_numeric_file(path)
    s = np.diff(z) * np.log(z[:-1] / TWO_PI) / TWO_PI
    t = z[:-1]
    rank = np.arange(1, len(t) + 1, dtype=float)

    edges = np.logspace(math.log10(T_MIN), math.log10(z[-1]), N_TRANCHES + 1)
    Ts: List[float] = []
    ns: List[float] = []
    Fs: List[float] = []
    Es: List[float] = []

    for idx, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        m = (t >= a) & (t < b)
        if m.sum() < MIN_ZEROS:
            continue
        Ts.append(float(math.exp(np.log(t[m]).mean())))
        ns.append(float(math.exp(np.log(rank[m]).mean())))
        Fs.append(phi(s[m]))
        Es.append(block_bootstrap_phi(s[m], BOOT_BLOCK, N_BOOT, RNG_SEED + idx))

    T = np.array(Ts)
    n = np.array(ns)
    F = np.array(Fs)
    E = np.array(Es)

    app = T < T_COUPE
    pre = ~app

    fits = {}
    for key, model in MODELS.items():
        g = model.fn(T, n)
        p, cov = weighted_linear_fit(g, F, E)
        pred_all = p[0] + p[1] * g
        full_chi2 = chi2_reduced(F, pred_all, E, n_params=2)

        # out-of-sample
        p_train, cov_train = weighted_linear_fit(g[app], F[app], E[app])
        pred_pre = p_train[0] + p_train[1] * g[pre]
        # preserve previous convention: mean of squared normalized residuals
        oos_metric = float(np.mean(np.square((F[pre] - pred_pre) / E[pre]))) if pre.any() else float("nan")

        fits[key] = {
            "family": model.family,
            "formula": model.formula,
            "params": p.tolist(),
            "cov": cov.tolist(),
            "phi_inf": float(p[0]),
            "sigma_phi_inf": float(math.sqrt(cov[0, 0])),
            "chi2_reduced_full": full_chi2,
            "oos_metric": oos_metric,
            "oos_verdict": "compatible" if oos_metric < CHI2_COMPAT else "non compatible",
            "train_params": p_train.tolist(),
            "train_cov": cov_train.tolist(),
        }

    return {
        "sha256": sha256_file(path),
        "n_zeros": int(len(z)),
        "height_min": float(z[0]),
        "height_max": float(z[-1]),
        "mean_normalized_gap": float(s.mean()),
        "tranches": [
            {"T": float(a), "n": float(b), "phi": float(c), "err": float(d)}
            for a, b, c, d in zip(T, n, F, E)
        ],
        "fits": fits,
    }


# -----------------------------------------------------------------------------
# CUE
# -----------------------------------------------------------------------------

def haar_unitary(N: int, rng: np.random.Generator) -> np.ndarray:
    Z = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / math.sqrt(2)
    Q, R = np.linalg.qr(Z)
    d = np.diagonal(R)
    return Q * (d / np.abs(d))


def phi_cue(N: int, reps: int, seed: int) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    num = 0.0
    den = 0.0
    parts = []
    for _ in range(reps):
        th = np.sort(np.angle(np.linalg.eigvals(haar_unitary(N, rng))))
        s = np.diff(np.append(th, th[0] + TWO_PI)) * N / TWO_PI - 1.0
        a = float(s @ np.roll(s, -1))
        b = float(s @ s)
        num += a
        den += b
        parts.append((a, b))
    parts = np.array(parts)
    jk = np.array([(num - a) / (den - b) for a, b in parts])
    err = math.sqrt((reps - 1) * np.var(jk, ddof=0))
    return num / den, err


def run_cue() -> dict:
    rows = []
    # multi-seed aggregation at each N
    for N, reps in CUE_SIZES.items():
        vals = []
        errs = []
        for seed in CUE_SEEDS:
            v, e = phi_cue(N, reps, seed)
            vals.append(v)
            errs.append(e)
        vals = np.array(vals)
        errs = np.array(errs)
        w = 1.0 / np.square(errs)
        mean = float(np.sum(w * vals) / np.sum(w))
        # include both reported jackknife uncertainty and between-seed spread
        stat = float(math.sqrt(1.0 / np.sum(w)))
        seed_spread = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0
        total = math.hypot(stat, seed_spread)
        rows.append({"N": N, "reps_per_seed": reps, "phi": mean, "err": total, "seed_values": vals.tolist()})

    Ns = np.array([r["N"] for r in rows], dtype=float)
    Fs = np.array([r["phi"] for r in rows], dtype=float)
    Es = np.array([r["err"] for r in rows], dtype=float)

    g = 1.0 / np.square(Ns)
    p, cov = weighted_linear_fit(g, Fs, Es)
    pred = p[0] + p[1] * g
    chi2 = chi2_reduced(Fs, pred, Es, n_params=2)

    # sensitivity: fit excluding smallest and largest N
    sensitivity = {}
    for label, mask in {
        "all": np.ones(len(Ns), dtype=bool),
        "drop_smallest": Ns != Ns.min(),
        "drop_largest": Ns != Ns.max(),
    }.items():
        pp, cc = weighted_linear_fit(g[mask], Fs[mask], Es[mask])
        sensitivity[label] = {
            "phi_inf": float(pp[0]),
            "sigma": float(math.sqrt(cc[0, 0])),
        }

    return {
        "rows": rows,
        "fit_formula": "phi_CUE(N) = phi_inf + a/N^2",
        "phi_inf": float(p[0]),
        "sigma_phi_inf": float(math.sqrt(cov[0, 0])),
        "a": float(p[1]),
        "cov": cov.tolist(),
        "chi2_reduced": chi2,
        "sensitivity": sensitivity,
    }


# -----------------------------------------------------------------------------
# PREDICTIONS ET COVARIANCE
# -----------------------------------------------------------------------------

def prediction_from_fit(model_key: str, fit: dict, ranks: List[float]) -> dict:
    model = MODELS[model_key]
    p = np.array(fit["params"], dtype=float)
    cov = np.array(fit["cov"], dtype=float)
    Ts = np.array([invert_riemann_count(r) for r in ranks], dtype=float)
    ns = np.array(ranks, dtype=float)
    g = model.fn(Ts, ns)
    X = np.column_stack([np.ones_like(g), g])
    pred = X @ p
    pred_cov = X @ cov @ X.T
    sigmas = np.sqrt(np.diag(pred_cov))
    return {
        "ranks": ranks,
        "heights": Ts.tolist(),
        "predictions": pred.tolist(),
        "sigmas": sigmas.tolist(),
        "prediction_cov": pred_cov.tolist(),
    }


def build_lock(analysis: dict, cue: dict) -> dict:
    preds = {}
    for key in MODELS:
        preds[key] = prediction_from_fit(key, analysis["fits"][key], TARGET_RANKS)

    lock = {
        "created_utc": now_utc(),
        "protocol_version": "1.0",
        "validation_data_opened": False,
        "C_UNI": C_UNI,
        "definitions": {
            "phi": "lag-1 autocorrelation of normalized consecutive zero gaps",
            "UNI_n_exponent": LOG10_09,
            "UNI_C_exponent": -C_UNI,
        },
        "criteria": {
            "sigma_compatible_lt": SIGMA_COMPAT,
            "sigma_refuted_ge": SIGMA_REFUTE,
            "oos_metric_compatible_lt": CHI2_COMPAT,
        },
        "zeros6_sha256": analysis["sha256"],
        "targets": TARGET_RANKS,
        "fits": analysis["fits"],
        "predictions": preds,
        "cue_reference": {
            "phi_inf": cue["phi_inf"],
            "sigma": cue["sigma_phi_inf"],
            "fit_formula": cue["fit_formula"],
            "chi2_reduced": cue["chi2_reduced"],
            "sensitivity": cue["sensitivity"],
        },
    }
    canonical = json.dumps(lock, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    lock["lock_sha256"] = sha256_text(canonical)
    return lock


# -----------------------------------------------------------------------------
# VALIDATION zeros4 / zeros5
# -----------------------------------------------------------------------------

def measure_validation_block(path: Path, seed: int) -> dict:
    z = read_numeric_file(path)
    gaps = np.diff(z)
    s = gaps / gaps.mean()
    f = phi(s)
    e = block_bootstrap_phi(s, VALID_BOOT_BLOCK, VALID_N_BOOT, seed)
    return {
        "file": str(path),
        "sha256": sha256_file(path),
        "n_zeros": int(len(z)),
        "mean_gap": float(gaps.mean()),
        "phi": f,
        "sigma": e,
    }


def validate_against_lock(lock: dict, blocks: List[dict]) -> dict:
    y = np.array([b["phi"] for b in blocks], dtype=float)
    meas_cov = np.diag([b["sigma"] ** 2 for b in blocks])

    results = {}
    for key, model in MODELS.items():
        pred_info = lock["predictions"][key]
        pred = np.array(pred_info["predictions"], dtype=float)
        pred_cov = np.array(pred_info["prediction_cov"], dtype=float)
        total_cov = meas_cov + pred_cov
        diff = y - pred

        # individual z's using diagonal total uncertainty
        z_ind = diff / np.sqrt(np.diag(total_cov))

        # joint Mahalanobis chi-square (df=2)
        chi2_joint = float(diff.T @ np.linalg.inv(total_cov) @ diff)
        p_joint = chi2_sf_df2(chi2_joint)

        # equivalent radial sigma proxy sqrt(chi2); report as diagnostic only
        sigma_joint = math.sqrt(max(0.0, chi2_joint))

        results[key] = {
            "family": model.family,
            "formula": model.formula,
            "observed": y.tolist(),
            "predicted": pred.tolist(),
            "difference": diff.tolist(),
            "z_individual": z_ind.tolist(),
            "individual_verdicts": [verdict_sigma(z) for z in z_ind],
            "measurement_cov": meas_cov.tolist(),
            "prediction_cov": pred_cov.tolist(),
            "total_cov": total_cov.tolist(),
            "chi2_joint_df2": chi2_joint,
            "p_joint": p_joint,
            "sqrt_chi2_diagnostic": sigma_joint,
        }

    return results


# -----------------------------------------------------------------------------
# RAPPORTS
# -----------------------------------------------------------------------------

def write_csv(analysis: dict, cue: dict, validation: dict | None) -> None:
    fields = [
        "model", "family", "formula", "oos_metric", "oos_verdict",
        "phi_inf_zeros6", "sigma_phi_inf_zeros6", "cue_phi_inf", "cue_sigma",
        "cue_delta_sigma", "rank_1e21_pred", "rank_1e21_sigma",
        "rank_1e22_pred", "rank_1e22_sigma", "z_1e21", "z_1e22",
        "chi2_joint_df2", "p_joint"
    ]
    with RESULTS_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for key, model in MODELS.items():
            fit = analysis["fits"][key]
            cue_z = (fit["phi_inf"] - cue["phi_inf"]) / math.hypot(fit["sigma_phi_inf"], cue["sigma_phi_inf"])
            pred = prediction_from_fit(key, fit, TARGET_RANKS)
            row = {
                "model": key,
                "family": model.family,
                "formula": model.formula,
                "oos_metric": fit["oos_metric"],
                "oos_verdict": fit["oos_verdict"],
                "phi_inf_zeros6": fit["phi_inf"],
                "sigma_phi_inf_zeros6": fit["sigma_phi_inf"],
                "cue_phi_inf": cue["phi_inf"],
                "cue_sigma": cue["sigma_phi_inf"],
                "cue_delta_sigma": cue_z,
                "rank_1e21_pred": pred["predictions"][0],
                "rank_1e21_sigma": pred["sigmas"][0],
                "rank_1e22_pred": pred["predictions"][1],
                "rank_1e22_sigma": pred["sigmas"][1],
                "z_1e21": "",
                "z_1e22": "",
                "chi2_joint_df2": "",
                "p_joint": "",
            }
            if validation is not None:
                vr = validation[key]
                row["z_1e21"] = vr["z_individual"][0]
                row["z_1e22"] = vr["z_individual"][1]
                row["chi2_joint_df2"] = vr["chi2_joint_df2"]
                row["p_joint"] = vr["p_joint"]
            w.writerow(row)


def write_text_report(analysis: dict, cue: dict, lock: dict, validation_report: dict | None) -> None:
    lines = []
    lines.append("UNI — Validation unifiée de la limite spectrale phi")
    lines.append("=" * 72)
    lines.append(f"C = {C_UNI}")
    lines.append(f"zeros6 SHA256 : {analysis['sha256']}")
    lines.append(f"Lock SHA256   : {lock['lock_sha256']}")
    lines.append("")

    lines.append("1. ANALYSE zeros6")
    for key in MODELS:
        f = analysis["fits"][key]
        lines.append(
            f"  {key:6s}  phi_inf={f['phi_inf']:+.6f} ± {f['sigma_phi_inf']:.6f}  "
            f"OOS={f['oos_metric']:.3f} ({f['oos_verdict']})"
        )

    lines.append("")
    lines.append("2. REFERENCE CUE")
    lines.append(
        f"  phi_inf_CUE = {cue['phi_inf']:+.6f} ± {cue['sigma_phi_inf']:.6f}  "
        f"chi2_red={cue['chi2_reduced']:.3f}"
    )
    for key in MODELS:
        f = analysis["fits"][key]
        z = (f["phi_inf"] - cue["phi_inf"]) / math.hypot(f["sigma_phi_inf"], cue["sigma_phi_inf"])
        lines.append(f"  {key:6s}  ecart limite CUE = {z:+.2f} sigma ({verdict_sigma(z)})")

    lines.append("")
    lines.append("3. PREDICTIONS VERROUILLEES")
    for key in MODELS:
        p = lock["predictions"][key]
        lines.append(
            f"  {key:6s}  n=1e21: {p['predictions'][0]:+.6f} ± {p['sigmas'][0]:.6f}   "
            f"n=1e22: {p['predictions'][1]:+.6f} ± {p['sigmas'][1]:.6f}"
        )

    if validation_report is not None:
        lines.append("")
        lines.append("4. VALIDATION INDEPENDANTE")
        blocks = validation_report["blocks"]
        for i, b in enumerate(blocks):
            lines.append(
                f"  bloc {i+1}: phi={b['phi']:+.6f} ± {b['sigma']:.6f}  "
                f"n_zeros={b['n_zeros']}"
            )
        lines.append("")
        lines.append("5. TESTS PAR MODELE")
        for key in MODELS:
            vr = validation_report["models"][key]
            z1, z2 = vr["z_individual"]
            lines.append(
                f"  {key:6s}  z1={z1:+.2f} ({verdict_sigma(z1)}), "
                f"z2={z2:+.2f} ({verdict_sigma(z2)}), "
                f"chi2_joint(df=2)={vr['chi2_joint_df2']:.3f}, p={vr['p_joint']:.4g}"
            )

    RESULTS_TXT.write_text("\n".join(lines), encoding="utf-8")


# -----------------------------------------------------------------------------
# COMMANDES
# -----------------------------------------------------------------------------

def cmd_prepare(args: argparse.Namespace) -> None:
    p = Path(args.zeros6)
    if not p.exists():
        sys.exit(f"Fichier absent : {p}")

    print("[1/4] Analyse zeros6...")
    analysis = analyze_zeros6(p)
    if analysis["sha256"] != SHA_ZEROS6:
        print("ATTENTION : SHA256 zeros6 différent de la référence attendue.")

    print("[2/4] Simulation CUE multi-tailles / multi-graines...")
    cue = run_cue()

    print("[3/4] Génération des prédictions verrouillées...")
    lock = build_lock(analysis, cue)
    LOCK_FILE.write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")

    report = {
        "created_utc": now_utc(),
        "analysis": analysis,
        "cue": cue,
        "lock_file": str(LOCK_FILE),
        "lock_sha256": lock["lock_sha256"],
    }
    PREPARE_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[4/4] Export CSV/TXT...")
    write_csv(analysis, cue, validation=None)
    write_text_report(analysis, cue, lock, validation_report=None)

    print("\nPREPARE terminé")
    print(f"  {LOCK_FILE}")
    print(f"  {PREPARE_REPORT}")
    print(f"  {RESULTS_CSV}")
    print(f"  {RESULTS_TXT}")
    print(f"  lock SHA256 = {lock['lock_sha256']}")
    print("\nIMPORTANT : conserver ce fichier de lock avant toute validation sur zeros4/zeros5.")


def cmd_validate(args: argparse.Namespace) -> None:
    if not LOCK_FILE.exists() or not PREPARE_REPORT.exists():
        sys.exit("Lock ou rapport PREPARE absent. Exécuter d'abord le mode prepare.")

    lock = json.loads(LOCK_FILE.read_text(encoding="utf-8"))
    prep = json.loads(PREPARE_REPORT.read_text(encoding="utf-8"))

    p4 = Path(args.zeros4)
    p5 = Path(args.zeros5)
    if not p4.exists() or not p5.exists():
        sys.exit("zeros4/zeros5 absents. Fournir les chemins locaux explicitement.")

    print("[1/3] Mesure des blocs indépendants...")
    b1 = measure_validation_block(p4, RNG_SEED + 100)
    b2 = measure_validation_block(p5, RNG_SEED + 200)
    blocks = [b1, b2]

    print("[2/3] Tests individuels et test conjoint avec covariance...")
    models = validate_against_lock(lock, blocks)

    # mark validation in a separate report; do NOT mutate original lock
    report = {
        "created_utc": now_utc(),
        "lock_sha256": lock["lock_sha256"],
        "blocks": blocks,
        "models": models,
    }
    VALIDATE_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[3/3] Export final CSV/TXT...")
    write_csv(prep["analysis"], prep["cue"], models)
    write_text_report(prep["analysis"], prep["cue"], lock, validation_report=report)

    print("\nVALIDATE terminé\n")
    for key in MODELS:
        vr = models[key]
        z1, z2 = vr["z_individual"]
        print(
            f"{key:6s} | z1={z1:+.2f} ({verdict_sigma(z1):10s}) | "
            f"z2={z2:+.2f} ({verdict_sigma(z2):10s}) | "
            f"chi2_joint={vr['chi2_joint_df2']:.3f} | p={vr['p_joint']:.4g}"
        )
    print(f"\nRapport : {VALIDATE_REPORT}")
    print(f"CSV     : {RESULTS_CSV}")
    print(f"TXT     : {RESULTS_TXT}")


def cmd_report(args: argparse.Namespace) -> None:
    if not RESULTS_TXT.exists():
        sys.exit("Aucun rapport texte disponible. Exécuter prepare puis validate.")
    print(RESULTS_TXT.read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="UNI — validation unifiée de la limite spectrale phi")
    sub = p.add_subparsers(dest="mode", required=True)

    p1 = sub.add_parser("prepare", help="analyse zeros6 + CUE + prédictions verrouillées")
    p1.add_argument("--zeros6", default="zeros6.txt")
    p1.set_defaults(func=cmd_prepare)

    p2 = sub.add_parser("validate", help="validation indépendante sur zeros4/zeros5")
    p2.add_argument("--zeros4", default="zeros4")
    p2.add_argument("--zeros5", default="zeros5")
    p2.set_defaults(func=cmd_validate)

    p3 = sub.add_parser("report", help="affiche le rapport texte final")
    p3.set_defaults(func=cmd_report)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
