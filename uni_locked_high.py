#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UNI — predictions verrouillees aux grands rangs : Bogomolny–Keating, lois UNI, Var S et C(1)
===========================================================================================

Deux etapes, dans cet ordre :

  1) python uni_locked_high.py prepare --zeros6 zeros6.txt
       Calcule toutes les predictions SANS lire les blocs de validation,
       les ecrit dans uni_high_lock.json et affiche l'empreinte SHA-256 du verrou.

  2) python uni_locked_high.py validate --block zeros4 1e21 --block zeros5 1e22
       Verifie l'empreinte du verrou, lit les blocs, mesure et compare.
       (chaque --block = fichier de zeros + rang du bloc ; seules les
        differences entre zeros consecutifs servent)

Predictions verrouillees pour chaque rang :
  - phi (BK)       : phi du CUE de dimension N_eff = ln(T/2pi)/sqrt(12 Lambda), sans parametre libre
  - phi (UNI-n, UNI-C, UNI-T) : lois de relaxation ajustees sur zeros6 seul
  - Var S          : (ln ln T + c_inf - 2 pi^2/12 + a / ln T) / (2 pi^2), c_inf = 1.4010 (Goldston),
                     a = correction de hauteur finie ajustee sur zeros6 seul
  - C(1)           : 1 - Var(s) / (2 Var S), avec Var(s) mesure sur le bloc
  - N_match        : taille de CUE qui reproduit phi ; hypothese de l'auteur : N_match -> 6

Dependance : numpy
"""
import argparse, hashlib, json, math, re, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

TP = 2 * math.pi
C_UNI = 0.049
LOG10_09 = math.log10(0.9)
LAMBDA = 1.57314
C_INF_GOLDSTON = 1.4010
SAWTOOTH = 2 * math.pi ** 2 / 12
LOCK = Path("uni_high_lock.json")
REPORT = Path("uni_high_report.txt")
CUE_REPS = 30000
CUE_TABLE_N = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 20]


# ---------------------------------------------------------------------------
def read_numeric(path):
    """lignes entierement numeriques seulement (les en-tetes d'Odlyzko sont ignores)"""
    pat = re.compile(r"\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\s*")
    v = np.array([float(l) for l in Path(path).read_text(errors="ignore").splitlines() if pat.fullmatch(l)])
    if len(v) < 1000 or np.any(np.diff(v) <= 0):
        raise SystemExit(f"Lecture suspecte de {path}")
    return v


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()


def phi(x):
    y = x - x.mean(); return float(y[:-1] @ y[1:] / (y @ y))


def boot(fn, x, block=200, n=400, seed=1729):
    rng = np.random.default_rng(seed); nb = len(x) // block
    B = x[:nb * block].reshape(nb, block)
    return float(np.std([fn(B[rng.integers(0, nb, nb)].ravel()) for _ in range(n)], ddof=1))


def riemann_count(T):
    return T / TP * math.log(T / (TP * math.e)) + 7 / 8


def height_of_rank(n):
    T = TP * n / max(2.0, math.log(n))
    for _ in range(60):
        step = (riemann_count(T) - n) / (math.log(T / TP) / TP); T -= step
        if abs(step) / T < 1e-15: break
    return T


def n_eff(T):
    return math.log(T / TP) / math.sqrt(12 * LAMBDA)


# ---------------------------------------------------------------------------
def cue_table(seed=2718):
    """phi du CUE_N pour N = 2..20, simulation Haar, erreur par sous-echantillons"""
    rng = np.random.default_rng(seed); out = []
    for N in CUE_TABLE_N:
        vals = []
        for rep in range(CUE_REPS):
            Z = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / math.sqrt(2)
            Qm, R = np.linalg.qr(Z); d = np.diag(R); U = Qm * (d / np.abs(d))
            th = np.sort(np.angle(np.linalg.eigvals(U)))
            s = np.diff(np.r_[th, th[0] + TP]) * N / TP - 1
            vals.append((np.mean(s * np.roll(s, -1)), np.mean(s * s)))
        v = np.array(vals); f = v[:, 0].sum() / v[:, 1].sum()
        parts = [v[i::20, 0].sum() / v[i::20, 1].sum() for i in range(20)]
        out.append([N, float(f), float(np.std(parts) / math.sqrt(20))])
        print(f"    CUE_{N:<3d} phi = {f:+.4f} +- {out[-1][2]:.4f}", flush=True)
    return out


def interp_cue(table, N):
    t = np.array(table)
    return float(np.interp(N, t[:, 0], t[:, 1])), float(np.interp(N, t[:, 0], t[:, 2]))


def n_match(table, ph):
    """taille de CUE dont phi egale la valeur mesuree (interpolation, phi croissant avec N)"""
    t = np.array(table)
    if ph < t[0, 1] or ph > t[-1, 1]: return float("nan")
    return float(np.interp(ph, t[:, 1], t[:, 0]))


# ---------------------------------------------------------------------------
MODELS = {"UNI-n": lambda T, n: n ** LOG10_09, "UNI-C": lambda T, n: n ** (-C_UNI), "UNI-T": lambda T, n: T ** LOG10_09}


def fit_uni(z):
    s = np.diff(z) * np.log(z[:-1] / TP) / TP; t = z[:-1]; rank = np.arange(1, len(t) + 1, dtype=float)
    edges = np.logspace(3, math.log10(z[-1]), 21); T, n, F, E = [], [], [], []
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        m = (t >= a) & (t < b)
        if m.sum() < 5000: continue
        T.append(math.exp(np.log(t[m]).mean())); n.append(math.exp(np.log(rank[m]).mean()))
        F.append(phi(s[m])); E.append(boot(phi, s[m], seed=1729 + i))
    T, n, F, E = map(np.array, (T, n, F, E)); fits = {}
    for k, g in MODELS.items():
        X = np.c_[np.ones_like(T), g(T, n)]; W = np.diag(1 / E ** 2)
        cov = np.linalg.inv(X.T @ W @ X); p = cov @ X.T @ W @ F
        fits[k] = {"params": p.tolist(), "cov": cov.tolist()}
    return fits


def predict_uni(fit, key, T, n):
    g = MODELS[key](T, n); x = np.array([1.0, g]); p = np.array(fit["params"]); cov = np.array(fit["cov"])
    return float(x @ p), float(math.sqrt(x @ cov @ x))


def fit_c_finite_height(z):
    """c lu aux zeros, par blocs de hauteur : c(t) = c_inf - 2 pi^2/12 + a / ln t, c_inf = Goldston fixe ; renvoie a"""
    k = np.arange(1, len(z) + 1); Sz = (k - 0.5) - ((z / TP) * np.log(z / TP) - z / TP + 7 / 8)
    edges = np.unique(np.logspace(math.log10(200), math.log10(z[-1]), 25)); x, y = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (z >= lo) & (z < hi)
        if m.sum() < 2000: continue
        t = math.exp(np.log(z[m]).mean())
        c = 2 * math.pi ** 2 * Sz[m].var() - math.log(math.log(t))
        x.append(1 / math.log(t)); y.append(c - (C_INF_GOLDSTON - SAWTOOTH))
    x, y = np.array(x), np.array(y); a_ = float(x @ y / (x @ x))
    res = y - a_ * x; sig = float(math.sqrt(res.var(ddof=1) / (x @ x)))
    return a_, sig


def varS_pred(T, a_, sig):
    v = (math.log(math.log(T)) + C_INF_GOLDSTON - SAWTOOTH + a_ / math.log(T)) / (2 * math.pi ** 2)
    return v, abs(sig / math.log(T)) / (2 * math.pi ** 2)


# ---------------------------------------------------------------------------
def prepare(a):
    z = read_numeric(a.zeros6)
    print("Preparation des predictions (aucun bloc de validation n'est lu)")
    print("  ajustement des lois UNI sur zeros6 ...", flush=True)
    fits = fit_uni(z)
    a_c, a_sig = fit_c_finite_height(z)
    print(f"  correction de hauteur finie de c : a = {a_c:+.3f} +- {a_sig:.3f} (c_inf = {C_INF_GOLDSTON} fixe)", flush=True)
    print("  simulation CUE (table de phi) ...", flush=True)
    table = cue_table()
    preds = []
    for r in a.ranks:
        T = height_of_rank(r); Ne = n_eff(T); bk, bke = interp_cue(table, Ne)
        row = {"rank": r, "height": T, "N_eff": Ne, "phi_BK": bk, "phi_BK_sigma": bke,
               "VarS_pred": varS_pred(T, a_c, a_sig)[0], "VarS_pred_sigma": varS_pred(T, a_c, a_sig)[1],
               "N_match_author": 6.0}
        for k in MODELS:
            v, e = predict_uni(fits[k], k, T, r); row[f"phi_{k}"] = v; row[f"phi_{k}_sigma"] = e
        preds.append(row)
    lock = {"created_utc": datetime.now(timezone.utc).isoformat(), "zeros6_sha256": sha_file(a.zeros6),
            "constants": {"Lambda": LAMBDA, "c_inf_Goldston": C_INF_GOLDSTON, "C": C_UNI, "a_finite_height": a_c, "a_sigma": a_sig},
            "cue_table": table, "uni_fits": fits, "predictions": preds,
            "rules": {"compatible": "|z| < 2", "tension": "2 <= |z| < 3", "refute": "|z| >= 3"}}
    body = json.dumps(lock, indent=2, sort_keys=True)
    LOCK.write_text(body, encoding="utf-8")
    h = hashlib.sha256(body.encode()).hexdigest()
    print("\nPredictions verrouillees :")
    for p in preds:
        print(f"  rang {p['rank']:.0e} (T ~ {p['height']:.3e}, N_eff = {p['N_eff']:.2f}) :")
        print(f"     phi BK     = {p['phi_BK']:+.4f} +- {p['phi_BK_sigma']:.4f}")
        for k in MODELS: print(f"     phi {k:6s} = {p[f'phi_{k}']:+.4f} +- {p[f'phi_{k}_sigma']:.4f}")
        print(f"     Var S      = {p['VarS_pred']:.4f} +- {p['VarS_pred_sigma']:.4f}   N_match (auteur) = 6")
    print(f"\nVerrou : {LOCK}   SHA-256 : {h}")
    print("Conserve cette empreinte avant de lancer la validation.")


def validate(a):
    body = LOCK.read_text(encoding="utf-8"); lock = json.loads(body)
    h = hashlib.sha256(body.encode()).hexdigest()
    out = [f"Verrou {LOCK} : SHA-256 {h}", f"Cree le {lock['created_utc']}"]
    table = lock["cue_table"]; preds = {p["rank"]: p for p in lock["predictions"]}
    def z(m, me, p, pe): d = math.hypot(me, pe); return (m - p) / d if d > 0 else float("nan")
    def verdict(x): return "compatible" if abs(x) < 2 else ("tension" if abs(x) < 3 else "REFUTE")
    for path, rank in a.block:
        rank = float(rank)
        if rank not in preds: raise SystemExit(f"Rang {rank} absent du verrou")
        p = preds[rank]; zz = read_numeric(path)
        g = np.diff(zz)
        if zz[0] > 1e3 and zz[-1] < 1e15:
            s = g * np.log(zz[:-1] / TP) / TP              # hauteurs absolues : depliage exact par la densite
        else:
            s = g / g.mean()                               # decalages d'un bloc tres haut : densite constante sur le bloc
        s = s / s.mean()
        ph = phi(s); phe = boot(phi, s, block=100, n=1000)
        S = -np.cumsum(s - 1)                              # S a une constante pres
        Lw = 1000; nw = len(S) // Lw
        W = S[:nw * Lw].reshape(nw, Lw); W = W - W.mean(1, keepdims=True)   # S sature en ~50 zeros
        vS = float(W.var()); vSe = float(W.var(1).std() / math.sqrt(nw))
        c1 = float((W[:, :-1] * W[:, 1:]).mean() / W.var())
        sw = s[:nw * Lw].reshape(nw, Lw); vs = float(sw.var())
        c1p = 1 - vs / (2 * p["VarS_pred"])
        nm = n_match(table, ph)
        out.append(f"\nBloc {path} : {len(zz):,} zeros, rang {rank:.0e}, T ~ {p['height']:.3e}, N_eff = {p['N_eff']:.2f}")
        out.append(f"  phi mesure = {ph:+.4f} +- {phe:.4f}")
        zb = z(ph, phe, p["phi_BK"], p["phi_BK_sigma"])
        out.append(f"  BK     : predit {p['phi_BK']:+.4f}  z = {zb:+.2f}  {verdict(zb)}")
        for k in MODELS:
            zk = z(ph, phe, p[f"phi_{k}"], p[f"phi_{k}_sigma"])
            out.append(f"  {k:6s} : predit {p[f'phi_{k}']:+.4f}  z = {zk:+.2f}  {verdict(zk)}")
        zv = z(vS, vSe, p["VarS_pred"], p["VarS_pred_sigma"])
        out.append(f"  Var S  : mesure {vS:.4f} +- {vSe:.4f}, predit {p['VarS_pred']:.4f}  z = {zv:+.2f}  {verdict(zv)}")
        out.append(f"  C(1)   : mesure {c1:.4f}, predit avec Var S verrouillee {c1p:.4f} ; identite exacte 1 - Var(s)/(2 Var S) = {1 - vs/(2*vS):.4f}")
        out.append(f"  N_match: taille de CUE reproduisant phi = {nm:.2f} (hypothese de l'auteur : 6 ; N_eff = {p['N_eff']:.2f})")
    txt = "\n".join(out); print(txt); REPORT.write_text(txt + "\n", encoding="utf-8")
    print(f"\nRapport : {REPORT}")


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prepare"); p1.add_argument("--zeros6", required=True)
    p1.add_argument("--ranks", type=float, nargs="+", default=[1e21, 1e22])
    p2 = sub.add_parser("validate"); p2.add_argument("--block", nargs=2, action="append", required=True,
                                                     metavar=("FICHIER", "RANG"))
    a = ap.parse_args()
    prepare(a) if a.cmd == "prepare" else validate(a)


if __name__ == "__main__":
    main()
