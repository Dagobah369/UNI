#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UNI — Fermeture complete de la derive spectrale (Riemann–Siegel + comptage)
===========================================================================

Trois couches, comme dans la section « Fermeture complete » :
  1. Macro  : le peigne UNI = phase de Riemann–Siegel theta(t)  (N0 = theta/pi + 1)
  2. Micro  : l'adresse fine, lue par zeta entier via Z(t) (somme sur les entiers
              n <= sqrt(t/2pi) + termes correctifs C0, C1, C2, C3)
  3. Comptage : une dent par unite -> le k-ieme changement de signe de Z est le
              k-ieme zero ; les paires serrees sont detectees et resolues.

Les zeros sont GENERES sans aucune donnee externe. Le fichier d'Odlyzko sert
uniquement a la validation a posteriori.

Usage :
  python uni_zeros_rs.py Zeros1.txt              (100 000 zeros, ~10 s + table ~40 s la 1re fois)
  python uni_zeros_rs.py zeros6.txt              (2 001 052 zeros, ~5-10 min)
  python uni_zeros_rs.py zeros6.txt --n 500000   (seulement les 500 000 premiers)

Sorties : uni_rs_zeros.txt (zeros generes), uni_rs_report.txt (validation)
Dependances : numpy, mpmath
"""
import sys, time, argparse, re
import numpy as np
import mpmath as mp

TP = 2 * np.pi

# ---------------------------------------------------------------------------
# Couche 1 — macro : phase theta(t) et comptage lisse N0(t) = theta/pi + 1
# ---------------------------------------------------------------------------
def theta(t):
    return t/2*np.log(t/TP) - t/2 - np.pi/8 + 1/(48*t) + 7/(5760*t**3)

def N0(t):
    return theta(t)/np.pi + 1

def rho(t):                      # densite = derivee de N0 = densite UNI
    return np.log(t/TP)/TP

# ---------------------------------------------------------------------------
# Termes correctifs de Riemann–Siegel : C0..C3 (fonctions de p = frac(a))
# Psi(p) = cos(2pi(p^2-p-1/16)) / cos(2pi p), singularites effacables.
# Les derivees de Psi sont calculees une fois en haute precision (mpmath) sur
# une grille fine de p, puis interpolees. La table est mise en cache.
# ---------------------------------------------------------------------------
import os
_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uni_rs_ctable.npy")

def _build_corrections(npts=4001):
    if os.path.exists(_CACHE):
        tab = np.load(_CACHE)
    else:
        print("  construction de la table C0..C3 (une seule fois, ~40 s)...", flush=True)
        mp.mp.dps = 50
        psi = lambda p: mp.cos(2*mp.pi*(p*p - p - mp.mpf(1)/16)) / mp.cos(2*mp.pi*p)
        P = np.linspace(0, 1, npts)
        tab = np.empty((5, npts)); tab[0] = P
        pi2, pi4, pi6 = mp.pi**2, mp.pi**4, mp.pi**6
        for i, pv in enumerate(P):
            q = mp.mpf(float(pv))
            if abs(mp.cos(2*mp.pi*q)) < mp.mpf('1e-30'):
                q += mp.mpf('1e-25')                       # singularite effacable
            d = list(mp.diffs(psi, q, 9))
            tab[1, i] = float(d[0])
            tab[2, i] = float(-d[3]/(96*pi2))
            tab[3, i] = float(d[2]/(64*pi2) + d[6]/(18432*pi4))
            tab[4, i] = float(-d[1]/(64*pi2) - d[5]/(3840*pi4) - d[9]/(5308416*pi6))
        np.save(_CACHE, tab)
    P = tab[0]; h = P[1] - P[0]; n = len(P)
    def lagrange4(q, row):
        # interpolation de Lagrange a 4 points sur grille uniforme (erreur ~ h^4)
        x = np.asarray(q, float) / h
        i = np.clip(np.floor(x).astype(int) - 1, 0, n - 4)
        s = x - i
        y0, y1, y2, y3 = row[i], row[i+1], row[i+2], row[i+3]
        return (-(s-1)*(s-2)*(s-3)/6*y0 + s*(s-2)*(s-3)/2*y1
                - s*(s-1)*(s-3)/2*y2 + s*(s-1)*(s-2)/6*y3)
    return tuple((lambda q, row=row: lagrange4(q, row)) for row in tab[1:])

C0f, C1f, C2f, C3f = _build_corrections()

# ---------------------------------------------------------------------------
# Couche 2 — micro : Z(t) vectorise (somme sur les entiers + reste)
# ---------------------------------------------------------------------------
def Z(t, chunk=20000):
    t = np.asarray(t, float)
    out = np.empty_like(t)
    for s in range(0, len(t), chunk):
        tt = t[s:s+chunk]
        a = np.sqrt(tt/TP); N = a.astype(int); p = a - N
        th = theta(tt)
        res = np.empty_like(tt)
        for n0 in np.unique(N):
            m = N == n0
            n = np.arange(1, n0+1)
            ln_n, inv_sqrt = np.log(n), 1/np.sqrt(n)
            ts = tt[m]
            res[m] = 2*(np.cos(th[m][:, None] - ts[:, None]*ln_n[None, :]) * inv_sqrt).sum(1)
        u = np.sqrt(TP/tt)                                   # (2pi/t)^(1/2)
        R = (-1.0)**(N-1) * np.sqrt(u) * (C0f(p) + C1f(p)*u + C2f(p)*u**2 + C3f(p)*u**3)
        out[s:s+chunk] = res + R
    return out

def Z_exact(t):                  # mpmath, pour les basses hauteurs ou la serie est faible
    mp.mp.dps = 25
    return float(mp.siegelz(t))

# ---------------------------------------------------------------------------
# Couche 3 — comptage : balayage, paires serrees, raffinement
# ---------------------------------------------------------------------------
def scan(t_start, t_end, frac=1/8):
    """grille uniforme dans l'espace deplie : N0(G_j) = N0(t_start) + j*frac
       (pas = frac * espacement local, une dent par unite de N0)"""
    j = np.arange(int((N0(t_end) - N0(t_start))/frac) + 2)
    target = N0(t_start) + j*frac
    G = t_start + j*frac/rho(t_start + 50.0)
    G = np.maximum(G, t_start)
    for _ in range(50):
        G = G - (N0(G) - target)/rho(np.maximum(G, 7.0))
        G = np.maximum(G, 7.0)
    return G

def bisect(a, b, fa, iters=12, secant=4):
    """bissection courte (encadrement garanti) puis quelques pas de secante"""
    for _ in range(iters):
        c = (a+b)/2; fc = Z(c)
        left = np.sign(fa) != np.sign(fc)
        b = np.where(left, c, b); a = np.where(left, a, c); fa = np.where(left, fa, fc)
    fb = Z(b)
    for _ in range(secant):
        d = fb - fa
        c = np.where(d != 0, b - fb*(b-a)/np.where(d != 0, d, 1), (a+b)/2)
        c = np.clip(c, np.minimum(a, b), np.maximum(a, b))
        a, fa, b, fb = b, fb, c, Z(c)
    return b

def find_hidden_pairs(G, ZG):
    """local min de |Z| sans changement de signe -> possible paire serree.
       On cherche l'extremum par section doree ; s'il traverse 0, deux zeros."""
    s = np.sign(ZG)
    i = np.where((np.abs(ZG[1:-1]) < np.abs(ZG[:-2])) & (np.abs(ZG[1:-1]) < np.abs(ZG[2:]))
                 & (s[:-2] == s[1:-1]) & (s[1:-1] == s[2:]))[0] + 1
    if len(i) == 0: return np.array([]), np.array([]), np.array([])
    a, b, sg = G[i-1].copy(), G[i+1].copy(), s[i]
    g = (np.sqrt(5)-1)/2
    for _ in range(40):
        c = b - g*(b-a); d = a + g*(b-a)
        fc, fd = sg*Z(c), sg*Z(d)
        m = fc < fd
        b = np.where(m, d, b); a = np.where(m, a, c)
    xm = (a+b)/2; fm = Z(xm)
    hit = np.sign(fm) != sg
    return G[i-1][hit], xm[hit], G[i+1][hit]

def generate(n_zeros, t_end_hint):
    t0 = time.time()
    G = scan(14.0, t_end_hint)
    print(f"  grille : {len(G):,} points", flush=True)
    ZG = Z(G)
    print(f"  Z evaluee sur la grille ({time.time()-t0:.0f}s)", flush=True)
    sc = np.where(np.sign(ZG[:-1]) != np.sign(ZG[1:]))[0]
    a, b, fa = G[sc], G[sc+1], ZG[sc]
    roots = bisect(a, b, fa)
    # paires serrees cachees entre deux points de grille
    L, M, R = find_hidden_pairs(G, ZG)
    if len(M):
        fL, fM = Z(L), Z(M)
        r1 = bisect(L, M, fL); r2 = bisect(M, R, fM)
        roots = np.concatenate([roots, r1, r2])
    roots = np.sort(roots)
    print(f"  {len(roots):,} zeros localises dont {2*len(M)} en paires serrees ({time.time()-t0:.0f}s)", flush=True)
    # polissage exact a basse hauteur (t < 150) avec mpmath
    low = roots < 150
    for j in np.where(low)[0]:
        x0 = roots[j]
        roots[j] = float(mp.findroot(lambda x: mp.siegelz(x), (x0-1e-3, x0+1e-3), solver='secant'))
    return roots[:n_zeros]

# ---------------------------------------------------------------------------
def load(path):
    txt = open(path, errors="ignore").read().splitlines()
    vals = [float(l) for l in txt if re.fullmatch(r"\s*[+-]?\d+(\.\d*)?([eE][+-]?\d+)?\s*", l)]
    v = np.array(vals); return v[v > 0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zeros_file", help="fichier d'Odlyzko (validation uniquement)")
    ap.add_argument("--n", type=int, default=None, help="nombre de zeros a generer")
    args = ap.parse_args()

    ref = load(args.zeros_file)
    n = len(ref) if args.n is None else min(args.n, len(ref))
    print("="*78); print("UNI — Fermeture complete : peigne theta(t) + Z(t) + comptage"); print("="*78)
    # borne haute de la generation tiree du comptage lisse seul (pas des donnees)
    T = 14.0
    while N0(T) < n + 2: T *= 1.05
    print(f"  cible : {n:,} zeros, hauteur ~{T:,.0f}")
    t0 = time.time()
    z = generate(n, T)
    dt = time.time() - t0

    ok = len(z) == n
    E = np.abs(z - ref[:len(z)]) if ok else None
    lines = []
    lines.append(f"Zeros generes : {len(z):,} / {n:,}   (temps {dt:.0f}s)")
    if ok:
        lines.append(f"Ordre : k-ieme genere = k-ieme Odlyzko a < 1e-6 : {(E<1e-6).sum():,} / {n:,}")
        for th in [1e-6, 1e-7, 1e-8, 1e-9]:
            lines.append(f"  erreur < {th:g} : {(E<th).mean()*100:6.2f} %")
        lines.append(f"MAE  : {E.mean():.3e}")
        lines.append(f"Max  : {E.max():.3e}  (k = {E.argmax()+1})")
        lines.append("Reference : peigne seul (ANA) MAE = %.6f" % np.mean(np.abs(
            ref[:n] - _comb(ref[0], n))))
    else:
        lines.append("Nombre de zeros different de la reference : verifier la grille (frac).")
    rep = "\n".join(lines)
    print(rep)
    np.savetxt("uni_rs_zeros.txt", z, fmt="%.9f")
    open("uni_rs_report.txt", "w", encoding="utf-8").write(rep + "\n")
    print("Fichiers : uni_rs_zeros.txt, uni_rs_report.txt")

def _comb(g1, n):
    """peigne UNI (int rho = 1) ancre en gamma_1, pour comparaison"""
    k = np.arange(n); target = N0(g1) + k
    g = g1 + k/ max(rho(g1), 1e-9)
    g = np.maximum(g, g1)
    for _ in range(60):
        g = g - (N0(g) - target)/rho(g)
    return g

if __name__ == "__main__":
    main()
