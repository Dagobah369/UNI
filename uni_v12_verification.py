#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UNI — rapport v12 : script de verification des sections 5.1 a 5.4, 8.3, 8.5 et 8.6
==================================================================================

Recalcule chaque chiffre de ces sections a partir des zeros generes par le moteur
UNI (uni_rs_zeros.txt, sortie de uni_zeros_rs.py) et ecrit un rapport.

Usage :
  python uni_v12_verification.py uni_rs_zeros.txt                 (tout, ~20-40 min)
  python uni_v12_verification.py uni_rs_zeros.txt --quick         (echantillons reduits, ~5 min)
  python uni_v12_verification.py uni_rs_zeros.txt --sections 5.2 8.6

Sorties : uni_v12_verification.txt (rapport), et la console.
Dependances : numpy, sympy
"""
import sys, time, argparse, random
import numpy as np
from sympy import factorint, primerange, randprime

TP = 2 * np.pi
C_UNI = 0.049
Q = np.log(2) / C_UNI
OUT = []


def say(s=""):
    print(s, flush=True)
    OUT.append(s)


def N0(t):                       # partie lisse du comptage (le peigne UNI)
    return (t / TP) * np.log(t / TP) - t / TP + 7 / 8


def rho(t):                      # densite du peigne
    return np.log(t / TP) / TP


def comb(g1, n):                 # peigne UNI ancre en gamma_1 : N0(g_k) = N0(g1) + k
    k = np.arange(n)
    target = N0(g1) + k
    g = g1 + 1.0 + k * 0.5
    for _ in range(60):
        g = g - (N0(g) - target) / rho(g)
    return g


def auc(score, lab):
    r = np.argsort(np.argsort(score))
    n1 = lab.sum(); n0 = len(lab) - n1
    return (r[lab].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)


def lam_true(v):
    f = factorint(int(v))
    return np.log(list(f)[0]) if len(f) == 1 else 0.0


# ---------------------------------------------------------------------------
# Lecture spectrale (formule de Landau) avec fenetre lissee sin^2
# ---------------------------------------------------------------------------
def window_kernel(D, a, L):
    """integrale de 2 sin^2(pi u/L) cos(D (a+u)) sur [0, L]"""
    def F(k):
        k = np.where(np.abs(k) < 1e-12, 1e-12, k)
        return (np.exp(1j * k * L) - 1) / (1j * k)
    w = 2 * np.pi / L
    return np.real(np.exp(1j * D * a) * (F(D) - 0.5 * F(D + w) - 0.5 * F(D - w)))


def landau_read(z, windows, x, clean=None):
    """Lambda(x) estime depuis les zeros des fenetres [(indice, nombre)].
       clean = (y, Lambda(y)) : contributions connues a retirer (sauf x lui-meme)."""
    lx = np.log(np.asarray(x, float))
    A = np.zeros(len(lx)); pred = np.zeros(len(lx)); Ltot = 0.0
    for i, k in windows:
        g = z[i:i + k]; a = g[0]; L = g[-1] - g[0]; Ltot += L
        w = 2 * np.sin(np.pi * (g - a) / L) ** 2
        for s in range(0, len(g), 3000):
            A += (np.cos(np.outer(lx, g[s:s + 3000])) * w[s:s + 3000]).sum(1)
        if clean is not None:
            ys, lam = clean
            for s in range(0, len(ys), 500):
                D = lx[:, None] - np.log(ys[s:s + 500])[None, :]
                K = window_kernel(D, a, L); K[np.abs(D) < 1e-12] = 0.0
                pred += (-(1 / TP) * (lam[s:s + 500] / np.sqrt(ys[s:s + 500]))[None, :] * K).sum(1)
    return -(TP / Ltot) * np.sqrt(np.asarray(x, float)) * (A - pred)


def reach(est, n, pp):
    ok = (est > 0.35) == pp
    bad = np.where(~ok)[0]
    return int(n[bad[0]] - 1) if len(bad) else int(n[-1])


# ---------------------------------------------------------------------------
# 5.1 Premiere couche : l'echelle
# ---------------------------------------------------------------------------
def sec_5_1(z, quick):
    say("\n=== 5.1 Premiere couche : l'echelle ===")
    M = 100000
    zz = z[:M]; g = comb(zz[0], M)
    k = np.arange(M); u = N0(zz) - N0(zz[0]) - k
    S = u - u.mean(); delta = -u / rho(zz)
    rows = []
    for b in range(10):
        sl = slice(b * 10000, (b + 1) * 10000)
        t = zz[sl].mean()
        rows.append((t, np.mean(np.abs(delta[sl] - delta[sl].mean())), S[sl].std()))
    r = np.array(rows)
    pred = np.sqrt(np.log(np.log(r[:, 0]))) / np.log(r[:, 0] / TP)
    say(f"  100 000 zeros : MAE(gamma) bloc 0 -> 9 : facteur observe {r[-1,1]/r[0,1]:.4f}, predit par l'echelle {pred[-1]/pred[0]:.4f}")
    say(f"  ecart-type de S (unites de dents) bloc 0 -> 9 : facteur {r[-1,2]/r[0,2]:.3f} (croissance de Selberg)")
    if len(z) > 1_000_000:
        G = comb(z[0], len(z))
        e = np.abs(z - G)
        first, last = e[:10000].mean(), e[-10000:].mean()
        f = lambda t: np.sqrt(np.log(np.log(t)) / (2 * np.pi ** 2)) * TP / np.log(t / TP)
        pr = f(z[-10000:]).mean() / f(z[:10000]).mean()
        say(f"  {len(z):,} zeros : MAE peigne seul = {e.mean():.6f} ; premier -> dernier bloc {first:.4f} -> {last:.4f} "
            f"(facteur {last/first:.3f}, predit {pr:.3f})")


# ---------------------------------------------------------------------------
# 5.2 Deuxieme couche : l'amplitude et la constante c
# ---------------------------------------------------------------------------
def sec_5_2(z, quick):
    say("\n=== 5.2 Deuxieme couche : l'amplitude, constante c ===")
    k = np.arange(1, len(z) + 1); Sz = (k - 0.5) - N0(z)
    edges = np.unique(np.logspace(np.log10(200), np.log10(z[-1]), 25))
    rng = np.random.default_rng(1)
    T, C1, C2 = [], [], []
    say(f"  {'hauteur':>10} {'c aux zeros':>12} {'c uniforme':>11}")
    for a, b in zip(edges[:-1], edges[1:]):
        m = (z >= a) & (z < b)
        if m.sum() < 2000: continue
        t = np.exp(np.log(z[m]).mean())
        c1 = 2 * np.pi ** 2 * Sz[m].var() - np.log(np.log(t))
        tu = rng.uniform(a, b, 200000); su = np.searchsorted(z, tu) - N0(tu)
        c2 = 2 * np.pi ** 2 * su.var() - np.log(np.log(t))
        T.append(t); C1.append(c1); C2.append(c2)
        say(f"  {t:>10.0f} {c1:>12.4f} {c2:>11.4f}")
    T, C1, C2 = map(np.array, (T, C1, C2))
    say(f"  ecart moyen uniforme - zeros = {np.mean(C2-C1):.4f}  (2 pi^2 / 12 = {2*np.pi**2/12:.4f})")
    for s0 in range(0, min(9, len(T) - 3), 2):
        X = np.c_[np.ones_like(T[s0:]), 1 / np.log(T[s0:])]
        p = np.linalg.lstsq(X, C2[s0:], rcond=None)[0]
        r = C2[s0:] - X @ p; cov = np.linalg.inv(X.T @ X) * r.var(ddof=2)
        say(f"  c_inf (lecture uniforme, depart bloc {s0}) = {p[0]:.3f} +- {np.sqrt(cov[0,0]):.3f}")
    ps = np.array(list(primerange(2, 10 ** 6 if quick else 10 ** 7)), float)
    b = sum(((1 / m - 1 / m ** 2) * ps ** -m).sum() for m in range(2, 60))
    say(f"  Goldston (conjecture forte de correlation de paires) : 1 + gamma - sum = {1 + 0.5772156649 - b:.4f}")


# ---------------------------------------------------------------------------
# 5.3 Le cycle de 10
# ---------------------------------------------------------------------------
def sec_5_3(z, quick):
    say("\n=== 5.3 Le cycle de 10 ===")
    zz = z[:100000]; k = np.arange(len(zz))
    S = N0(zz) - N0(zz[0]) - k; S -= S.mean()
    tot = S.var()
    for L in [10, 20, 50, 100, 1000, 10000]:
        n = len(S) // L; W = S[:n * L].reshape(n, L)
        say(f"  fenetre L = {L:>5} : part de la variance de S contenue dans la fenetre = {100*W.var(1).mean()/tot:6.2f} %")
    E = (S[:99990].reshape(-1, 10)); E = E - E.mean(1, keepdims=True)
    say(f"  profil moyen par position 1..10 : max |moyenne| = {np.abs(E.mean(0)).max():.4f} ; "
        f"ecart-type par position {E.std(0).min():.3f} a {E.std(0).max():.3f}")
    Cm = np.corrcoef(E[:-1, 9], E[1:, 0])[0, 1]; Cf = np.corrcoef(E[:-1, 0], E[1:, 9])[0, 1]
    say(f"  transmission : distance 1 (pos 10 -> pos 1 suivante) {Cm:+.3f} ; distance 19 {Cf:+.3f}")


# ---------------------------------------------------------------------------
# 5.4 Troisieme couche : les premiers ; loi en ln X / ln t
# ---------------------------------------------------------------------------
def prime_terms(X, powers=True, smooth=True):
    L = []
    for p in primerange(2, X + 1):
        m = 1
        while p ** m <= X:
            L.append((m * np.log(p), 1 / (m * p ** (m / 2))))
            if not powers: break
            m += 1
    T = np.array(L)
    w = np.cos(np.pi * T[:, 0] / (2 * np.log(X))) ** 2 if smooth else np.ones(len(T))
    return T[:, 0], T[:, 1] * w


def S_primes(t, ln_n, amp):
    out = np.zeros_like(t)
    for s in range(0, len(ln_n), 400):
        out -= (np.sin(np.outer(t, ln_n[s:s + 400])) * amp[s:s + 400]).sum(1) / np.pi
    return out


def sec_5_4(z, quick):
    say("\n=== 5.4 Troisieme couche : l'adresse, ecrite par les premiers ===")
    M = 20000 if quick else 100000
    zz = z[:M]; k = np.arange(M); target = N0(zz[0]) + k
    g = comb(zz[0], M); off = np.mean(N0(zz) - target)
    s = -(N0(zz) - target - off)
    for P in [2, 7, 100, 1000]:
        ln_n, amp = prime_terms(P, powers=False, smooth=False)
        c = np.corrcoef(s, S_primes(zz, ln_n, amp))[0, 1]
        say(f"  premiers <= {P:>4} : variance de S expliquee = {100*c*c:5.1f} %")
    say(f"  peigne seul : MAE = {np.mean(np.abs(zz-g)):.4f}  ({M:,} zeros)")
    configs = [(100, False, False), (3000, True, True)] + ([] if quick else [(30000, True, True)])
    for X, pw, sm in configs:
        ln_n, amp = prime_terms(X, pw, sm); y = g.copy()
        for _ in range(3):
            y = y - (N0(y) + S_primes(y, ln_n, amp) - target - off) / rho(y)
        e = np.abs(zz - y)
        say(f"  + p^m <= {X:>5} ({'lissage' if sm else 'coupure brute'}) : MAE = {e.mean():.4f}, mediane {np.median(e):.4f}")
    say("  loi de decroissance (erreur relative au peigne, en fraction d'espacement) :")
    rows = []
    for k0 in ([10_000, 1_900_000] if quick else [10_000, 200_000, 1_900_000]):
        if k0 + 5000 > len(z): continue
        idx = np.arange(k0, k0 + 5000); z5 = z[idx]; tg = idx + 0.5
        g5 = z5.copy()
        for _ in range(30): g5 = g5 - (N0(g5) - tg) / rho(g5)
        base = np.mean(np.abs(z5 - g5) * rho(z5)); t = z5.mean()
        for X in [30, 300, 3000]:
            ln_n, amp = prime_terms(X); y = g5.copy()
            for _ in range(4): y = y - (N0(y) + S_primes(y, ln_n, amp) - tg) / rho(y)
            e = np.mean(np.abs(z5 - y) * rho(z5)); u = np.log(X) / np.log(t)
            rows.append((u, e / base)); say(f"    t~{t:>9.0f}  X={X:>5}  u={u:.3f}  erreur relative {100*e/base:5.1f} %")
    u, f = np.array(rows).T; m = u < 0.95
    p = np.linalg.lstsq(np.c_[np.ones(m.sum()), np.log(1 - u[m])], np.log(f[m]), rcond=None)[0]
    say(f"  ajustement : erreur relative = {np.exp(p[0]):.3f} (1 - ln X/ln t)^{p[1]:.3f}")


# ---------------------------------------------------------------------------
# 8.3 Plateau C(1), polarite, miroir zeros -> premiers, lecture locale
# ---------------------------------------------------------------------------
def sec_8_3(z, quick):
    say("\n=== 8.3 Questions resolues et miroir ===")
    k = np.arange(1, len(z) + 1); S = (k - 0.5) - N0(z)
    def ac1(y): y = y - y.mean(); return (y[:-1] @ y[1:]) / (y @ y)
    edges = np.r_[10 ** np.arange(4.0, 6.06, 0.25), z[-1]]
    say("  identite du plateau : C(1) = 1 - Var(s) / (2 Var S)")
    for a, b in zip(edges[:-1], edges[1:]):
        m = (z >= a) & (z < b)
        if m.sum() < 6000: continue
        idx = np.where(m)[0]; idx = idx[idx < len(z) - 1]
        sg = N0(z[idx + 1]) - N0(z[idx])
        say(f"    t~{np.exp(np.log(z[m]).mean()):>10.0f} : C(1) mesure {ac1(S[m]):.4f}, predit {1 - sg.var()/(2*S[idx].var()):.4f}")
    s = np.diff(N0(z)) - 1; r = np.corrcoef(s[:-1], s[1:])[0, 1]
    say(f"  polarite : correlation des ecarts {r:.4f} ; inversions mesurees {np.mean(s[:-1]*s[1:]<0):.4f}, "
        f"gaussienne predite {0.5 + np.arcsin(-r)/np.pi:.4f}")
    NMAX = 2000 if quick else 6000
    n = np.arange(2, NMAX + 1); TL = np.array([lam_true(v) for v in n]); pp = TL > 0
    est = landau_read(z, [(0, 100000)], n)
    say(f"  miroir : 100 000 zeros, n <= {NMAX} : classement exact jusqu'a N = {reach(est, n, pp)} ; "
        f"erreur max sur Lambda {np.abs(est - TL).max():.3f}")
    say("  lecture locale (fenetre isolee de longueur L a la hauteur t0) :")
    n = np.arange(2, 8001); TL = np.array([lam_true(v) for v in n]); pp = TL > 0
    Ls = [5000, 20000] if quick else [5000, 20000, 75000]
    for L in Ls:
        for t0 in [100, 200000, 1000000]:
            i = np.searchsorted(z, t0); j = np.searchsorted(z, t0 + L)
            if j >= len(z): continue
            N = reach(landau_read(z, [(i, j - i)], n), n, pp)
            say(f"    L={L:>6} t0={t0:>8} : {j-i:>7} zeros, lecture exacte jusqu'a N = {N:>5}, L/N = {L/max(N,1):5.1f}, "
                f"rapport au territoire L/(Q N) = {L/(Q*max(N,1)):.2f}")


# ---------------------------------------------------------------------------
# 8.5 et 8.6 : les sept lectures testees
# ---------------------------------------------------------------------------
def sec_8_6(z, quick):
    say("\n=== 8.5 / 8.6 Lectures a l'adresse UNI et sept contraintes ===")
    Nmax = 30000 if quick else 80000
    N = np.arange(2, Nmax + 1)
    gam = np.log(0.5) / np.log(1 - C_UNI / N)
    if gam[-1] > z[-1]:
        say("  (plage de zeros insuffisante pour l'echantillon)"); return
    fac = [factorint(int(v)) for v in N]
    Om = np.array([sum(f.values()) for f in fac]); prime = Om == 1
    sop = np.array([sum(p * e for p, e in f.items()) for f in fac])
    sp = (Om == 2) & np.array([len(f) == 2 for f in fac]); xs = sop[sp] / np.sqrt(N[sp])
    cnt = np.searchsorted(z, gam)
    S = cnt - N0(gam); ph = np.mod(N0(gam), 1.0)
    j = np.clip(cnt, 1, len(z) - 1); dn = np.minimum(gam - z[j - 1], z[j] - gam) * rho(gam)
    say(f"  [1] position statique, N = 2..{Nmax} :")
    for name, f in [("S(gamma(N))", S), ("phase dans la dent", ph), ("distance au zero", dn)]:
        say(f"      {name:20s} AUC premiers {auc(f, prime):.4f}  corr Omega {np.corrcoef(f, Om)[0,1]:+.4f}  "
            f"corr (p+q)/sqrtN {np.corrcoef(f[sp], xs)[0,1]:+.4f}")
    idx = cnt[:, None] + np.arange(12)[None, :]
    sg = np.diff(N0(z[idx]), axis=1)
    W0 = sg[:, :10] / sg[:, :10].sum(1, keepdims=True); W1 = sg[:, 1:11] / sg[:, 1:11].sum(1, keepdims=True)
    q = W1[:, -1]; wo = W0[:, 0]; J = q - wo; ell = np.log((1 - q) / (1 - wo))
    F = [q, J, ell, np.sign(J), W0.var(1), W0[:, :5].sum(1) - 0.5,
         np.abs(np.diff(W0, axis=1)).sum(1), np.abs(np.diff(W0, 2, axis=1)).sum(1), ph]
    X = np.column_stack(F); X = (X - X.mean(0)) / X.std(0)
    m = (np.gcd(N, 210) == 1) & (N > 7); Xo = X[m]; po = prime[m]
    def lda(Xtr, ytr, Xte):
        w = np.linalg.lstsq(np.c_[np.ones(len(Xtr)), Xtr], ytr.astype(float), rcond=None)[0]
        return np.c_[np.ones(len(Xte)), Xte] @ w
    nsplit, nperm = (10, 30) if quick else (30, 100)
    res = [auc(lda(Xo[t], po[t], Xo[~t]), po[~t]) for t in
           (np.random.default_rng(100 + r).random(m.sum()) < 0.5 for r in range(nsplit))]
    nul = []
    for r in range(nperm):
        pp_ = np.random.default_rng(1000 + r).permutation(po); t = np.random.default_rng(2000 + r).random(m.sum()) < 0.5
        nul.append(auc(lda(Xo[t], pp_[t], Xo[~t]), pp_[~t]))
    say(f"  [2] dynamique locale (9 quantites combinees, premiers vs composes premiers avec 210) : "
        f"AUC {np.mean(res):.4f} ; temoin {np.mean(nul):.4f} +- {np.std(nul):.4f} ; p ~ {np.mean(np.array(nul) >= np.mean(res)):.2f}")
    # [3] decomposition ln N = ln d + ln(N/d)
    t0, L = 100.0, 25000.0
    i = np.searchsorted(z, t0); jj = np.searchsorted(z, t0 + L); win = [(i, jj - i)]
    ok = 0; random.seed(7); ntest = 10 if quick else 30; fps = []
    for _ in range(ntest):
        p_ = int(randprime(50, 2000)); q_ = int(randprime(50, 2000)); p_, q_ = min(p_, q_), max(p_, q_)
        Nn = p_ * q_; d = np.arange(max(2, int(np.ceil(Nn / (L / 12)))), int(np.sqrt(Nn)) + 1)
        if len(d) == 0: continue
        lam = landau_read(z, win, Nn / d)
        ok += int(d[np.argmax(lam)] == p_ and lam.max() > 0.35); fps.append(int(((lam > 0.35) & (d != p_)).sum()))
    say(f"  [3] decomposition des frequences : facteur retrouve {ok}/{ntest} ; faux pics moyens par entier {np.mean(fps):.1f}")
    # [4] synthese d'ouverture, [5] ciel nettoye, [7] crible auto-amorce, sur n <= 3000
    n = np.arange(2, 3001); TL = np.array([lam_true(v) for v in n]); pp = TL > 0
    T0, K = 200000.0, 24000; i0 = np.searchsorted(z, T0)
    cont = [(i0, K)]
    def spread(Mw, f): k = K // Mw; tot = int(K * f); return [(i0 + int(j * (tot - k) / (Mw - 1)), k) for j in range(Mw)]
    r_c = reach(landau_read(z, cont, n), n, pp)
    say(f"  [4] synthese d'ouverture (24 000 zeros) : continue N = {r_c}")
    for Mw in [2, 4, 8]:
        say(f"      {Mw} fenetres espacees (x16) : N = {reach(landau_read(z, spread(Mw, 16), n), n, pp)}")
    ys = n[(n <= 1300) & pp].astype(float); lam = TL[(n <= 1300) & pp]
    say(f"  [5] ciel nettoye (puissances connues <= 1300) : continue N = {reach(landau_read(z, cont, n, (ys, lam)), n, pp)} ; "
        f"4 espacees N = {reach(landau_read(z, spread(4, 16), n, (ys, lam)), n, pp)}")
    say(f"  [6] cout en Unites : voir 8.3 (rapport L/(Q N))")
    est = landau_read(z, cont, n); B = reach(est, n, pp)
    ys = n[(n <= B) & (est > 0.35)].astype(float)
    lam = np.array([lam_true(v) for v in ys])
    B2 = reach(landau_read(z, cont, n, (ys, lam)), n, pp)
    say(f"  [7] crible auto-amorce : etape 0 N = {B} -> etape 1 N = {B2} (gain {B2-B:+d})")


SECTIONS = {"5.1": sec_5_1, "5.2": sec_5_2, "5.3": sec_5_3, "5.4": sec_5_4, "8.3": sec_8_3, "8.6": sec_8_6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zeros_file", help="uni_rs_zeros.txt (sortie de uni_zeros_rs.py)")
    ap.add_argument("--quick", action="store_true", help="echantillons reduits")
    ap.add_argument("--sections", nargs="*", default=list(SECTIONS))
    a = ap.parse_args()
    z = np.loadtxt(a.zeros_file)
    say("=" * 78); say("UNI — verification du rapport v12"); say("=" * 78)
    say(f"zeros : {len(z):,}, de {z[0]:.6f} a {z[-1]:,.6f}{'  (mode rapide)' if a.quick else ''}")
    for s in a.sections:
        t = time.time(); SECTIONS[s](z, a.quick); say(f"  [{s} : {time.time()-t:.0f} s]")
    open("uni_v12_verification.txt", "w", encoding="utf-8").write("\n".join(OUT) + "\n")
    say("\nRapport : uni_v12_verification.txt")


if __name__ == "__main__":
    main()
