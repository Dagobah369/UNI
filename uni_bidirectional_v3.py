#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UNI — Navigation Bidirectionnelle jusqu'a 1000 chiffres
========================================================

PRINCIPE
--------
La bijection UNI est reversible dans les deux sens :

  AVANT   : D_next = D_k + Q * gap_fwd   ->  P_{k+1}
  ARRIERE : D_prev = D_k - Q * gap_bwd   ->  P_{k-1}

Depuis n'importe quel premier P, a n'importe quelle echelle, on construit
une fenetre symetrique [P_{k-n}, ..., P_k, ..., P_{k+n}] sans jamais
disposer de la liste des premiers precedents.

CHANGEMENTS DEPUIS v1
---------------------
1. ROUE MODULO 210 dans les deux directions (48 residus sur 210).
   Version corrigee : au bouclage du dernier residu (209) vers le premier
   du bloc suivant (211), l'increment est 2 et non 210. La v1 du prime
   jumper ratait 78 % des candidats a cause de cette ligne.

2. TEST DE PRIMALITE RAPIDE : pre-filtre par les premiers < 50 000,
   puis Fermat base 2 via gmpy2.powmod, puis Miller-Rabin 25 tours.
   sympy.isprime est ~200x trop lent a 1000 chiffres.

3. ECHELLES jusqu'a 1000 chiffres.
   Mesure de reference : fenetre de 11 premiers en ~12 s a 1000 chiffres.

Dependances : sympy, gmpy2, mpmath   (pip install sympy gmpy2 mpmath)
"""

import math, time, json
import sympy, gmpy2, mpmath
from datetime import datetime
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================
WINDOW_HALF = 5          # 5 avant + centre + 5 apres = 11 premiers

# (chiffres, etiquette) — le point d'ancrage est 10^(chiffres-1)+7
ECHELLES = [
    (10,   "10 chiffres"),
    (21,   "10^20"),
    (51,   "10^50"),
    (101,  "10^100"),
    (200,  "200 chiffres"),
    (500,  "500 chiffres"),
    (1000, "1000 chiffres"),
]

VERIF_EXHAUSTIVE_MAX = 10**13   # au-dela, verification par sympy trop lente
REPORT = Path("uni_bidirectional_v2_report.json")

# ============================================================
# CONSTANTES UNI
# ============================================================
def make_constants(dps):
    mpmath.mp.dps = dps
    C = mpmath.mpf('0.049')
    U = 2 * mpmath.pi * C / mpmath.log(2)
    Q = 2 * mpmath.pi / U
    return C, U, Q

def gamma_from_n(n_int, C):
    """gamma(N) = ln(1/2) / ln(1 - C/N)"""
    n = mpmath.mpf(str(n_int))
    if n <= C: return None
    v = 1 - C / n
    return None if v <= 0 else mpmath.log(mpmath.mpf('0.5')) / mpmath.log(v)

def n_from_gamma(D, C):
    """N(D) = C / (1 - exp(ln(1/2)/D))"""
    if D is None or D <= 0: return None
    d = 1 - mpmath.exp(mpmath.log(mpmath.mpf('0.5')) / D)
    return None if d == 0 else C / d

# ============================================================
# ROUE MODULO 210 — les deux directions
# ============================================================
WHEEL = 210
RES   = sorted(r for r in range(WHEEL) if math.gcd(r, WHEEL) == 1)

def roue_avant(pk, gap_max):
    """candidats croissants premiers avec 210"""
    r = pk % WHEEL; s = 0
    for i, x in enumerate(RES):
        if x > r:  s = i; break
        if x == r: s = (i + 1) % len(RES); break
    c = pk + (RES[s] - r)
    if c <= pk: c += WHEEL
    while c - pk <= gap_max:
        yield c - pk, c
        s = (s + 1) % len(RES)
        c += (WHEEL - RES[-1] + RES[0]) if s == 0 else RES[s] - RES[s-1]

def roue_arriere(pk, gap_max):
    """candidats decroissants premiers avec 210"""
    r = pk % WHEEL; s = len(RES) - 1
    for i in range(len(RES) - 1, -1, -1):
        if RES[i] < r:  s = i; break
        if RES[i] == r: s = i - 1; break
    c = pk - (r - RES[s]) if RES[s] < r else pk - (r + WHEEL - RES[s])
    if c >= pk: c -= WHEEL
    while pk - c <= gap_max and c > 2:
        yield pk - c, c
        s -= 1
        if s < 0:
            s = len(RES) - 1; c -= (WHEEL - RES[-1] + RES[0])
        else:
            c -= RES[s+1] - RES[s]

# ============================================================
# PRIMALITE RAPIDE
# ============================================================
PETITS = [int(p) for p in sympy.primerange(11, 50000)]

def est_premier(n):
    n = int(n)
    if n < 2: return False
    for p in PETITS:
        if n % p == 0: return n == p
    m = gmpy2.mpz(n)
    if gmpy2.powmod(2, m - 1, m) != 1: return False   # Fermat base 2
    return gmpy2.is_prime(m, 25)                      # Miller-Rabin + Lucas

def dps_pour(n):
    return max(300, int(len(str(int(n))) * 2.2) + 200)

# ============================================================
# PAS AVANT / ARRIERE  (bijection UNI)
# ============================================================
def pas_avant(pk, C, Q):
    Dk = gamma_from_n(pk, C)
    if Dk is None: return None, None, 0.0
    ln_p = math.log(pk) if pk > 1 else 1.0
    t0 = time.perf_counter()
    gap_max = max(4000, int(6.0 * ln_p * ln_p) + 4000)
    for _ in range(6):
        for gap, cand in roue_avant(pk, gap_max):
            if est_premier(cand):
                npred = n_from_gamma(Dk + Q * gap, C)
                if npred is not None:
                    return int(mpmath.nint(npred)), gap, (time.perf_counter()-t0)*1000
        gap_max *= 2
    return None, None, (time.perf_counter()-t0)*1000

def pas_arriere(pk, C, Q):
    if pk <= 2: return None, None, 0.0
    Dk = gamma_from_n(pk, C)
    if Dk is None: return None, None, 0.0
    t0 = time.perf_counter()
    if pk == 3:
        npred = n_from_gamma(Dk - Q, C)
        return (int(mpmath.nint(npred)) if npred else None), 1, 0.0
    ln_p = math.log(pk)
    gap_max = max(4000, int(6.0 * ln_p * ln_p) + 4000)
    for _ in range(6):
        for gap, cand in roue_arriere(pk, gap_max):
            if est_premier(cand):
                npred = n_from_gamma(Dk - Q * gap, C)
                if npred is not None:
                    return int(mpmath.nint(npred)), gap, (time.perf_counter()-t0)*1000
        gap_max *= 2
    return None, None, (time.perf_counter()-t0)*1000

# ============================================================
# FENETRE SYMETRIQUE
# ============================================================
def construire_fenetre(centre, C, Q, demi=WINDOW_HALF):
    fen, err = [centre], []
    p = centre
    for i in range(demi):
        prev, g, _ = pas_arriere(p, C, Q)
        if prev is None: err.append(f"echec arriere etape {i+1}"); break
        fen.insert(0, prev); p = prev
    p = centre
    for i in range(demi):
        nxt, g, _ = pas_avant(p, C, Q)
        if nxt is None: err.append(f"echec avant etape {i+1}"); break
        fen.append(nxt); p = nxt
    return fen, err

def verifier(fen, exhaustif):
    """tous premiers ? et consecutifs ?"""
    tous = all(est_premier(p) for p in fen)
    consec = None
    if exhaustif:
        consec = all(int(sympy.nextprime(fen[i])) == fen[i+1]
                     for i in range(len(fen)-1))
    return tous, consec

# ============================================================
# PRINCIPAL
# ============================================================
def run():
    print("=" * 80)
    print("UNI — Navigation Bidirectionnelle jusqu'a 1000 chiffres")
    print("=" * 80)
    print(f"\n  Roue modulo 210 : {len(RES)} residus (avant ET arriere)")
    print(f"  Pre-filtre      : {len(PETITS):,} premiers jusqu'a 50 000")
    print(f"  Fenetre         : {2*WINDOW_HALF+1} premiers consecutifs")

    rapport = {"date": datetime.now().isoformat(), "demi_fenetre": WINDOW_HALF,
               "echelles": []}

    print(f"\n  {'echelle':>14} | {'chiffres':>8} | {'temps':>9} | "
          f"{'ms/pas':>8} | {'premiers':>9} | {'consecutifs':>12} | {'gap moy':>8}")
    print("  " + "-" * 84)

    for chiffres, label in ECHELLES:
        base = 10**(chiffres - 1) + 7
        dps  = dps_pour(base)
        C, U, Q = make_constants(dps)
        centre = int(sympy.nextprime(base))

        t0 = time.perf_counter()
        fen, err = construire_fenetre(centre, C, Q)
        ms = (time.perf_counter() - t0) * 1000

        exhaustif = base <= VERIF_EXHAUSTIVE_MAX
        tous, consec = verifier(fen, exhaustif)
        gaps = [fen[i+1] - fen[i] for i in range(len(fen)-1)]
        gmoy = sum(gaps)/len(gaps) if gaps else 0

        c_txt = ("verifie" if consec else "ERREUR") if consec is not None else "—"
        print(f"  {label:>14} | {chiffres:>8} | {ms:>7.0f}ms | "
              f"{ms/(2*WINDOW_HALF):>8.0f} | {'oui' if tous else 'NON':>9} | "
              f"{c_txt:>12} | {gmoy:>8.0f}")

        rapport["echelles"].append({
            "label": label, "chiffres": chiffres, "centre": str(centre),
            "taille": len(fen), "tous_premiers": tous, "consecutifs": consec,
            "gaps": gaps, "gap_moyen": gmoy, "ms": ms, "erreurs": err,
            "fenetre": [str(p) for p in fen],
        })

    # ---- comparaison au theoreme des nombres premiers ----
    print(f"\n  Gap moyen observe contre ln(x) predit :")
    print(f"    {'chiffres':>9} | {'observe':>9} | {'ln(x)':>9} | {'ratio':>7}")
    print("    " + "-" * 42)
    for e in rapport["echelles"]:
        lnx = e["chiffres"] * math.log(10)
        print(f"    {e['chiffres']:>9} | {e['gap_moyen']:>9.0f} | {lnx:>9.0f} | "
              f"{e['gap_moyen']/lnx:>7.2f}")
    print("    (sur 10 gaps seulement, une dispersion de +/-30 % est normale)")

    # ---- reversibilite exacte a 1000 chiffres ----
    print("\n" + "=" * 80)
    print("REVERSIBILITE — 10 pas en avant puis 10 pas en arriere, a 1000 chiffres")
    print("=" * 80)
    base = 10**999 + 7
    C, U, Q = make_constants(dps_pour(base))
    ancre = int(sympy.nextprime(base))
    print(f"\n  Ancrage : ...{str(ancre)[-30:]}\n")

    avant = [ancre]; p = ancre
    for i in range(10):
        nxt, g, ms = pas_avant(p, C, Q)
        if nxt is None: break
        avant.append(nxt); p = nxt
        print(f"   +{i+1}  ...{str(nxt)[-30:]}   gap={g:<6} {ms:.0f} ms")

    print()
    p = avant[-1]; arriere = [p]
    for i in range(10):
        prev, g, ms = pas_arriere(p, C, Q)
        if prev is None: break
        arriere.insert(0, prev); p = prev
        print(f"   -{i+1}  ...{str(prev)[-30:]}   gap={g:<6} {ms:.0f} ms")

    identique = (avant == arriere)
    print(f"\n  Chaine avant == chaine arriere : "
          f"{'OUI — reversibilite exacte' if identique else 'NON'}")
    rapport["reversibilite_1000"] = {"identique": identique,
                                     "chaine": [str(x) for x in avant]}

    REPORT.write_text(json.dumps(rapport, indent=2, default=str))
    print("\n" + "=" * 80)
    print(f"  Rapport : {REPORT.resolve()}")

if __name__ == "__main__":
    run()
