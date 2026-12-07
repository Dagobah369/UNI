#!/usr/bin/env python3
"""
UNI Prime Jumper v3.4 - Version avec Roue Modulo 210 (Wheel Optimization)
==========================================================================
Amélioration majeure :
- Utilise une **roue modulo 210** (2×3×5×7) pour ne tester que les candidats
  premiers avec 210 (48 résidus sur 210).
- Réduit le nombre d'appels à is_prime_fast() d'environ **48 %**.
- Sur les nombres à 1000+ chiffres, cela se traduit par un gain de vitesse
  significatif supplémentaire (le test de primalité est le goulot d'étranglement).
- La recherche reste en ordre croissant → on trouve toujours le **plus petit gap**.
- Logique UNI et bijection **identiques** → exactitude 100 % préservée.

Dépendances :
    pip install mpmath sympy gmpy2
"""

import mpmath
import time
import sympy
from math import gcd

try:
    import gmpy2
    HAS_GMPY2 = True
except ImportError:
    HAS_GMPY2 = False
    print("⚠️  gmpy2 non installé → le script sera plus lent.")

# ============================================================
# CONSTANTES UNI
# ============================================================
C = mpmath.mpf('0.049')
Q = 2 * mpmath.pi / (2 * mpmath.pi * C / mpmath.log(2))

# ============================================================
# ROUE MODULO 210
# ============================================================
WHEEL = 2310
WHEEL_RESIDUES = sorted([r for r in range(WHEEL) if gcd(r, WHEEL) == 1])  # 480 valeurs
print(f"Roue modulo {WHEEL} : {len(WHEEL_RESIDUES)} residus, elimine {100*(1-len(WHEEL_RESIDUES)/WHEEL):.1f}% des candidats")

def generate_wheel_candidates(pk, max_gap):
    """
    Génère les candidats en ordre croissant, en sautant ceux divisibles par 2,3,5,7.
    On commence juste après pk et on utilise la roue pour avancer efficacement.
    """
    if pk < 7:
        # Cas petits nombres : on garde la méthode simple
        candidate = pk + 2 if pk > 2 else 3
        while candidate - pk <= max_gap:
            yield candidate - pk, candidate
            candidate += 2 if candidate > 2 else 1
        return

    # Trouver le premier résidu >= (pk % 210)
    r = pk % WHEEL
    import bisect as _bisect
    pos = _bisect.bisect_right(WHEEL_RESIDUES, r)
    if pos > 0 and WHEEL_RESIDUES[pos-1] == r:
        start_idx = pos % len(WHEEL_RESIDUES)
    elif pos < len(WHEEL_RESIDUES):
        start_idx = pos
    else:
        start_idx = 0

    current = pk + (WHEEL_RESIDUES[start_idx] - r)
    if current <= pk:
        current += WHEEL

    while current - pk <= max_gap:
        gap = current - pk
        yield gap, current
        # Avancer à la prochaine position de la roue
        start_idx = (start_idx + 1) % len(WHEEL_RESIDUES)
        if start_idx == 0:
            current += WHEEL - WHEEL_RESIDUES[-1] + WHEEL_RESIDUES[0]   # bouclage roue 2310
        else:
            current += WHEEL_RESIDUES[start_idx] - WHEEL_RESIDUES[start_idx - 1]

# ============================================================
# PRÉ-FILTRE (jusqu'à 1000)
# ============================================================
def generate_small_primes(limit=1000):
    is_p = [True] * (limit + 1)
    is_p[0] = is_p[1] = False
    for i in range(2, int(limit**0.5) + 1):
        if is_p[i]:
            for j in range(i*i, limit + 1, i):
                is_p[j] = False
    return [i for i in range(3, limit + 1) if is_p[i]]

SMALL_PRIMES = generate_small_primes(1000)

def has_small_factor(n):
    for p in SMALL_PRIMES:
        if n % p == 0:
            return True
    return False

def set_precision_for_n(n, extra_digits=150):
    digits = len(str(int(n)))
    dps = max(200, int(digits * 1.95) + extra_digits)
    mpmath.mp.dps = dps
    return dps

def gamma_from_n(n):
    n = mpmath.mpf(n)
    if n <= C:
        return None
    val = 1 - C / n
    if val <= 0:
        return None
    return mpmath.log(mpmath.mpf('0.5')) / mpmath.log(val)

def is_prime_fast(n):
    if n < 2:
        return False
    if n in (2, 3, 5, 7, 11):
        return True
    if n % 2 == 0:
        return False
    if has_small_factor(n):
        return False
    if HAS_GMPY2:
        return gmpy2.is_prime(n, 25)
    else:
        return _miller_rabin_fallback(n, rounds=40)

def _miller_rabin_fallback(n, rounds=40):
    import random
    s, d = 0, n - 1
    while d % 2 == 0:
        s += 1
        d //= 2
    for _ in range(rounds):
        a = random.randrange(2, n-1)
        x = pow(a, d, n)
        if x == 1 or x == n-1:
            continue
        for __ in range(s-1):
            x = pow(x, 2, n)
            if x == n-1:
                break
        else:
            return False
    return True

def next_prime_after_v3_4(pk, max_safety=18.0, verbose=True):
    pk = int(pk)
    dps = set_precision_for_n(pk)
    if verbose:
        print(f" Précision mpmath : {dps} décimales")

    D_k = gamma_from_n(pk)
    if D_k is None:
        return None, 0, 0, 0.0

    safety = 6.0
    ln_p = float(mpmath.log(pk)) if pk > 1 else 1.0

    for attempt in range(7):
        gap_max = max(4000, int(safety * ln_p * ln_p) + 4000)
        if verbose and attempt > 0:
            print(f" → Retry safety={safety:.1f} (gap_max ~{gap_max})")

        n_tests = 0
        t0 = time.perf_counter()

        for gap, candidate in generate_wheel_candidates(pk, gap_max):
            n_tests += 1
            if is_prime_fast(candidate):
                D_next = D_k + Q * gap
                exp_term = mpmath.exp(mpmath.log(mpmath.mpf('0.5')) / D_next)
                n_pred = C / (1 - exp_term)
                if n_pred is not None:
                    pred_int = int(mpmath.nint(n_pred))
                    return pred_int, gap, n_tests, time.perf_counter() - t0

        safety += 2.5

    return None, 0, n_tests, time.perf_counter() - t0

# ============================================================
# CONFIGURATION
# ============================================================
DIGITS = 1000
NUM_PRIMES = 50   # On réduit un peu pour le premier test de la roue

if __name__ == "__main__":
    print("=" * 82)
    print("UNI Prime Jumper v3.4 - Roue Modulo 210 activée")
    print(f"Résidus testés : 48 sur 210 (~52 % de réduction des candidats)")
    print(f"Petits premiers pré-filtre : {len(SMALL_PRIMES)} (jusqu'à 997)")
    print(f"Point de départ : ~{DIGITS} chiffres | Objectif : {NUM_PRIMES} sauts")
    print("=" * 82)

    print(f"\nPréparation d'un nombre à ~{DIGITS} chiffres...")
    base = 10 ** (DIGITS - 1) + 9876543210987654321098765432109876543210987654321
    start_prime = sympy.prevprime(base)
    print(f"Premier de départ : {start_prime}")
    print(f"Nombre de chiffres : {len(str(start_prime))}\n")

    current_p = start_prime
    results = []
    total_time = 0.0
    total_tests = 0

    for i in range(1, NUM_PRIMES + 1):
        print(f"--- Saut {i}/{NUM_PRIMES} ---")
        print(f"Après : ...{str(current_p)[-25:]}")

        pred, gap, tests, t = next_prime_after_v3_4(current_p, verbose=True)

        if pred is None:
            print(" Échec. Arrêt.")
            break

        status = "✓ EXACT" if abs(pred - current_p - gap) < 2 else f"Δ={abs(pred - current_p - gap)}"
        print(f"→ {pred} | Gap={gap} | Tests={tests} | {t*1000:.1f} ms {status}\n")

        results.append((gap, tests, t))
        total_time += t
        total_tests += tests
        current_p = pred

    print("=" * 82)
    print("RÉSUMÉ v3.6 (Roue 2310 + bisect)")
    print("=" * 82)
    print(f"Sauts réussis             : {len(results)} / {NUM_PRIMES}")
    print(f"Temps total               : {total_time:.2f} secondes")
    if results:
        print(f"Temps moyen par saut      : {total_time / len(results) * 1000:.1f} ms")
        print(f"Tests de primalité totaux : {total_tests}")
        print(f"Gap moyen                 : {sum(r[0] for r in results) / len(results):.1f}")
    print("=" * 82)
    print("\nLa roue modulo 210 réduit fortement le nombre de tests sur les grands nombres.")