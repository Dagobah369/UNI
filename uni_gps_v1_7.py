#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
UNI GPS v1.7 — Navigation bidirectionnelle
==========================================

Deux modes :

1) SPECTRAL
   Entrées :
       - rang central n
       - nombre de positions de chaque côté K (1..500)
   Sortie :
       - jusqu'à K positions précédentes
       - position centrale
       - K positions suivantes
       - une valeur par ligne
   Fichier :
       uni_zeros.txt

2) PRIME
   Entrées :
       - entier central N (< 1000 chiffres)
       - nombre de premiers de chaque côté K (1..500)
   Sortie :
       - K premiers précédents
       - premier central de référence
       - K premiers suivants
       - une valeur par ligne
   Fichier :
       uni_primes.txt

Remarque :
- La branche spectrale (v1.6) compte les zeros par balayage exact de Z(t) depuis gamma_1 :
  le rang n est l'indice du zero, sans inversion approchee de N0. Cout ~ O(T log T).
- La branche PRIME utilise gmpy2 si disponible, sinon sympy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import mpmath as mp


GAMMA1 = mp.mpf("14.134725141734693790457251983562470270784257115699")
MAX_DIGITS = 1000
MAX_SIDE = 500


# ---------------------------------------------------------------------------
# Precision / SPECTRAL
# ---------------------------------------------------------------------------

def configure_precision(digits: int) -> None:
    mp.mp.dps = max(120, 2 * digits + 120)


def N0(T):
    T = mp.mpf(T)
    return T / (2 * mp.pi) * (mp.log(T / (2 * mp.pi)) - 1)


def _zero_step() -> "mp.mpf":
    return mp.mpf("0.05")


def zeros_upto(T_end):
    """
    Balayage exact : renvoie la liste des ordonnees des zeros de zeta sur la
    ligne critique, de gamma_1 jusqu'a T_end, dans l'ordre.
    Le k-ieme element est gamma_k : le rang est donc un comptage, pas une
    inversion de la fonction lisse N0 (qui n'est qu'une approximation de
    l'ordonnee moyenne et introduit des ecarts d'un a plusieurs zeros).
    """
    step = _zero_step()
    zs = [+GAMMA1]
    x = GAMMA1 + mp.mpf("0.5")
    xprev = x - step
    fprev = mp.siegelz(xprev)
    while x <= T_end:
        fx = mp.siegelz(x)
        if mp.sign(fx) != mp.sign(fprev):
            zs.append(_bisect_zero(xprev, x, fprev))
        xprev, fprev = x, fx
        x += step
    return zs


def _bisect_zero(a, b, fa):
    for _ in range(80):
        c = (a + b) / 2
        fc = mp.siegelz(c)
        if mp.sign(fc) == mp.sign(fa):
            a, fa = c, fc
        else:
            b = c
    return (a + b) / 2


def spectral_window(center_rank: int, k: int):
    lo = max(1, center_rank - k)
    hi = center_rank + k

    mp.mp.dps = 30  # precision suffisante pour siegelz ; rapide

    sig_digits = max(60, len(str(center_rank)) + 45)

    # borne haute : estimation lisse de gamma_hi, avec une marge
    if hi == 1:
        T_end = GAMMA1 + 1
    else:
        y = N0(GAMMA1) + (mp.mpf(hi) - 1)
        T_end = mp.re(2 * mp.pi * y / mp.lambertw(y / mp.e)) + 4

    zs = zeros_upto(T_end)
    if len(zs) < hi:
        raise RuntimeError("Balayage insuffisant : augmenter la marge T_end.")

    out = []
    for rank in range(lo, hi + 1):
        out.append(mp.nstr(zs[rank - 1], sig_digits, min_fixed=-1000000, max_fixed=1000000))
    return out


# ---------------------------------------------------------------------------
# PRIME
# ---------------------------------------------------------------------------

def get_prime_backend():
    try:
        import gmpy2

        def is_prime(n):
            return bool(gmpy2.is_prime(n))

        def next_prime(n):
            return int(gmpy2.next_prime(n))

        def prev_prime(n):
            if n <= 2:
                raise ValueError("Aucun premier positif précédent 2.")
            if hasattr(gmpy2, "prev_prime"):
                p = int(gmpy2.prev_prime(n))
                if p > 0:
                    return p

            x = n - 1
            if x == 2:
                return 2
            if x % 2 == 0:
                x -= 1
            while x >= 3:
                if gmpy2.is_prime(x):
                    return int(x)
                x -= 2
            return 2

        return is_prime, next_prime, prev_prime

    except Exception:
        pass

    try:
        from sympy import isprime, nextprime, prevprime

        return (
            lambda n: bool(isprime(n)),
            lambda n: int(nextprime(n)),
            lambda n: int(prevprime(n)),
        )

    except Exception:
        raise RuntimeError(
            "Le mode PRIME requiert gmpy2 ou sympy."
        )


def nearest_prime(N: int, is_prime, next_prime, prev_prime):
    if N <= 2:
        return 2

    if is_prime(N):
        return N

    p_prev = prev_prime(N)
    p_next = next_prime(N)

    d_prev = N - p_prev
    d_next = p_next - N

    # En cas d'égalité, on choisit le précédent.
    return p_prev if d_prev <= d_next else p_next


def prime_window(N: int, k: int):
    is_prime, next_prime, prev_prime = get_prime_backend()

    center = nearest_prime(N, is_prime, next_prime, prev_prime)

    previous = []
    x = center
    for _ in range(k):
        if x <= 2:
            break
        x = prev_prime(x)
        previous.append(x)
    previous.reverse()

    following = []
    x = center
    for _ in range(k):
        x = next_prime(x)
        following.append(x)

    return [str(p) for p in previous] + [str(center)] + [str(p) for p in following]


# ---------------------------------------------------------------------------
# Validation / I/O
# ---------------------------------------------------------------------------

def validate_bigint_string(s: str, label: str) -> int:
    s = str(s).strip().lstrip("+")
    if not s.isdigit():
        raise ValueError(f"{label} doit être un entier positif.")

    s2 = s.lstrip("0") or "0"

    if len(s2) > MAX_DIGITS:
        raise ValueError(f"{label} dépasse {MAX_DIGITS} chiffres.")

    n = int(s2)

    if n < 1:
        raise ValueError(f"{label} doit être >= 1.")

    return n


def validate_k(k: int) -> int:
    if not 1 <= k <= MAX_SIDE:
        raise ValueError(
            f"La quantité de chaque côté doit être comprise entre 1 et {MAX_SIDE}."
        )
    return k


def write_lines(path: str, lines):
    Path(path).write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )


def run_spectral(center_rank: int, k: int, out_file: str):
    vals = spectral_window(center_rank, k)
    write_lines(out_file, vals)

    for v in vals:
        print(v)

    print(f"\nFichier : {out_file}", file=sys.stderr)


def run_prime(N: int, k: int, out_file: str):
    vals = prime_window(N, k)
    write_lines(out_file, vals)

    for v in vals:
        print(v)

    print(f"\nFichier : {out_file}", file=sys.stderr)


def interactive():
    print("UNI GPS")
    print("[1] SPECTRAL")
    print("[2] PRIME")

    mode = input("Mode [1/2] : ").strip()

    if mode == "1":
        n = validate_bigint_string(
            input("Rang central n : "),
            "n"
        )
        k = validate_k(
            int(input("Nombre de positions de chaque côté [1..500] : ").strip())
        )
        run_spectral(n, k, "uni_zeros.txt")
        return

    if mode == "2":
        N = validate_bigint_string(
            input("Entier central N : "),
            "N"
        )
        k = validate_k(
            int(input("Nombre de premiers de chaque côté [1..500] : ").strip())
        )
        run_prime(N, k, "uni_primes.txt")
        return

    raise ValueError("Mode invalide.")


def main():
    ap = argparse.ArgumentParser(description="UNI GPS v1.7")
    sub = ap.add_subparsers(dest="mode")

    s = sub.add_parser("spectral")
    s.add_argument("n")
    s.add_argument("k", type=int)
    s.add_argument("--out", default="uni_zeros.txt")

    p = sub.add_parser("prime")
    p.add_argument("N")
    p.add_argument("k", type=int)
    p.add_argument("--out", default="uni_primes.txt")

    args = ap.parse_args()

    try:
        if args.mode is None:
            interactive()
            return

        if args.mode == "spectral":
            run_spectral(
                validate_bigint_string(args.n, "n"),
                validate_k(args.k),
                args.out
            )
            return

        if args.mode == "prime":
            run_prime(
                validate_bigint_string(args.N, "N"),
                validate_k(args.k),
                args.out
            )
            return

    except KeyboardInterrupt:
        print("\nInterrompu.", file=sys.stderr)
        sys.exit(130)

    except Exception as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
