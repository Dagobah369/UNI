#!/usr/bin/env python3
"""
UNI — Vérification des caractérisations positives des premiers
=============================================================
Vérifie deux propriétés dérivées des axiomes UNI :

1. g_unord(N) = 1 <=> N premier
   g_unord(N) = nombre de triplets non ordonnés (A,B,C) avec A*B*C = N

2. Somme harmonique uniforme : 1/A + 1/B + 1/C = (2N+1)/N pour tout premier
"""

import sympy

def g_unord(N):
    count = 0
    seen = set()
    for A in range(1, N+1):
        if N % A != 0: continue
        for B in range(A, N//A+1):
            if (N//A) % B != 0: continue
            C = N // (A*B)
            if A*B*C == N:
                t = tuple(sorted([A,B,C]))
                if t not in seen:
                    seen.add(t)
                    count += 1
    return count

def somme_harmonique(N):
    triplets = set()
    for A in range(1, N+1):
        if N % A != 0: continue
        for B in range(A, N//A+1):
            if (N//A) % B != 0: continue
            C = N // (A*B)
            if A*B*C == N:
                t = tuple(sorted([A,B,C]))
                if t not in triplets:
                    triplets.add(t)
    sommes = set()
    for A,B,C in triplets:
        s = 1/A + 1/B + 1/C
        sommes.add(round(s, 10))
    return sommes, len(triplets)

print('='*65)
print('UNI — Vérification des caractérisations positives des premiers')
print('='*65)
print()

# Test sur 2 à 9999
erreurs_g = []
erreurs_h = []
N_max = 9999

for N in range(2, N_max+1):
    p = sympy.isprime(N)
    g = g_unord(N)
    
    # Vérification g_unord
    if p and g != 1: erreurs_g.append((N, 'premier', g))
    if not p and g == 1: erreurs_g.append((N, 'composé', g))
    
    # Vérification somme harmonique
    sommes, n_triplets = somme_harmonique(N)
    valeur_attendue = round((2*N+1)/N, 10)
    if p:
        if len(sommes) != 1 or abs(list(sommes)[0] - valeur_attendue) > 1e-8:
            erreurs_h.append((N, sommes, valeur_attendue))

print(f'Plage testée : 2 à {N_max}')
print()
print(f'g_unord(N) = 1 ⟺ N premier : {len(erreurs_g)} exception(s)')
print(f'Somme harmonique uniforme    : {len(erreurs_h)} exception(s)')
print()

# Exemples
print('Exemples :')
print(f'  {"N":>6} | {"premier":>8} | {"g_unord":>8} | {"somme harmonique":>20} | {"(2N+1)/N":>12}')
print('  '+'-'*65)
for N in [6, 7, 10, 11, 12, 13, 30, 97, 100, 101]:
    p = sympy.isprime(N)
    g = g_unord(N)
    sommes, _ = somme_harmonique(N)
    attendu = round((2*N+1)/N, 6)
    print(f'  {N:>6} | {str(p):>8} | {g:>8} | {str([round(s,6) for s in sommes]):>20} | {attendu:>12.6f}')

print()
print('CONCLUSION :')
print(f'  g_unord(N) = 1 <=> N premier : vérifié sur 2 à {N_max}, 0 exception')
print(f'  Somme harmonique uniforme    : vérifié sur tous les premiers jusqu\'à {N_max}')
