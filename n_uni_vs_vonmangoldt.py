import math
import os
import urllib.request

C = 0.049
ln2 = math.log(2)
U = 2*math.pi*C/ln2

def density_UNI(x):
    t = x * U / (2*math.pi)
    if t <= 1: return 1e-10
    return (U/(2*math.pi)) * math.log(t)

def find_next(m_current, tol=1e-10):
    d = density_UNI(m_current)
    m_next = m_current + (1.0/d if d > 0 else 1.5)
    for _ in range(50):
        n_steps = max(50, int((m_next - m_current)*20))
        step = (m_next - m_current)/n_steps
        integral = 0.0; x = m_current
        for __ in range(n_steps):
            y1 = density_UNI(x); y2 = density_UNI(x+step)
            integral += (y1+y2)*step/2.0; x += step
        F = integral - 1.0; dF = density_UNI(m_next)
        if dF <= 1e-12: m_next *= 1.01; continue
        m_new = m_next - F/dF
        if abs(m_new - m_next) < tol: return m_new
        m_next = m_new
    return m_next

def N_vonMangoldt(T):
    return (T/(2*math.pi))*math.log(T/(2*math.pi)) - T/(2*math.pi) + 7/8

def N_UNI_count(T, gammas):
    return sum(1 for g in gammas if g <= T)

def load_zeros(path):
    zeros = []
    with open(path, 'r') as f:
        for line in f:
            for tok in line.strip().split():
                try:
                    v = float(tok)
                    if v > 0: zeros.append(v)
                except: pass
    return sorted(zeros)

# Charger zeros6.txt
zeros_path = 'zeros6.txt'
if not os.path.exists(zeros_path):
    print("Téléchargement de zeros6.txt...")
    url = "https://www-users.cse.umn.edu/~odlyzko/zeta_tables/zeros6"
    urllib.request.urlretrieve(url, zeros_path)
    print("Téléchargement terminé.")

print("Chargement des zéros d'Odlyzko...")
zeros_ref = load_zeros(zeros_path)
T_max = zeros_ref[-1]
print(f"  {len(zeros_ref):,} zéros chargés — T_max = {T_max:.1f}")

# Générer les gamma_k UNI jusqu'à T_max
print(f"Génération des γₖ UNI jusqu'à T = {T_max:.0f}...")
m = [14.134725/U]
gamma_uni = [14.134725]
while gamma_uni[-1] < T_max:
    m.append(find_next(m[-1]))
    gamma_uni.append(m[-1]*U)
print(f"  {len(gamma_uni):,} dents générées")

# Comparaison N_vonM vs N_UNI count
print()
print("="*55)
print("Cohérence structurelle N_vonM vs N_UNI count")
print("="*55)
print(f"{'T':>10} | {'N_vonM':>10} | {'N_UNI count':>12} | {'Écart':>8}")
print('-'*48)

T_vals = [100, 500, 1000, 5000, 10000, 50000, 100000, 500000, T_max]
for T in T_vals:
    nvm = N_vonMangoldt(T)
    nuni = N_UNI_count(T, gamma_uni)
    ecart = abs(nvm - nuni)
    print(f"{T:>10.0f} | {nvm:>10.1f} | {nuni:>12} | {ecart:>8.1f}")

print()
print("Corrélation de Pearson N_vonM vs N_UNI count :")
import numpy as np
T_test = [100, 500, 1000, 5000, 10000, 50000, 100000]
vm_vals = [N_vonMangoldt(T) for T in T_test]
uni_vals = [N_UNI_count(T, gamma_uni) for T in T_test]
corr = np.corrcoef(vm_vals, uni_vals)[0,1]
print(f"  r = {corr:.8f}")
