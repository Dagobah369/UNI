#!/usr/bin/env python3
"""
UNI — Fluctuation v2 : correction d'unites + autocorrelation controlee
======================================================================

CORRECTIONS PAR RAPPORT A LA v1
--------------------------------
1. UNITES. delta_k = gamma_reel_k - gamma_UNI_k n'est PAS S(t).
   C'est S(t) divise par la densite locale :

       delta_k  ~  - S(gamma_k) * 2pi / ln(gamma_k / 2pi)

   La v1 comparait delta directement a la loi de Selberg, sans diviser
   par l'espacement. Corrige ici : on calcule
       S_k = -delta_k / espacement(gamma_k)
   et c'est S_k qui se compare a sqrt(ln ln t / (2 pi^2)).

2. AUTOCORRELATION. La v1 normalisait delta globalement, alors que sa
   variance varie d'un facteur 2 entre decades. Cette non-stationnarite
   fabrique de la correlation positive aux grands decalages.
   Ici : normalisation LOCALE (fenetre glissante), autocorrelation
   calculee DECADE PAR DECADE, plus un TEMOIN en bruit blanc de meme
   variance locale. Si le temoin reproduit le motif, le motif vient de
   la methode et non des zeros.

Entree  : zeros6.txt dans le meme dossier
Sortie  : console + uni_fluctuation_v2_report.json
Depend. : numpy
"""

import numpy as np, math, json, re, os
from pathlib import Path
from datetime import datetime

TWO_PI  = 2*math.pi
FICHIER = "zeros6.txt"
RAPPORT = Path("uni_fluctuation_v2_report.json")
LAGS    = [1,2,3,4,5,6,8,10,15,20,30,50,100]
FEN     = 2001          # fenetre de normalisation locale (impair)

# ---------------- peigne UNI ----------------
def Ncount(T): return (T/TWO_PI)*(math.log(T/TWO_PI)-1.0)
def dNcount(T): return math.log(T/TWO_PI)/TWO_PI

def invN(v, guess):
    T = guess
    for _ in range(100):
        d = dNcount(T)
        if d <= 0: T *= 1.1; continue
        Tn = T - (Ncount(T)-v)/d
        if Tn <= TWO_PI: Tn = (T+TWO_PI)/2
        if abs(Tn-T) < 1e-12*max(1.0,abs(T)): return Tn
        T = Tn
    return T

def peigne(g0, M):
    v0 = Ncount(g0); g = np.empty(M); g[0]=g0; T=g0
    for k in range(1,M):
        T = invN(v0+k, T + TWO_PI/math.log(max(T,7.0)/TWO_PI)); g[k]=T
        if k % 400000 == 0: print(f"    ... {k:,}")
    return g

def charger(p):
    if not os.path.exists(p):
        raise SystemExit(f"Fichier introuvable : {p}")
    v = np.array([float(x) for x in
                  re.findall(r"[-+]?\d+\.\d+", Path(p).read_text(errors="ignore"))])
    v = v[v>0]; v.sort(); return v

def selberg(t): return math.sqrt(math.log(math.log(t))/(2*math.pi**2))

def norm_locale(x, fen=FEN):
    """centre et reduit x par moyenne/ecart-type glissants (elimine la
       non-stationnarite d'amplitude)."""
    n = len(x); k = fen//2
    c = np.cumsum(np.insert(x,0,0.0)); c2 = np.cumsum(np.insert(x*x,0,0.0))
    lo = np.clip(np.arange(n)-k, 0, n); hi = np.clip(np.arange(n)+k+1, 0, n)
    cnt = hi-lo
    mu  = (c[hi]-c[lo])/cnt
    var = (c2[hi]-c2[lo])/cnt - mu*mu
    sd  = np.sqrt(np.maximum(var,1e-300))
    return (x-mu)/sd

def autocorr(y, lags):
    y = y - y.mean(); v = np.mean(y*y)
    return {m: float(np.mean(y[:-m]*y[m:])/v) for m in lags}

# ---------------- principal ----------------
def main():
    print("="*78)
    print("UNI — Fluctuation v2 (unites corrigees + temoin)")
    print("="*78)

    print("\nChargement...")
    z = charger(FICHIER); M = len(z)
    print(f"  {M:,} zeros   gamma_1={z[0]:.6f}   gamma_max={z[-1]:.1f}")

    print("Generation du peigne...")
    g = peigne(z[0], M)

    delta = z - g
    esp   = TWO_PI/np.log(z/TWO_PI)          # espacement moyen local
    S     = -delta/esp                        # <-- la correction d'unites

    # ---- [1] loi de S, par decade ----
    print("\n[1] AMPLITUDE de S(t) par decade   (S = -delta / espacement)")
    print(f"    {'decade':>19} | {'n':>9} | {'std(S)':>8} | {'Selberg':>8} | {'ratio':>6} | {'asym':>7} | {'aplat':>7}")
    print("    "+"-"*76)
    bornes = [1e2,1e3,1e4,1e5,1e6,1e7]; dec=[]
    for a,b in zip(bornes[:-1],bornes[1:]):
        m = (z>=a)&(z<b)
        if m.sum()<500: continue
        s = S[m]; t = math.sqrt(a*b); p = selberg(t)
        sk = float(((s-s.mean())**3).mean()/s.std()**3)
        ku = float(((s-s.mean())**4).mean()/s.std()**4-3)
        print(f"    {a:>8.0e} - {b:<8.0e} | {m.sum():>9,} | {s.std():>8.4f} | {p:>8.4f} |"
              f" {s.std()/p:>6.3f} | {sk:>+7.3f} | {ku:>+7.3f}")
        dec.append({"min":a,"max":b,"n":int(m.sum()),"std_S":float(s.std()),
                    "selberg":p,"ratio":float(s.std()/p),"asym":sk,"aplat":ku})
    print("    (ratio -> 1 = accord avec la loi de Selberg ; asym/aplat -> 0 = gaussienne)")

    # ---- [2] autocorrelation, normalisation locale, par decade, + temoin ----
    print("\n[2] AUTOCORRELATION de S, normalise localement (fenetre "
          f"{FEN}), decade par decade")
    print("    TEMOIN = bruit blanc gaussien traite exactement pareil.\n")

    rng = np.random.default_rng(12345)
    resultats = {}
    for a,b in zip(bornes[:-1],bornes[1:]):
        m = (z>=a)&(z<b)
        if m.sum()<20000: continue
        s  = norm_locale(S[m])
        w  = norm_locale(rng.standard_normal(int(m.sum())))
        ac = autocorr(s, LAGS); at = autocorr(w, LAGS)
        lab = f"{a:.0e}-{b:.0e}"
        resultats[lab] = {"n":int(m.sum()),"signal":ac,"temoin":at}
        print(f"    decade {lab}   (n={m.sum():,})")
        print(f"      {'m':>4} | {'C(m) signal':>12} | {'C(m) temoin':>12} | {'ecart':>9}")
        print("      "+"-"*46)
        for L in LAGS:
            d = ac[L]-at[L]
            flag = "  <--" if abs(d)>0.05 else ""
            print(f"      {L:>4} | {ac[L]:>+12.5f} | {at[L]:>+12.5f} | {d:>+9.5f}{flag}")
        print()

    # ---- [3] reference : espacements des vrais zeros ----
    zs = np.diff(z)*(np.log(z[:-1]/TWO_PI)/TWO_PI)
    ac_esp = autocorr(zs, [1,2,3])
    print(f"[3] REFERENCE — espacements normalises des vrais zeros")
    print(f"    ecart-type : {zs.std():.4f}   (GUE ~0.42, Poisson 1.0, peigne 0.0)")
    print(f"    C(1)={ac_esp[1]:+.4f}  C(2)={ac_esp[2]:+.4f}  C(3)={ac_esp[3]:+.4f}"
          f"   (GUE : C(1) ~ -0.27)")

    print("\n"+"="*78)
    print("LECTURE")
    print("="*78)
    print("""
  [1] Si le ratio monte vers 1 avec la hauteur, le peigne est un repere
      valide et S est bien le terme de Selberg. Resultat attendu, solide.

  [2] La colonne ECART (signal - temoin) est la seule qui compte.
      Si elle est proche de 0 partout : la fluctuation est du bruit dans
      ces coordonnees, le motif de la v1 venait de la non-stationnarite.
      Si un ecart persiste AUX MEMES decalages DANS TOUTES les decades :
      c'est une structure reelle, et c'est un resultat.
""")
    print("="*78)

    Path(RAPPORT).write_text(json.dumps({
        "date": datetime.now().isoformat(), "n_zeros": int(M),
        "fenetre_normalisation": FEN,
        "amplitude_par_decade": dec,
        "autocorrelation": resultats,
        "espacements_reels": {"std":float(zs.std()),
                              "autocorr":{str(k):v for k,v in ac_esp.items()}},
    }, indent=2))
    print(f"\n  Rapport : {RAPPORT.resolve()}")

if __name__ == "__main__":
    main()
