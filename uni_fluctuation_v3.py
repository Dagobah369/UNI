#!/usr/bin/env python3
"""
UNI — Fluctuation v3 : balayage de fenetre et longueur de decorrelation
=======================================================================

CE QUE LA v2 A ETABLI
---------------------
  * Le peigne UNI est rigide (ecart-type d'espacement 1.6e-4).
  * S = -delta/espacement suit la loi de Selberg : ratio 0.85 -> 0.93
    en montant les decades, asymetrie ~0, aplatissement -> 0.
  * L'autocorrelation de S a une forme nette et identique dans les trois
    decades : +0.25 en m=1, changement de signe vers m=2, minimum ~-0.20
    vers m=5-6, remontee. Le temoin bruit blanc est a +/-0.004 : ce n'est
    pas un artefact.

CE QUE LA v3 MESURE
-------------------
  Cette forme est la signature GUE. Un spectre GUE simule la reproduit,
  MAIS seulement a fenetre de normalisation ~11. A fenetre 201 le GUE est
  ecrase a +0.98, alors que les zeros gardent la forme a fenetre 2001.

  Le champ de deplacement des zeros se decorrele donc beaucoup plus vite
  que celui d'un spectre GUE de meme taille. C'est la saturation de Berry
  (1988) : la variance de comptage des zeros sature en ln ln t alors que
  le GUE croit en ln N.

  Ce script balaye la fenetre W et mesure ou la forme disparait, pour
  chaque decade. La quantite d'interet est W* : la fenetre a partir de
  laquelle C(1) depasse 0.5 (la forme est noyee).

Entree  : zeros6.txt dans le meme dossier
Sortie  : console + uni_fluctuation_v3_report.json
Depend. : numpy
"""

import numpy as np, math, json, re, os
from pathlib import Path
from datetime import datetime

TWO_PI  = 2*math.pi
FICHIER = "zeros6.txt"
RAPPORT = Path("uni_fluctuation_v3_report.json")
FENETRES = [11, 21, 51, 101, 201, 501, 1001, 2001, 5001]
LAGS     = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20]

# ---------- peigne ----------
def Nc(T):  return (T/TWO_PI)*(math.log(T/TWO_PI)-1.0)
def dNc(T): return math.log(T/TWO_PI)/TWO_PI
def invN(v, guess):
    T = guess
    for _ in range(100):
        d = dNc(T)
        if d <= 0: T *= 1.1; continue
        Tn = T - (Nc(T)-v)/d
        if Tn <= TWO_PI: Tn = (T+TWO_PI)/2
        if abs(Tn-T) < 1e-12*max(1.0,abs(T)): return Tn
        T = Tn
    return T
def peigne(g0, M):
    v0 = Nc(g0); g = np.empty(M); g[0]=g0; T=g0
    for k in range(1,M):
        T = invN(v0+k, T + TWO_PI/math.log(max(T,7.0)/TWO_PI)); g[k]=T
        if k % 500000 == 0: print(f"    ... {k:,}")
    return g

def charger(p):
    if not os.path.exists(p): raise SystemExit(f"Fichier introuvable : {p}")
    v = np.array([float(x) for x in
        re.findall(r"[-+]?\d+\.\d+", Path(p).read_text(errors="ignore"))])
    v = v[v>0]; v.sort(); return v

def norm_locale(x, fen):
    n=len(x); k=fen//2
    c=np.cumsum(np.insert(x,0,0.0)); c2=np.cumsum(np.insert(x*x,0,0.0))
    lo=np.clip(np.arange(n)-k,0,n); hi=np.clip(np.arange(n)+k+1,0,n); cnt=hi-lo
    mu=(c[hi]-c[lo])/cnt; var=(c2[hi]-c2[lo])/cnt-mu*mu
    return (x-mu)/np.sqrt(np.maximum(var,1e-300))

def ac(y, lags):
    y=y-y.mean(); v=np.mean(y*y)
    return {m: float(np.mean(y[:-m]*y[m:])/v) for m in lags}

# ---------- controle GUE ----------
def gue_segments(N=2000, reps=12, seed=3):
    rng=np.random.default_rng(seed); out=[]
    print(f"  simulation GUE : {reps} matrices {N}x{N} ...")
    for r in range(reps):
        A=(rng.standard_normal((N,N))+1j*rng.standard_normal((N,N)))/math.sqrt(2)
        H=(A+A.conj().T)/2
        ev=np.linalg.eigvalsh(H)/math.sqrt(N)
        x=np.clip(ev/2,-1,1)
        F=(x*np.sqrt(1-x*x)+np.arcsin(x))/math.pi+0.5
        out.append((F*N-np.arange(1,N+1)+0.5)[N//4:3*N//4])
    return out

def W_etoile(courbe_c1, fenetres, seuil=0.5):
    """plus petite fenetre ou C(1) depasse le seuil (interpolation lineaire)"""
    for i in range(1,len(fenetres)):
        a,b = courbe_c1[i-1], courbe_c1[i]
        if a < seuil <= b:
            f=(seuil-a)/(b-a)
            return math.exp(math.log(fenetres[i-1])+f*(math.log(fenetres[i])-math.log(fenetres[i-1])))
    return None

# ---------- principal ----------
def main():
    print("="*82); print("UNI — Fluctuation v3 : balayage de fenetre"); print("="*82)

    print("\nChargement..."); z = charger(FICHIER); M=len(z)
    print(f"  {M:,} zeros   gamma_max={z[-1]:.1f}")
    print("Peigne..."); g = peigne(z[0], M)
    S = -(z-g)/(TWO_PI/np.log(z/TWO_PI))

    bornes=[1e4,1e5,1e6,1e7]
    rapport={"date":datetime.now().isoformat(),"n_zeros":int(M),
             "fenetres":FENETRES,"lags":LAGS,"decades":{},"gue":{}}

    # ---- GUE de reference ----
    print("\n[A] CONTROLE GUE")
    segs=gue_segments()
    gue={}
    for W in FENETRES:
        if W > 800: gue[W]=None; continue
        acc={m:[] for m in LAGS}
        for s in segs:
            r=ac(norm_locale(s,W),LAGS)
            for m in LAGS: acc[m].append(r[m])
        gue[W]={m:float(np.mean(acc[m])) for m in LAGS}
    print(f"\n    {'W':>6} | " + " | ".join(f"m={m:<3}" for m in [1,2,4,6,10]))
    print("    "+"-"*46)
    for W in FENETRES:
        if gue[W] is None: continue
        print(f"    {W:>6} | " + " | ".join(f"{gue[W][m]:>+5.3f}" for m in [1,2,4,6,10]))
    c1g=[gue[W][1] for W in FENETRES if gue[W] is not None]
    fg=[W for W in FENETRES if gue[W] is not None]
    Wg=W_etoile(c1g,fg)
    print(f"\n    W* GUE (C(1) franchit 0.5) : {Wg:.1f}" if Wg else "\n    W* GUE : hors plage")
    rapport["gue"]={"courbes":{str(W):(gue[W] if gue[W] else None) for W in FENETRES},
                    "W_etoile":Wg}

    # ---- zeros, par decade ----
    print("\n[B] ZEROS — autocorrelation de S selon la fenetre W\n")
    for a,b in zip(bornes[:-1],bornes[1:]):
        msk=(z>=a)&(z<b)
        if msk.sum()<50000: continue
        Sd=S[msk]; lab=f"{a:.0e}-{b:.0e}"
        print(f"    decade {lab}  (n={msk.sum():,})")
        print(f"    {'W':>6} | " + " | ".join(f"m={m:<3}" for m in [1,2,4,6,10]))
        print("    "+"-"*46)
        cur={}
        for W in FENETRES:
            if W >= msk.sum()//4: cur[str(W)]=None; continue
            r=ac(norm_locale(Sd,W),LAGS); cur[str(W)]=r
            print(f"    {W:>6} | " + " | ".join(f"{r[m]:>+5.3f}" for m in [1,2,4,6,10]))
        c1=[cur[str(W)][1] for W in FENETRES if cur[str(W)]]
        fz=[W for W in FENETRES if cur[str(W)]]
        Wz=W_etoile(c1,fz)
        print(f"    W* zeros : {Wz:.1f}" if Wz else "    W* zeros : au-dela de la plage testee")
        if Wz and Wg: print(f"    rapport W*_zeros / W*_GUE : {Wz/Wg:.1f}")
        print()
        rapport["decades"][lab]={"n":int(msk.sum()),"courbes":cur,"W_etoile":Wz}

    print("="*82); print("LECTURE"); print("="*82)
    print("""
  W* est la fenetre de normalisation au-dela de laquelle la forme
  caracteristique (pic en m=1, creux vers m=5) est noyee.

  * Si W*_zeros >> W*_GUE : le champ de deplacement des zeros se
    decorrele bien plus vite qu'un spectre GUE de meme taille.
    C'est la saturation de Berry, mesuree ici directement dans les
    coordonnees du peigne, sans passer par la variance de comptage.

  * Si W* croit avec la decade, la longueur de saturation depend de la
    hauteur — a comparer a ln ln t.

  * Si W*_zeros ~ W*_GUE : pas de saturation detectable, les zeros se
    comportent comme un spectre GUE sur toute la plage testee.
""")
    print("="*82)
    Path(RAPPORT).write_text(json.dumps(rapport, indent=2))
    print(f"\n  Rapport : {RAPPORT.resolve()}")

if __name__ == "__main__":
    main()
