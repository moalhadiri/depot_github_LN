"""Compare les deux campagnes 3D : GMRES + ILU (article) contre PETSc parallèle.

    python cluster_solveurs/comparer_solveurs.py        (depuis la racine du dépôt)

Lit adaptatif/resultats/ilu_*__*.json et petsc_*__*.json ; écrit dans figures_solveurs/ :
  comparaison.csv, comparaison.txt   cas par cas : itérations (total, L, N), convergence,
                                     écart sur psi_min / psi_max, temps total, temps des
                                     résolutions linéaires, replis LU
  fig_temps_solveur.png              temps des résolutions linéaires selon le nombre de noeuds
  fig_temps_total.png                temps total selon le nombre de noeuds
"""
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(RACINE, "adaptatif", "resultats")
OUT = os.path.join(RACINE, "figures_solveurs")
os.makedirs(OUT, exist_ok=True)


def charger(prefixe):
    R = {}
    for f in sorted(glob.glob(os.path.join(RES, f"{prefixe}_*.json"))):
        serie = os.path.basename(f)[len(prefixe) + 1:].split("__")[0].replace(".json", "")
        donnees = json.load(open(f))
        if not isinstance(donnees, list) or not donnees or "info" not in donnees[0]:
            continue            # solutions manufacturées / Braudeau : voir plus bas
        for r in donnees:
            k = (serie, r["cas"], r["methode"], json.dumps(r["info"], sort_keys=True), r["tau"],
                 r.get("variante"), r.get("flux_equilibre"))
            R[k] = r
    return R


A, B = charger("ilu"), charger("petsc")
lignes = []
for k in sorted(set(A) | set(B), key=lambda k: (k[0], k[1], k[3], k[4], k[2])):
    a, b = A.get(k), B.get(k)
    info = json.loads(k[3])
    l = dict(serie=k[0], cas=k[1], methode=k[2] + (" (flux)" if k[6] else ""),
             maillage=" ".join(f"{u}={v}" for u, v in info.items()), tau=k[4],
             noeuds=(a or b)["N"])
    for nom, r in (("ilu", a), ("petsc", b)):
        if r is None:
            l.update({f"it_{nom}": "en cours", f"conv_{nom}": "", f"temps_{nom}": "", f"solve_{nom}": "",
                      f"lu_{nom}": ""})
            continue
        st = r.get("solveur_stats", {})
        l.update({f"it_{nom}": f"{r['iterations']} ({r['nL']}/{r['nN']})", f"conv_{nom}": r["succes"],
                  f"temps_{nom}": round(r["temps_s"], 1), f"solve_{nom}": round(r["t_solve"], 1),
                  f"lu_{nom}": st.get("repli_LU", "")})
    if a and b:
        l["memes_iterations"] = (a["iterations"], a["nL"], a["nN"], a["succes"]) == \
                                (b["iterations"], b["nL"], b["nN"], b["succes"])
        l["ecart_psi"] = float(max(abs(a["psi_min"] - b["psi_min"]), abs(a["psi_max"] - b["psi_max"]))
                               / max(abs(a["psi_min"]), abs(a["psi_max"]), 1e-30))
        l["gain_solve"] = round(a["t_solve"] / b["t_solve"], 2) if b["t_solve"] > 0 else ""
        l["gain_total"] = round(a["temps_s"] / b["temps_s"], 2) if b["temps_s"] > 0 else ""
        l["nproc_petsc"] = b.get("solveur_stats", {}).get("nproc", "")
    lignes.append(l)

cles = ["serie", "cas", "methode", "maillage", "tau", "noeuds", "it_ilu", "it_petsc", "conv_ilu", "conv_petsc",
        "memes_iterations", "ecart_psi", "temps_ilu", "temps_petsc", "gain_total", "solve_ilu", "solve_petsc",
        "gain_solve", "lu_ilu", "lu_petsc", "nproc_petsc"]
with open(os.path.join(OUT, "comparaison.csv"), "w", newline="", encoding="utf8") as fo:
    w = csv.DictWriter(fo, fieldnames=cles, delimiter=";", extrasaction="ignore")
    w.writeheader()
    for l in lignes:
        w.writerow({c: l.get(c, "") for c in cles})

com = [l for l in lignes if "memes_iterations" in l]
conv = [l for l in com if l["conv_ilu"] and l["conv_petsc"]]
txt = [f"Calculs : ilu {len(A)}, petsc {len(B)}, comparés {len(com)} (convergés dans les deux : {len(conv)})",
       f"Mêmes itérations (total, L, N, convergence) : {sum(l['memes_iterations'] for l in com)} / {len(com)}"]
if conv:
    txt += [f"Écart relatif max sur psi_min/psi_max (cas convergés) : {max(l['ecart_psi'] for l in conv):.2e}",
            f"Gain médian résolutions linéaires (ilu / petsc) : {np.median([l['gain_solve'] for l in conv if l['gain_solve'] != '']):.2f}",
            f"Gain médian temps total : {np.median([l['gain_total'] for l in conv if l['gain_total'] != '']):.2f}"]
txt += ["", "Cas dont les itérations diffèrent :"]
txt += [f"  {l['serie']} {l['cas']} {l['methode']} {l['maillage']} tau={l['tau']} : ilu {l['it_ilu']} conv={l['conv_ilu']}, "
        f"petsc {l['it_petsc']} conv={l['conv_petsc']}" for l in com if not l["memes_iterations"]] or ["  aucun"]
open(os.path.join(OUT, "comparaison.txt"), "w", encoding="utf8").write("\n".join(txt) + "\n")
print("\n".join(txt))

for cle_t, nom, titre in (("solve", "fig_temps_solveur.png", "Résolutions linéaires"),
                          ("temps", "fig_temps_total.png", "Temps total")):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    par_m = defaultdict(list)
    for l in conv:
        par_m[l["methode"]].append(l)
    for m, L in sorted(par_m.items()):
        x = [l["noeuds"] for l in L]
        ax.scatter(x, [l[f"{cle_t}_ilu"] for l in L], marker="o", label=f"{m} - GMRES+ILU")
        ax.scatter(x, [l[f"{cle_t}_petsc"] for l in L], marker="^", label=f"{m} - PETSc ({L[0].get('nproc_petsc')} proc.)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("nombre de noeuds")
    ax.set_ylabel("temps [s]")
    ax.set_title(titre + " (cas convergés dans les deux variantes)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, nom), dpi=200)
    plt.close(fig)
print("Écrit dans", OUT)


# ---------------------------------------------------------------- solutions manufacturées, Braudeau
def charger_autres(prefixe):
    R = {}
    for f in sorted(glob.glob(os.path.join(RES, f"{prefixe}_*.json"))):
        nom = os.path.basename(f)[len(prefixe) + 1:].replace(".json", "")
        d = json.load(open(f))
        if isinstance(d, list) and d and isinstance(d[0], dict) and "info" not in d[0]:
            R[nom] = d
    return R


Ai, Bi = charger_autres("ilu"), charger_autres("petsc")
lig = []
for nom in sorted(set(Ai) & set(Bi)):
    for k, (x, y) in enumerate(zip(Ai[nom], Bi[nom])):
        it_x, it_y = x.get("iterations"), y.get("iterations")
        lig.append(f"{nom:28s} {str(x.get('methode', '')):6s} n={str(x.get('n', x.get('h', ''))):6s} "
                   f"ilu it={it_x} conv={x.get('succes')}  petsc it={it_y} conv={y.get('succes')}  "
                   f"{'identique' if (it_x, x.get('succes')) == (it_y, y.get('succes')) else 'DIFFERENT'}")
if lig:
    open(os.path.join(OUT, "comparaison_validation.txt"), "w", encoding="utf8").write("\n".join(lig) + "\n")
    print(f"Solutions manufacturées / Braudeau : {sum('identique' in l for l in lig)} / {len(lig)} identiques "
          f"(détail : figures_solveurs/comparaison_validation.txt)")
