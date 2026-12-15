"""Audit des discontinuités des lois utilisées par le résidu et le jacobien.

Pour chaque fonction f(psi) réellement appelée par le code (Theta, Theta',
coefficients kg1, lg2, kdg1, ldg2, g2lp et leurs dérivées), on cherche :
  * les sauts de valeur : |f(x+e) - f(x-e)| avec e -> 0 (e = 1e-7, 1e-9) ;
  * la cohérence dérivée fournie / différence finie de la fonction.
Un saut "réel" est un écart qui ne décroît pas avec e.
"""
import sys, json
from pathlib import Path
import numpy as np
RACINE = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(RACINE))
from adaptatif.code import cas_LN as C
from adaptatif.code.braudeau_c2 import LoisBraudeauC2


def fonctions(lois):
    F = {"Theta": lois.theta, "Theta'": lois.dtheta}
    for k in ("kg1", "lg2", "kdg1", "ldg2", "g2lp"):
        F[k] = (lambda u, k=k: lois.coefficients(u)[k])
        F[k + "'"] = (lambda u, k=k: lois.derivees(u)[k])
    return F


def sauts(f, x, eps):
    g = np.abs(f(x + eps) - f(x - eps))
    return g


def audit(nom, lois, a, b, points_suspects):
    F = fonctions(lois)
    x = np.linspace(a, b, 400001)
    x = x[np.abs(x) > 1e-6]
    res = {}
    for k, f in F.items():
        s7, s9 = sauts(f, x, 1e-7), sauts(f, x, 1e-9)
        echelle = max(np.nanmax(np.abs(f(x))), 1e-300)
        # saut réel : ne décroît pas d'un facteur ~100 quand e /100
        reel = (s9 > 0.3 * s7) & (s9 > 1e-9 * echelle)
        pts = x[reel]
        # point 0 traité à part
        z = abs(float(f(np.array([1e-12]))[0] - f(np.array([-1e-12]))[0]))
        ent = dict(echelle=float(echelle), sauts=[(float(p), float(s9[x == p][0]) / echelle)
                                                   for p in pts[:20]],
                   saut_en_0=z / echelle)
        res[k] = ent
    # cohérence dérivées
    coh = {}
    h = 1e-6
    for k, kd in (("Theta", "Theta'"), ("kg1", "kg1'"), ("lg2", "lg2'"), ("kdg1", "kdg1'"),
                  ("ldg2", "ldg2'"), ("g2lp", "g2lp'")):
        fd = (F[k](x + h) - F[k](x - h)) / (2 * h)
        an = F[kd](x)
        err = np.abs(fd - an) / max(np.abs(an).max(), 1e-300)
        i = int(np.argmax(err))
        coh[kd] = (float(err[i]), float(x[i]))
    res["coherence"] = coh
    print(f"\n===== {nom}  psi in [{a}, {b}]")
    for k, v in res.items():
        if k == "coherence":
            continue
        ls = v["sauts"]
        print(f"  {k:7s} saut relatif en 0 : {v['saut_en_0']:.2e} ; sauts ailleurs : "
              + (", ".join(f"psi={p:.4g} ({s:.1e})" for p, s in ls[:6]) if ls else "aucun"))
    for k, (e, p) in coh.items():
        print(f"  cohérence {k:7s} vs DF : écart relatif max {e:.1e} en psi={p:.4g}")
    return res


if __name__ == "__main__":
    R = {}
    R["tests124"] = audit("Tests 1, 2, 4 (LoisModele)", C.LoisModele(), -4.5, 1.0, [0.0])
    R["test3"] = audit("Test 3 (Braudeau, code)", C.LoisBraudeauLN(), -110.0, 10.0, [0.0])
    class L2(C.LoisBraudeauLN):
        def __init__(self):
            self._l = LoisBraudeauC2()
    R["test3_C2"] = audit("Test 3 (Braudeau régularisée C2)", L2(), -110.0, 10.0, [0.0])
    (RACINE / "adaptatif" / "resultats" / "audit_sauts.json").write_text(json.dumps(R, indent=1))


def audit_coherentes():
    from adaptatif.code.braudeau_c2 import LoisBraudeauCoherentes
    class L3(C.LoisBraudeauLN):
        def __init__(self):
            self._l = LoisBraudeauCoherentes()
        def dtheta(self, u):
            return self._l.dtheta(u)
    return audit("Test 3 (Braudeau cohérente C2)", L3(), -110.0, 10.0, [0.0])
