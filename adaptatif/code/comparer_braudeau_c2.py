"""Test 3 avec la courbe de Braudeau d'origine (C^1) et régularisée C^2 :
itérations de N, L/N, MS/N et écart entre les solutions finales.
  python adaptatif/code/comparer_braudeau_c2.py --h 12.5 6.25
"""
import sys, json, argparse
from pathlib import Path
import numpy as np
RACINE = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(RACINE))
from adaptatif.code import cas_LN as C
from adaptatif.code.braudeau_c2 import LoisBraudeauC2, LoisBraudeauCoherentes
from adaptatif.code.hybride import Probleme, Solveur, resoudre_pas


class LoisC2(C.LoisBraudeauLN):
    def __init__(self, d):
        self._l = LoisBraudeauC2(); self._l.d = d


class LoisCoh(C.LoisBraudeauLN):
    """Lois cohérentes C^2 : e, S_e et K régularisés, Theta' exact."""
    def __init__(self):
        self._l = LoisBraudeauCoherentes()

    def dtheta(self, u):
        return self._l.dtheta(u)

    def d2theta(self, u):
        return self._l.d2theta(u)


def run(h, lois_cls, m, M=1e-5):
    orig = C.LoisBraudeauLN
    C.LoisBraudeauLN = lois_cls
    try:
        cas = C.test3(h)
    finally:
        C.LoisBraudeauLN = orig
    pb = Probleme(cas.mh, cas.lois, Solveur()); u = cas.u0.copy(); its = []
    meth = {"N": "N", "LN": "LN", "MSN": "MSN", "L1": "L"}[m]
    for n in range(1, cas.n_pas + 1):
        u0 = pb.nouveau_pas(u, cas.ub(n * cas.tau), cas.bf(n * cas.tau), cas.tau)
        u, hist, ok = resoudre_pas(pb, u0, meth, L=cas.L1, M=M,
                                   iter_max=60 if meth == "N" else 2000, L_max=cas.L2)
        its.append((len(hist), sum(x["schema"] == "N" for x in hist), ok))
        if not ok: break
    return u, its


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--h", type=float, nargs="*", default=[12.5])
    ap.add_argument("--d", type=float, default=0.01)
    ap.add_argument("--sortie", default="braudeau_c2"); a = ap.parse_args()
    res = []
    for h in a.h:
        for m in ("N", "LN", "MSN", "L1"):
            u0, i0 = run(h, C.LoisBraudeauLN, m)
            u1, i1 = run(h, lambda: LoisC2(a.d), m)
            u2, i2 = run(h, LoisCoh, m)
            r = dict(h=h, methode=m, it_C1=sum(x[0] for x in i0), it_C2=sum(x[0] for x in i1),
                     it_coh=sum(x[0] for x in i2),
                     nN_C1=sum(x[1] for x in i0), nN_C2=sum(x[1] for x in i1),
                     nN_coh=sum(x[1] for x in i2),
                     ok_C1=all(x[2] for x in i0), ok_C2=all(x[2] for x in i1),
                     ok_coh=all(x[2] for x in i2),
                     it_par_pas_C1=[x[0] for x in i0], it_par_pas_coh=[x[0] for x in i2],
                     ecart_max=float(np.abs(u0 - u1).max()),
                     ecart_coh=float(np.abs(u0 - u2).max()), psi_amp=float(np.abs(u0).max()))
            res.append(r); print(r, flush=True)
    out = RACINE / "adaptatif" / "resultats" / f"{a.sortie}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
