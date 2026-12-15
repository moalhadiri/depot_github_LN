"""
Validation numérique de la théorie (Section 4 de article_LN.tex), en 3D :
  1. jacobien exact (différences finies du résidu) ;
  2. Lemme 4.1 (représentation exacte du résidu) ;
  3. Théorème 4.6 : pour chaque itéré psi^i (obtenu par L ou par N), on
     calcule les deux itérés suivants possibles (L et N) et l'on vérifie
     |||psi~ - psi^i|||_{Y,psi^i} <= eta^i_{X->Y} pour les quatre couples,
     avec et sans flux équilibré.
Sortie : adaptatif/resultats/validation.json
"""
import json, sys, time
from pathlib import Path
import numpy as np

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE))
from adaptatif.code.hybride import Probleme, Solveur
from adaptatif.code import cas_LN as C


def valider(cas, n_iter=8, eps=0.0):
    pb = Probleme(cas.mh, cas.lois, Solveur())
    mh, lo = cas.mh, cas.lois
    u = pb.nouveau_pas(cas.u0, cas.ub(cas.tau), cas.bf(cas.tau), cas.tau)
    I = mh.I
    rng = np.random.default_rng(1)
    # 1. jacobien
    w = np.zeros(mh.N); w[I] = rng.standard_normal(I.size)
    e = 1e-6
    fd = (pb.residu(u + e * w) - pb.residu(u - e * w)) / (2 * e)
    Jw = pb.jacobien(u) @ w
    err_jac = float(np.linalg.norm((fd - Jw)[I]) / np.linalg.norm(Jw[I]))
    out = dict(cas=cas.nom, N=int(mh.N), err_jacobien=err_jac, iterations=[])
    Lc = np.full(mh.N, cas.L1)
    # trajectoire : alternance L, L, N, L, N, N, ... pour couvrir X = L et N
    seq = "LLNLNNNN"[:n_iter]
    err_lemme = 0.0
    R0 = np.linalg.norm(pb.residu(u)[I])
    for i, X in enumerate(seq):
        u_prev = u.copy()
        if X == "L":
            u, d = pb.pas_L(u_prev, Lc); omX = Lc
        else:
            u, d = pb.pas_N(u_prev); omX = pb.W_N(u_prev)
        r, F = pb.residu_represente(X, u_prev, u, d, omX)
        R = pb.residu(u)
        nR = np.linalg.norm(R[I])
        if nR > 1e-12 * R0:
            err_lemme = max(err_lemme, float(np.linalg.norm((R - r - pb.tau * mh.nodal_flux(F))[I]) / nR))
        CN = pb.CN_global(u, tol=1e-6)
        rec = dict(i=i + 1, X=X, CN=CN, CN_local=pb.CN_local(u),
                   eta_lin=pb.norme(d, omX, u_prev))
        # itérés suivants possibles
        uL, dL = pb.pas_L(u, Lc)
        vrai = dict(L=pb.norme(dL, Lc, u))
        if CN < 2:
            uN, dN = pb.pas_N(u)
            vrai["N"] = pb.norme(dN, pb.W_N(u), u)
        for Y in ("L", "N"):
            if Y not in vrai:
                continue
            omY = Lc if Y == "L" else pb.W_N(u)
            for fe in (False, True):
                est = pb.estimateur(X, Y, u_prev, u, d, omX, omY, CN=CN,
                                    flux_equilibre=fe, eps=eps)
                rec[f"{X}->{Y}{'_sigma' if fe else ''}"] = dict(
                    eta=est["eta"], vrai=vrai[Y], Ieff=est["eta"] / vrai[Y],
                    n_deg=est["n_deg"])
        out["iterations"].append(rec)
        if rec["eta_lin"] < 1e-12:
            break
    out["err_lemme41"] = err_lemme
    return out


if __name__ == "__main__":
    res = []
    for cas in [C.verif_richards(20), C.test1(9), C.test2(9), C.test4(9, tau=0.1)]:
        t0 = time.perf_counter()
        o = valider(cas)
        o["temps_s"] = time.perf_counter() - t0
        res.append(o)
        print(f"\n== {o['cas']}  N={o['N']}  jacobien {o['err_jacobien']:.1e}  "
              f"lemme 4.1 {o['err_lemme41']:.1e}")
        for r in o["iterations"]:
            s = f" i={r['i']} {r['X']} CN={r['CN']:.3f} (loc {r['CN_local']:.2f}) eta_lin={r['eta_lin']:.2e} |"
            for k in ("L->L", "L->N", "N->N", "N->L", "L->N_sigma", "N->N_sigma"):
                k2 = k.replace("L->", r["X"] + "->") if False else k
                if k in r:
                    s += f" {k}:{r[k]['Ieff']:.2f}"
            print(s)
    out = RACINE / "adaptatif" / "resultats"
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation.json").write_text(json.dumps(res, indent=1))
