"""
Diagnostics complémentaires :
  1. bilan de masse global discret à chaque pas de temps ;
  2. conditionnement des matrices du schéma L et du jacobien de Newton
     (estimation de kappa_1 par onenormest, comme condest de MATLAB) ;
  3. itérations GMRES par résolution, valeurs de C_N rencontrées.

Bilan : en prenant v = 1 = sum_j phi_j, le terme de diffusion disparaît et
   sum_j R(psi^n; phi_j) = <Theta^n - Theta^{n-1}, 1> + tau( |K| S_K + bord - f ).
Les résidus aux noeuds de Dirichlet donnent le flux de bord consistant ; le
défaut de bilan est donc e_M = |sum_{j in I} R(psi^n; phi_j)|, que l'on
rapporte à la variation de masse |<Theta^n - Theta^{n-1}, 1>|.

  python adaptatif/code/diagnostics_LN.py
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import splu, onenormest, LinearOperator

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE))
from adaptatif.code.hybride import Probleme, Solveur, resoudre_pas, poids_L
from adaptatif.code import cas_LN as C


def condest(A):
    A = A.tocsc()
    lu = splu(A)
    n = A.shape[0]
    Ainv = LinearOperator((n, n), matvec=lu.solve, rmatvec=lambda x: lu.solve(x, trans="T"),
                          matmat=lambda X: lu.solve(X), dtype=float)
    return float(onenormest(A) * onenormest(Ainv))


def bilan(pb, u):
    mh = pb.mh
    R = pb.residu(u)
    thq_n = mh.vect_quad(C_q(pb.lois.theta, mh.aux_points(u)))
    thq_p = mh.vect_quad(C_q(pb.lois.theta, mh.aux_points(pb.up)))
    dM = float(thq_n.sum() - thq_p.sum())
    eI = float(abs(R[mh.I].sum()))
    fD = float(R[mh.D].sum())
    st = pb.etat(u)
    tS = float(pb.tau * mh.nodal_P0(st["S"]).sum())
    tB = float(pb.tau * (mh.w * st["c"]["lg2"]).sum())
    tF = float(pb.tau * pb.b_f.sum())
    return dict(dM=dM, eI=eI, fluxD=fD, tauS=tS, tauB=tB, tauF=tF, Rinf=float(np.abs(R[mh.I]).max()),
                rel=eI / max(abs(dM), 1e-300))


def C_q(f, xq):
    return np.asarray(f(xq.ravel()), float).reshape(xq.shape)


def matrices(pb, u, L):
    I = pb.mh.I
    AL = (pb.W_L(np.full(pb.mh.N, L)) + pb.tau * pb.rigidite(u)).tocsr()[I][:, I]
    J = pb.jacobien(u).tocsr()[I][:, I]
    return AL, J


def lancer(cas, nom_m, M=1.0, cond=False):
    spec = dict(LN=("LN", cas.L1), N=("N", cas.L1), L1=("L", cas.L1), L2=("L", cas.L2),
                MSN=("MSN", cas.L1))[nom_m]
    pb = Probleme(cas.mh, cas.lois, Solveur())
    u = cas.u0.copy()
    out = dict(cas=cas.nom, methode=nom_m, info=cas.info, N=int(cas.mh.N), tau=cas.tau,
               pas=[], CN=[], ok=True)
    t0 = time.perf_counter()
    for n in range(1, cas.n_pas + 1):
        u0 = pb.nouveau_pas(u, cas.ub(n * cas.tau), cas.bf(n * cas.tau), cas.tau)
        if cond and n == 1:
            AL1, J0 = matrices(pb, u0, cas.L1)
            AL2, _ = matrices(pb, u0, cas.L2)
            out["cond0"] = dict(L1=condest(AL1), L2=condest(AL2), N=condest(J0))
        u, hist, ok = resoudre_pas(pb, u0, spec[0], L=spec[1], M=M,
                                   iter_max=2000 if spec[0] != "N" else 60, L_max=cas.L2)
        out["CN"] += [h["CN"] for h in hist if h.get("CN") is not None]
        b = bilan(pb, u)
        b.update(n=n, it=len(hist))
        out["pas"].append(b)
        if not ok:
            out["ok"] = False
            break
    if cond:
        AL1, J = matrices(pb, u, cas.L1)
        AL2, _ = matrices(pb, u, cas.L2)
        out["cond"] = dict(L1=condest(AL1), L2=condest(AL2), N=condest(J))
    out["temps"] = time.perf_counter() - t0
    out["gmres_par_solve"] = pb.solve.it_gmres / max(pb.solve.n_solve, 1)
    out["repli_lu"] = pb.solve.n_repli_lu
    out["n_solve"] = pb.solve.n_solve
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="*", default=[5, 9, 17])
    ap.add_argument("--tests", nargs="*", default=["test1", "test2", "test4", "test3"])
    ap.add_argument("--methodes", nargs="*", default=["N", "L2", "LN", "MSN"])
    ap.add_argument("--sortie", default="diagnostics")
    a = ap.parse_args()
    res = []
    f = RACINE / "adaptatif" / "resultats" / f"{a.sortie}.json"
    for tst in a.tests:
        tailles = [12.5] if tst == "test3" else a.n
        for n in tailles:
            cas = getattr(C, tst)(n)
            for m in a.methodes:
                M = 1e-5 if tst == "test3" else 1.0
                r = lancer(cas, m, M=M, cond=(m == "N"))
                res.append(r)
                rel = max(p["rel"] for p in r["pas"])
                print(f"{tst} n={n} {m:4s} ok={r['ok']} N={r['N']} max rel bilan={rel:.2e} "
                      f"gmres/solve={r['gmres_par_solve']:.1f} cond={r.get('cond')} "
                      f"{r['temps']:.1f}s", flush=True)
                f.write_text(json.dumps(res, indent=1, default=float))
