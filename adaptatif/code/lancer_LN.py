"""
Lance les méthodes L/N, N, L1, L2 (et MS/N, L adaptatif) sur un cas et
enregistre les historiques dans adaptatif/resultats/<nom>.json.

  python adaptatif/code/lancer_LN.py verif --n 10 20 30 40
  python adaptatif/code/lancer_LN.py test1 --n 5 9 17 33 --tau 0.01

Choix du solveur linéaire (seule différence entre les deux variantes) :
  --solveur ilu    GMRES + ILU, repli LU (hybride.Solveur, celui de l'article ; défaut)
  --solveur petsc  PETSc en parallèle MPI (adaptatif/code/solveur_parallele.py) :
                   mpiexec -n 4 python adaptatif/code/lancer_LN.py ... --solveur petsc
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE))
import os
SOLVEUR = sys.argv[sys.argv.index("--solveur") + 1] if "--solveur" in sys.argv else os.environ.get("LN_SOLVEUR", "ilu")
os.environ["LN_SOLVEUR"] = SOLVEUR
if SOLVEUR == "petsc":   # les rangs MPI > 0 deviennent serveurs de résolution et s'arrêtent là
    from adaptatif.code.solveur_parallele import demarrer, SolveurParallele
    demarrer()
from adaptatif.code.hybride import Probleme, Solveur, resoudre_pas
from adaptatif.code import cas_LN as C

METHODES = {
    "LN": dict(methode="LN", Lkey="L1"),
    "N": dict(methode="N", Lkey="L1"),
    "L1": dict(methode="L", Lkey="L1"),
    "L2": dict(methode="L", Lkey="L2"),
    "MSN": dict(methode="MSN", Lkey="L1"),
    "Ladapt": dict(methode="Ladapt", Lkey="L2"),
    "P": dict(methode="P", Lkey="L1"),
    "PN": dict(methode="PN", Lkey="L1"),
}


def simuler(cas, nom_m, tol=1e-7, iter_max=2000, solveur="iteratif", M=1.0,
            flux_equilibre=False, eps_deg=0.0, variante="article", journal=False,
            repli="meme", k_est=1):
    spec = METHODES[nom_m]
    pb = Probleme(cas.mh, cas.lois, SolveurParallele() if SOLVEUR == "petsc" else Solveur())
    L = getattr(cas, spec["Lkey"])
    u = cas.u0.copy()
    pas, total, succes = [], 0, True
    t0 = time.perf_counter()
    for n in range(1, cas.n_pas + 1):
        tn = n * cas.tau
        u0 = pb.nouveau_pas(u, cas.ub(tn), cas.bf(tn), cas.tau)
        u, hist, ok = resoudre_pas(pb, u0, spec["methode"], L=L, M=M, tol=tol,
                                   iter_max=iter_max if spec["methode"] != "N" else 60,
                                   flux_equilibre=flux_equilibre, eps_deg=eps_deg,
                                   variante=variante, journal=journal, L_max=cas.L2,
                                   repli=repli, k_est=k_est)
        nL = sum(h["schema"] == "L" for h in hist)
        nN = sum(h["schema"] == "N" for h in hist)
        pas.append(dict(n=n, iterations=len(hist), nL=nL, nN=nN, ok=ok,
                        hist=[{k: (float(v) if isinstance(v, (np.floating, float)) else v)
                               for k, v in h.items()} for h in hist]))
        total += len(hist)
        if not ok:
            succes = False
            break
    duree = time.perf_counter() - t0
    sv = pb.solve
    stats = sv.stats() if hasattr(sv, "stats") else dict(
        n=sv.n_solve, repli_LU=sv.n_repli_lu, it_gmres=sv.it_gmres, temps=sv.t_solve, nproc=1,
        preconditionneur="ilu")
    return dict(cas=cas.nom, solveur=SOLVEUR, solveur_stats=stats, methode=nom_m, info=cas.info, tau=cas.tau, N=int(cas.mh.N),
                n_pas=cas.n_pas, succes=succes, iterations=total,
                nL=sum(p["nL"] for p in pas), nN=sum(p["nN"] for p in pas),
                temps_s=duree, t_solve=pb.solve.t_solve, n_solve=pb.solve.n_solve,
                L=L, pas=pas, psi_min=float(u.min()), psi_max=float(u.max()))


def ecrire(nom, res):
    out = RACINE / "adaptatif" / "resultats"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{nom}.json"
    anciens = json.loads(f.read_text()) if f.exists() else []
    cle = lambda r: (r["cas"], r["methode"], json.dumps(r["info"], sort_keys=True), r["tau"],
                     r.get("variante"), r.get("flux_equilibre"), r.get("solveur", "ilu"))
    d = {cle(r): r for r in anciens}
    for r in res:
        d[cle(r)] = r
    f.write_text(json.dumps(list(d.values()), indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cas")
    ap.add_argument("--n", type=float, nargs="*", default=[10, 20, 30, 40])
    ap.add_argument("--tau", type=float, nargs="*", default=None)
    ap.add_argument("--methodes", nargs="*", default=["LN", "N", "L1", "L2"])
    ap.add_argument("--sortie", default=None)
    ap.add_argument("--variante", default="article")
    ap.add_argument("--flux", action="store_true")
    ap.add_argument("--journal", action="store_true")
    ap.add_argument("--M", type=float, default=1.0)
    ap.add_argument("--Mtau", type=float, default=None,
                    help="si donné, M = Mtau / tau (M tau fixé)")
    ap.add_argument("--iter_max", type=int, default=2000)
    ap.add_argument("--repli", default="meme", choices=["meme", "L"])
    ap.add_argument("--k_est", type=int, default=1)
    ap.add_argument("--n_pas", type=int, default=None, help="tests 1 et 2 : nombre de pas")
    ap.add_argument("--solveur", default=SOLVEUR, choices=["ilu", "petsc"])
    a = ap.parse_args()
    fabrique = dict(verif=C.verif_richards, test1=C.test1, test2=C.test2, test3=C.test3, test4=C.test4)[a.cas]
    res = []
    for n in a.n:
        n = n if a.cas == "test3" else int(n)
        for tau in (a.tau or [None]):
            kw = {} if tau is None else dict(tau=tau)
            if a.n_pas and a.cas in ("test1", "test2"):
                kw["n_pas"] = a.n_pas
            cas = fabrique(n, **kw)
            for m in a.methodes:
                M = a.Mtau / cas.tau if a.Mtau else a.M
                r = simuler(cas, m, M=M, variante=a.variante, flux_equilibre=a.flux,
                            journal=a.journal, iter_max=a.iter_max, repli=a.repli, k_est=a.k_est)
                r["M"] = M
                r["variante"], r["flux_equilibre"] = a.variante, a.flux
                r["repli"], r["k_est"] = a.repli, a.k_est
                res.append(r)
                print(f"{cas.nom:15s} n={n:<5g} tau={cas.tau:g} {m:6s} "
                      f"{'ok ' if r['succes'] else 'ECHEC'} it={r['iterations']:4d} "
                      f"(L {r['nL']}/N {r['nN']})  {r['temps_s']:.1f}s  [{SOLVEUR} : "
                      f"{r['t_solve']:.1f}s, {r['n_solve']} systèmes]", flush=True)
    ecrire(a.sortie or a.cas, res)
