"""
Validation par solution manufacturée (comme Mitra et Pop, CAMWA 2019, Sec. 5).

Solution exacte sur Omega = (0,1)^3, T = 0,5 :
    psi(x,y,z,t) = 1 - (1 + t^2)(1 + x^2 + y^2 + z^2)     (psi <= 0)
Le second membre f est calculé pour que psi soit solution du modèle
    d_t Theta(psi) - div_p(kappa g1 grad_p psi) - d_z(ell g2 d_z psi) + S(psi) = f
avec les lois de l'article (cas_LN.LoisModele), Dirichlet = psi exacte sur tout le bord.

  erreur          : erreurs L2 et Linf à T, h = 1/(n-1), tau = h^2 (Newton)
  linearisation   : décroissance de eta_lin au dernier pas (t = T) pour
                    N, LN, MSN, L1, L2, à h et tau donnés
  temps           : convergence en temps à h fixé (Newton) : erreur par
                    rapport à la solution exacte, et par rapport à une
                    solution de référence calculée sur le même maillage
                    avec tau_ref (ce qui retire l'erreur en espace)
  espace          : convergence en espace à tau fixé (Newton) : erreur par
                    rapport à la solution exacte, et par rapport à une
                    solution de référence calculée avec le même tau sur le
                    maillage n_ref (comparée aux noeuds du maillage grossier,
                    ce qui retire l'erreur en temps)
Écrit adaptatif/resultats/<sortie>.json (et la solution .npz pour la figure).

  python adaptatif/code/validation_LN.py erreur --n 5 9 17 33 --sortie mms_err
  python adaptatif/code/validation_LN.py linearisation --n 17 --tau 0.01 --sortie mms_lin
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE))
from adaptatif.code.hybride import Maillage, Probleme, Solveur, resoudre_pas
from adaptatif.code import cas_LN as C

T_FIN = 0.5


def psi_ex(p, t):
    x, y, z = p.T
    r = 1 + x**2 + y**2 + z**2
    return 1 - (1 + t**2) * r


def derivees_ex(p, t):
    x, y, z = p.T
    r = 1 + x**2 + y**2 + z**2
    a = 1 + t**2
    dt = -2 * t * r
    gx, gy, gz = -2 * a * x, -2 * a * y, -2 * a * z
    lap_p, dzz = -4 * a * np.ones_like(x), -2 * a * np.ones_like(x)
    return dt, gx, gy, gz, lap_p, dzz


def second_membre(lois, p, t):
    """f = Theta' d_t psi - [(kg1)'|grad_p psi|^2 + kg1 lap_p psi]
           - [(lg2)'(d_z psi)^2 + lg2 d_zz psi] + S(psi), aux noeuds."""
    u = psi_ex(p, t)
    dt, gx, gy, gz, lap_p, dzz = derivees_ex(p, t)
    c, d = lois.coefficients(u), lois.derivees(u)
    gp2 = gx**2 + gy**2
    S = c["kdg1"] * gp2 + c["ldg2"] * gz**2 - c["g2lp"] * gz
    return (lois.dtheta(u) * dt
            - (d["kg1"] * gp2 + c["kg1"] * lap_p)
            - (d["lg2"] * gz**2 + c["lg2"] * dzz) + S)


def cas_mms(nx, tau):
    lois = C.LoisModele()
    p, t = C._cube(nx)
    x, y, z = p.T
    bord = (np.isclose(x, 0) | np.isclose(x, 1) | np.isclose(y, 0) | np.isclose(y, 1)
            | np.isclose(z, 0) | np.isclose(z, 1))
    mh = Maillage(p, t, bord)
    n_pas = int(round(T_FIN / tau))
    psi_min = 1 - (1 + T_FIN**2) * 4
    L2 = C.sup_dtheta(lois, psi_min, 0.0)
    return C.Cas("mms", mh, lois, psi_ex(p, 0.0),
                 lambda tt: psi_ex(p, tt)[mh.D],
                 lambda tt: mh.rhs(second_membre(lois, p, tt)),
                 tau, n_pas, L1=L2 / 2, L2=L2, info=dict(h=1 / (nx - 1)))


def erreurs(cas, u, t):
    mh = cas.mh
    e = u - psi_ex(mh.p, t)
    M = mh.M
    l2 = float(np.sqrt(e @ (M @ e)))
    ex = psi_ex(mh.p, t)
    l2_ex = float(np.sqrt(ex @ (M @ ex)))
    return dict(L2=l2, L2_rel=l2 / l2_ex, Linf_rel=float(np.abs(e).max() / np.abs(ex).max()))


def simuler(cas, methode, M=1.0, garder_hist=False, tol=1e-7):
    pb = Probleme(cas.mh, cas.lois, Solveur())
    u = cas.u0.copy()
    total, ok, t0, hist_fin = 0, True, time.perf_counter(), None
    for n in range(1, cas.n_pas + 1):
        tn = n * cas.tau
        u0 = pb.nouveau_pas(u, cas.ub(tn), cas.bf(tn), cas.tau)
        u, hist, ok = resoudre_pas(pb, u0, methode, L=cas.L1 if methode != "L2" else cas.L2,
                                   M=M, tol=tol, iter_max=60 if methode == "N" else 2000,
                                   L_max=cas.L2)
        total += len(hist)
        if not ok:
            break
        hist_fin = hist
    res = dict(methode=methode, h=cas.info["h"], tau=cas.tau, n_pas=cas.n_pas, succes=ok,
               iterations=total, temps_s=time.perf_counter() - t0)
    if ok:
        res.update(erreurs(cas, u, cas.n_pas * cas.tau))
    if garder_hist and hist_fin:
        res["hist"] = [dict(i=h["i"], schema=h["schema"], eta_lin=float(h["eta_lin"]))
                       for h in hist_fin if "eta_lin" in h]
    return res, u


METH = {"N": "N", "LN": "LN", "MSN": "MSN", "L1": "L", "L2": "L"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["erreur", "linearisation", "temps", "espace"])
    ap.add_argument("--n_ref", type=int, default=65)
    ap.add_argument("--taus", type=float, nargs="+", default=[0.1, 0.05, 0.025, 0.0125, 0.00625])
    ap.add_argument("--tau_ref", type=float, default=0.1 / 2**8)
    ap.add_argument("--n", type=int, nargs="+", default=[5, 9, 17])
    ap.add_argument("--tau", type=float, default=None, help="défaut : tau = h^2")
    ap.add_argument("--methodes", nargs="+", default=["N", "LN", "MSN", "L1", "L2"])
    ap.add_argument("--sortie", default=None)
    ap.add_argument("--tol", type=float, default=1e-7)
    a = ap.parse_args()
    out = RACINE / "adaptatif" / "resultats"; out.mkdir(parents=True, exist_ok=True)
    R = []
    if a.mode == "espace":
        tau = a.tau if a.tau else 0.01
        cas_r = cas_mms(a.n_ref, tau)
        rref, uref = simuler(cas_r, "N")
        rref.update(methode="N", reference=True); R.append(rref)
        print(f"mms espace ref n={a.n_ref:<3d} tau={tau:.3g} {'ok' if rref['succes'] else 'ECHEC'} "
              f"L2={rref.get('L2', float('nan')):.3e} {rref['temps_s']:.1f}s", flush=True)
        cle = {tuple(np.round(x * (a.n_ref - 1)).astype(int)): k for k, x in enumerate(cas_r.mh.p)}
        for n in a.n:
            cas = cas_mms(n, tau)
            r, u = simuler(cas, "N")
            if r["succes"]:
                idx = np.array([cle[tuple(np.round(x * (a.n_ref - 1)).astype(int))] for x in cas.mh.p])
                d = u - uref[idx]
                r["L2_ref"] = float(np.sqrt(d @ (cas.mh.M @ d)))
                r["Linf_ref"] = float(np.abs(d).max())
            r.update(methode="N", reference=False, n_ref=a.n_ref); R.append(r)
            print(f"mms espace     n={n:<3d} tau={tau:<8.3g} {'ok ' if r['succes'] else 'ECHEC'} "
                  f"L2_exacte={r.get('L2', float('nan')):.3e} L2_ref={r.get('L2_ref', float('nan')):.3e} "
                  f"{r['temps_s']:.1f}s", flush=True)
        (out / f"{a.sortie or 'mms_espace'}.json").write_text(json.dumps(R, indent=1))
        sys.exit(0)
    if a.mode == "temps":
        for n in a.n:
            cas = cas_mms(n, a.tau_ref)
            rref, uref = simuler(cas, "N")
            M = cas.mh.M
            print(f"mms temps ref  n={n:<3d} tau_ref={a.tau_ref:.3g} "
                  f"{'ok' if rref['succes'] else 'ECHEC'} L2={rref.get('L2', float('nan')):.3e} "
                  f"{rref['temps_s']:.1f}s", flush=True)
            rref.update(methode="N", reference=True); R.append(rref)
            for tau in a.taus:
                cas = cas_mms(n, tau)
                r, u = simuler(cas, "N")
                if r["succes"]:
                    d = u - uref
                    r["L2_ref"] = float(np.sqrt(d @ (M @ d)))
                    r["Linf_ref"] = float(np.abs(d).max())
                r.update(methode="N", reference=False); R.append(r)
                print(f"mms temps      n={n:<3d} tau={tau:<8.3g} {'ok ' if r['succes'] else 'ECHEC'} "
                      f"L2_exacte={r.get('L2', float('nan')):.3e} L2_ref={r.get('L2_ref', float('nan')):.3e} "
                      f"{r['temps_s']:.1f}s", flush=True)
        (out / f"{a.sortie or 'mms_temps'}.json").write_text(json.dumps(R, indent=1))
        sys.exit(0)
    for n in a.n:
        h = 1 / (n - 1)
        tau = a.tau if a.tau else min(h**2, 0.01)
        cas = cas_mms(n, tau)
        meths = ["N"] if a.mode == "erreur" else a.methodes
        for m in meths:
            meth = METH[m]
            if m == "L2":
                cas.L1 = cas.L2
            r, u = simuler(cas, meth, garder_hist=(a.mode == "linearisation"), tol=a.tol)
            r["methode"] = m
            r["tol"] = a.tol
            R.append(r)
            print(f"mms {a.mode:13s} n={n:<3d} tau={tau:<9.3g} {m:4s} "
                  f"{'ok ' if r['succes'] else 'ECHEC'} it={r['iterations']:5d} "
                  f"L2={r.get('L2', float('nan')):.3e} Linf_rel={r.get('Linf_rel', float('nan')):.3e} "
                  f"{r['temps_s']:.1f}s", flush=True)
            if m == "N" and r["succes"]:
                np.savez(out / f"{a.sortie or 'mms'}_n{n}_solution.npz", p=cas.mh.p, u=u,
                         ex=psi_ex(cas.mh.p, cas.n_pas * cas.tau))
            cas = cas_mms(n, tau)
    (out / f"{a.sortie or 'mms_' + a.mode}.json").write_text(json.dumps(R, indent=1))
