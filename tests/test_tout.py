"""
Tests de l'ensemble du code (article L/N adaptatif, modèle déformable 3D).

Lancement, depuis la racine du dépôt :
    python -m pytest tests -v            (avec pytest)
    python tests/test_tout.py            (sans pytest)

Tous les cas sont sur de petits maillages : l'ensemble dure environ une minute.
Le test PETSc est sauté si petsc4py / mpi4py ne sont pas installés.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
os.environ.setdefault("LN_SOLVEUR", "ilu")
os.environ.setdefault("MPLBACKEND", "Agg")

from adaptatif.code import cas_LN as C                                   # noqa: E402
from adaptatif.code.hybride import Probleme, Solveur, resoudre_pas      # noqa: E402
from adaptatif.code.valider_LN import valider                           # noqa: E402

try:
    import pytest
except ImportError:                                  # exécution sans pytest
    pytest = None


def parametrer(nom, valeurs):
    """pytest.mark.parametrize, utilisable aussi sans pytest."""
    def deco(f):
        f._params = (nom, valeurs)
        return pytest.mark.parametrize(nom, valeurs)(f) if pytest else f
    return deco


def petits_cas():
    return {
        "verif": C.verif_richards(10),
        "test1": C.test1(5),
        "test2": C.test2(5),
        "test4": C.test4(5, tau=0.1, n_pas=1),
    }


# ---------------------------------------------------------------- 1. lois
@parametrer("nom", ["verif", "test1", "test4"])
def test_derivees_des_lois(nom):
    """Theta' et Theta'' des lois sont les dérivées de Theta (différences finies)."""
    lois = petits_cas()[nom].lois
    u = np.linspace(-4.0, -0.05, 400)
    e = 1e-6
    d1 = (lois.theta(u + e) - lois.theta(u - e)) / (2 * e)
    assert np.allclose(lois.dtheta(u), d1, rtol=1e-5, atol=1e-8)
    d2 = (lois.dtheta(u + e) - lois.dtheta(u - e)) / (2 * e)
    assert np.allclose(lois.d2theta(u), d2, rtol=1e-4, atol=1e-6)


def test_lois_braudeau_test3():
    """Lois de Braudeau du test 3 : Theta croissante et Theta' >= 0 sur la plage utile."""
    lois = C.LoisBraudeauLN()
    u = np.linspace(-150.0, -0.1, 2000)
    th = lois.theta(u)
    assert np.all(np.isfinite(th))
    assert np.all(np.diff(th) >= -1e-12)
    assert np.all(lois.dtheta(u) >= -1e-12)


# ------------------------------------------------------------ 2. maillage
def test_maillage_et_matrices():
    """Volume du domaine, symétrie de la masse, rigidité nulle sur les constantes."""
    cas = C.test1(5)
    mh = cas.mh
    pb = Probleme(mh, cas.lois, Solveur())
    M = pb._W(np.ones(mh.N))
    assert abs(M.sum() - 1.0) < 1e-12                  # cube unité
    assert abs(M - M.T).max() < 1e-14
    un = np.ones(mh.N)
    K = mh.rigidite(np.ones(len(mh.t)), np.ones(len(mh.t)))
    assert np.abs(K @ un).max() < 1e-12


# ------------------------------------------- 3. jacobien, lemme, théorème
@parametrer("nom", ["verif", "test1", "test2", "test4"])
def test_theorie(nom):
    """Jacobien exact, représentation du résidu (lemme) et bornes garanties (théorème)."""
    o = valider(petits_cas()[nom], n_iter=4)
    tol_jac = 1e-3 if nom == "test2" else 1e-8         # test 2 : Theta'' non dérivable en 0
    assert o["err_jacobien"] < tol_jac, o["err_jacobien"]
    assert o["err_lemme41"] < 1e-8, o["err_lemme41"]
    for r in o["iterations"]:
        for k, v in r.items():
            if isinstance(v, dict) and v["vrai"] > 1e-12:
                assert v["Ieff"] >= 1.0 - 1e-6, (r["i"], k, v["Ieff"])


# ------------------------------------------------------------ 4. méthodes
@parametrer("methode", ["LN", "N", "L", "MSN", "P", "PN"])
def test_methodes_convergent(methode):
    """Chaque méthode converge sur un pas de temps du test 1 (h = 1/4)."""
    cas = C.test1(5)
    pb = Probleme(cas.mh, cas.lois, Solveur())
    u0 = pb.nouveau_pas(cas.u0, cas.ub(cas.tau), cas.bf(cas.tau), cas.tau)
    u, hist, ok = resoudre_pas(pb, u0, methode, L=cas.L1, M=1.0, tol=1e-7,
                               iter_max=2000 if methode != "N" else 60, L_max=cas.L2)
    assert ok and len(hist) > 0
    assert hist[-1]["eta_lin"] < 1e-7
    assert np.all(np.isfinite(u))


def test_memes_solutions():
    """N, L/N et L1 donnent la même solution (à la tolérance d'arrêt près)."""
    cas = C.test1(5)
    sol = {}
    for m in ("N", "LN", "L"):
        pb = Probleme(cas.mh, cas.lois, Solveur())
        u0 = pb.nouveau_pas(cas.u0, cas.ub(cas.tau), cas.bf(cas.tau), cas.tau)
        sol[m], _, ok = resoudre_pas(pb, u0, m, L=cas.L1, M=1.0, tol=1e-9,
                                     iter_max=3000, L_max=cas.L2)
        assert ok
    assert np.abs(sol["N"] - sol["LN"]).max() < 1e-5
    assert np.abs(sol["N"] - sol["L"]).max() < 1e-5


def test_lanceur_ecrit_json(tmp_path=None):
    """lancer_LN.simuler : sortie complète et cohérente (test 4, deux pas)."""
    from adaptatif.code.lancer_LN import simuler
    r = simuler(C.test4(5, tau=0.1, n_pas=2), "LN")
    assert r["succes"] and r["n_pas"] == 2
    assert r["iterations"] == r["nL"] + r["nN"]
    json.dumps(r, default=float)


def test_cas3_braudeau():
    """Test 3 (Braudeau, bassin d'infiltration) : un pas, maillage grossier."""
    cas = C.test3(h=25.0, n_pas=1)
    pb = Probleme(cas.mh, cas.lois, Solveur())
    u0 = pb.nouveau_pas(cas.u0, cas.ub(cas.tau), cas.bf(cas.tau), cas.tau)
    u, hist, ok = resoudre_pas(pb, u0, "N", L=cas.L1, M=1e-5, tol=1e-7,
                               iter_max=60, L_max=cas.L2)
    assert ok and np.all(np.isfinite(u))


# ------------------------------------------- 5. solution manufacturée
def test_solution_manufacturee():
    """L'erreur L2 diminue quand on raffine (h = 1/4 -> 1/8, tau = h^2)."""
    from adaptatif.code import validation_LN as V
    err = []
    for nx in (5, 9):
        h = 1.0 / (nx - 1)
        cas = V.cas_mms(nx, h * h)
        r, _ = V.simuler(cas, "N")
        assert r["succes"]
        err.append(r["L2"])
    assert err[1] < 0.75 * err[0], err


# ----------------------------------------------------------- 6. PETSc
def test_petsc_identique_a_ilu():
    """PETSc (4 processus MPI) fait les mêmes itérations que GMRES/ILU."""
    try:
        import petsc4py  # noqa: F401
        import mpi4py    # noqa: F401
    except ImportError:
        if pytest:
            pytest.skip("petsc4py / mpi4py non installés")
        return "saute"
    code = (
        "import sys,json; sys.path.insert(0,%r);"
        "from adaptatif.code.lancer_LN import simuler; from adaptatif.code import cas_LN as C;"
        "r=simuler(C.test1(5),'LN'); print('RES',json.dumps([r['iterations'],r['psi_min']]))"
    ) % str(RACINE)
    env = dict(os.environ, LN_SOLVEUR="petsc")
    out = subprocess.run(["mpiexec", "-n", "2", sys.executable, "-c", code, "--solveur", "petsc"],
                         capture_output=True, text=True, env=env, timeout=600)
    ligne = [x for x in out.stdout.splitlines() if x.startswith("RES")]
    assert ligne, out.stderr[-2000:]
    it_p, pmin_p = json.loads(ligne[0][3:])
    from adaptatif.code.lancer_LN import simuler
    r = simuler(C.test1(5), "LN")
    assert it_p == r["iterations"]
    assert abs(pmin_p - r["psi_min"]) < 1e-6


# ------------------------------------------- 7. scripts importables
def test_scripts_importables():
    """Les scripts de figures, de champs et de comparaison se chargent sans erreur."""
    import importlib
    for mod in ("adaptatif.code.figures_LN", "adaptatif.code.figures_mms",
                "adaptatif.code.braudeau_c2", "adaptatif.code.diagnostics_LN"):
        importlib.import_module(mod)


# ----------------------------------------------- exécution sans pytest
if __name__ == "__main__":
    import inspect
    import time
    tests = [(n, f) for n, f in sorted(globals().items(), key=lambda x: inspect.getsourcelines(x[1])[1]
                                       if inspect.isfunction(x[1]) else 0)
             if n.startswith("test_") and inspect.isfunction(f)]
    echecs = 0
    for nom, f in tests:
        params = getattr(f, "_params", None)
        appels = [(f"{nom}[{v}]", (v,)) for v in params[1]] if params else [(nom, ())]
        for etiquette, args in appels:
            t0 = time.perf_counter()
            try:
                res = f(*args)
                etat = "SAUTÉ" if res == "saute" else "OK"
            except (Exception, getattr(pytest, "skip", None) and pytest.skip.Exception or Exception) as exc:  # noqa: BLE001
                if type(exc).__name__ == "Skipped":
                    etat = "SAUTÉ"
                else:
                    etat, echecs = f"ÉCHEC : {exc!r}", echecs + 1
            print(f"{etiquette:45s} {etat}  ({time.perf_counter() - t0:.1f} s)")
    print("\nTous les tests sont passés." if echecs == 0 else f"\n{echecs} test(s) en échec.")
    sys.exit(1 if echecs else 0)
