"""Solveur linéaire parallèle (MPI + PETSc) pour le code 3D de l'article L/N.

Remplace seulement hybride.Solveur (GMRES + ILU, repli LU) : même appel
x = solveur(A, b, sdp=..., x0=...). Tout le reste du code est inchangé
(résidu, jacobien, schémas L/N, estimateurs, C_N, critères d'arrêt).

Lancement :  mpiexec -n P python adaptatif/code/lancer_LN.py ... --solveur petsc
  - le rang 0 exécute le code de l'article ;
  - les rangs 1..P-1 attendent (sans consommer de CPU) et participent à chaque
    résolution : la matrice est découpée par blocs de lignes, PETSc résout en
    parallèle, la solution est rassemblée sur le rang 0.

Choix, pour chaque système :
  - sdp=True  (pas L, systèmes de l'estimateur : matrices symétriques définies
    positives)                     -> gradient conjugué (CG)
  - sdp=False (pas de Newton)      -> GMRES (redémarrage 200, préconditionné à droite)
  - sdp=None                       -> CG si la matrice est symétrique, GMRES sinon
  - préconditionneur : multigrille algébrique hypre BoomerAMG (repli : Jacobi par
    blocs + ILU(0)) ;
  - arrêt : vrai résidu relatif <= 1e-12 (comme hybride.Solveur) ;
  - repli sur une LU creuse (rang 0) si PETSc ne converge pas (comme hybride.Solveur).
Options PETSc sans toucher au code :  PETSC_OPTIONS="-pc_type gamg"  ou  PAR_PC=bjacobi
"""
import atexit
import os
import sys
import time as chrono

import numpy as np

try:
    from mpi4py import MPI
    import petsc4py
    petsc4py.init(sys.argv[:1])
    from petsc4py import PETSc
except ImportError as _e:  # message clair si l'installation n'est pas faite
    raise ImportError("mpi4py / petsc4py absents : installer petsc4py et mpi4py (voir requirements.txt)") from _e

COMM = MPI.COMM_WORLD
RANG, TAILLE = COMM.Get_rank(), COMM.Get_size()
_TAG_CMD, _TAG_DATA = 11, 12


def _a_hypre():
    try:
        pc = PETSc.PC().create(comm=PETSc.COMM_SELF)
        pc.setType("hypre")
        pc.destroy()
        return True
    except PETSc.Error:
        return False


PC_CHOISI = os.environ.get("PAR_PC") or ("hypre" if _a_hypre() else "bjacobi")


def _bornes(n):
    """Découpage des lignes en TAILLE blocs contigus (comme np.array_split)."""
    q, r = divmod(n, TAILLE)
    tailles = [q + (1 if k < r else 0) for k in range(TAILLE)]
    return np.concatenate([[0], np.cumsum(tailles)]).astype(np.int64)


_KSP = {}   # solveurs PETSc réutilisés : une création par (type, taille), pas une par système


def _ksp(type_ksp, n, nloc, rtol, max_it):
    """KSP + préconditionneur créés UNE fois et réutilisés.
    (Recréer un PC hypre à chaque système consomme un communicateur MPI qui n'est pas
    rendu : au-delà d'environ 1000 systèmes, MPICH s'arrête « Too many communicators ».)"""
    cle = (type_ksp, n, nloc)
    if cle in _KSP:
        return _KSP[cle]
    for k in [k for k in _KSP if k[0] == type_ksp]:      # taille différente : on libère l'ancien
        _KSP.pop(k).destroy()
    ksp = PETSc.KSP().create(comm=PETSc.COMM_WORLD)
    ksp.setType(type_ksp)
    pc = ksp.getPC()
    if PC_CHOISI == "hypre":
        pc.setType("hypre")
        pc.setHYPREType("boomeramg")
    elif PC_CHOISI == "gamg":
        pc.setType("gamg")
    else:
        pc.setType("bjacobi")
    if type_ksp == "gmres":
        ksp.setGMRESRestart(200)
        ksp.setPCSide(PETSc.PC.Side.RIGHT)          # norme suivie = vrai résidu
    else:
        ksp.setNormType(PETSc.KSP.NormType.UNPRECONDITIONED)
    ksp.setTolerances(rtol=rtol, atol=1e-300, max_it=max_it)
    ksp.setFromOptions()
    _KSP[cle] = ksp
    return ksp


def _resoudre_local(indptr, indices, data, b_loc, n, type_ksp, rtol, max_it):
    """Partie exécutée par TOUS les rangs : matrice et vecteur distribués, KSP PETSc."""
    nloc = len(b_loc)
    it_type = PETSc.IntType
    A = PETSc.Mat().createAIJ(size=((nloc, n), (nloc, n)),
                              csr=(indptr.astype(it_type), indices.astype(it_type),
                                   data.astype(PETSc.ScalarType)), comm=PETSc.COMM_WORLD)
    A.assemble()
    b = PETSc.Vec().createMPI((nloc, n), comm=PETSc.COMM_WORLD)
    b.setArray(b_loc)
    x = b.duplicate()
    x.set(0.0)
    ksp = _ksp(type_ksp, n, nloc, rtol, max_it)
    ksp.setOperators(A)
    pc = ksp.getPC()
    if pc.getType() == "bjacobi":
        ksp.setUp()
        for sous in pc.getBJacobiSubKSP():
            sous.setType("preonly")
            sous.getPC().setType("ilu")
    ksp.solve(b, x)
    raison, nit = ksp.getConvergedReason(), ksp.getIterationNumber()
    x_loc = x.getArray().copy()
    for o in (x, b, A):
        o.destroy()
    return x_loc, raison, nit


def _serveur():
    """Rangs > 0 : attendre les ordres du rang 0 sans attente active."""
    while True:
        req = COMM.irecv(source=0, tag=_TAG_CMD)
        while True:
            fini, cmd = req.test()
            if fini:
                break
            chrono.sleep(0.0005)
        if cmd[0] == "stop":
            for k in list(_KSP):
                _KSP.pop(k).destroy()
            return
        _, n, type_ksp, rtol, max_it = cmd
        indptr, indices, data, b_loc = COMM.recv(source=0, tag=_TAG_DATA)
        x_loc, _, _ = _resoudre_local(indptr, indices, data, b_loc, n, type_ksp, rtol, max_it)
        COMM.gather(x_loc, root=0)


class SolveurParallele:
    """Même interface que hybride.Solveur : x = solveur(A, b)."""

    def __init__(self, rtol=1e-12, max_it=4000):
        self.rtol, self.max_it = rtol, max_it
        self.n_solve, self.t_solve, self.n_repli_lu, self.it_gmres = 0, 0.0, 0, 0
        self.n_cg, self.n_gmres, self.it_cg = 0, 0, 0
        self.nproc, self.pc = TAILLE, PC_CHOISI

    def __call__(self, A, b, sdp=None, x0=None):
        t0 = chrono.perf_counter()
        A = A.tocsr()
        A.sum_duplicates()
        A.sort_indices()
        b = np.asarray(b, dtype=float).ravel()
        n = A.shape[0]
        if sdp is None:
            amax = abs(A).max() if A.nnz else 0.0
            D = A - A.T
            sdp = (D.nnz == 0) or (abs(D).max() <= 1e-13 * amax)
        type_ksp = "cg" if sdp else "gmres"
        bornes = _bornes(n)
        for r in range(1, TAILLE):
            COMM.send(("solve", n, type_ksp, self.rtol, self.max_it), dest=r, tag=_TAG_CMD)
        for r in range(1, TAILLE):
            i0, i1 = bornes[r], bornes[r + 1]
            p = A.indptr[i0:i1 + 1]
            COMM.send((p - p[0], A.indices[p[0]:p[-1]], A.data[p[0]:p[-1]], b[i0:i1]),
                      dest=r, tag=_TAG_DATA)
        p = A.indptr[0:bornes[1] + 1]
        x_loc, raison, nit = _resoudre_local(p - p[0], A.indices[p[0]:p[-1]], A.data[p[0]:p[-1]],
                                             b[0:bornes[1]], n, type_ksp, self.rtol, self.max_it)
        x = np.concatenate(COMM.gather(x_loc, root=0))
        if type_ksp == "cg":
            self.n_cg += 1
            self.it_cg += nit
        else:
            self.n_gmres += 1
            self.it_gmres += nit
        if raison <= 0 or not np.all(np.isfinite(x)):
            from scipy.sparse.linalg import splu
            self.n_repli_lu += 1
            x = splu(A.tocsc()).solve(b)
        self.n_solve += 1
        self.t_solve += chrono.perf_counter() - t0
        return x

    def stats(self):
        return dict(n=self.n_solve, repli_LU=self.n_repli_lu, n_cg=self.n_cg, it_cg=self.it_cg,
                    n_gmres=self.n_gmres, it_gmres=self.it_gmres, temps=self.t_solve,
                    nproc=self.nproc, preconditionneur=self.pc)


def _arreter():
    for r in range(1, TAILLE):          # d'abord prévenir les autres rangs (destruction collective)
        COMM.send(("stop",), dest=r, tag=_TAG_CMD)
    for k in list(_KSP):
        _KSP.pop(k).destroy()


_DEMARRE = False


def demarrer():
    """À appeler tout en haut du script : les rangs > 0 deviennent serveurs puis quittent."""
    global _DEMARRE
    if _DEMARRE:
        return SolveurParallele()
    _DEMARRE = True
    if RANG != 0:
        _serveur()
        sys.exit(0)
    atexit.register(_arreter)
    print(f"[parallele] {TAILLE} processus MPI, préconditionneur : {PC_CHOISI}", flush=True)
    return SolveurParallele()
