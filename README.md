# Adaptive L-scheme/Newton switching for unsaturated flow in deformable porous media (3D)

Code of the article *Adaptive switching between the L-scheme and Newton's method, driven by a posteriori estimators, for an unsaturated flow model in deformable porous media* (A. Moelevou, J. Koko, S. Kane), submitted to Computers & Mathematics with Applications.

P1 finite elements in 3D, backward Euler, Braudeau deformable-soil model. Linearization: Newton (N), L-scheme (L), adaptive L/N switching, modified L-scheme (MS/N), modified Picard (P, P/N), adaptive L-scheme. Linear solvers: GMRES/ILU (default) or PETSc (BoomerAMG, MPI).

## Installation

    python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
    pip install -r requirements.txt

## Tests (about 10 s)

    python -m pytest tests -v        # or, without pytest:  python tests/test_tout.py

`tests/test_tout.py` checks, on small meshes: derivatives of the laws, mesh and matrices, exact Jacobian (finite differences), residual representation lemma, guaranteed estimators (efficiency indices >= 1), convergence of every method (LN, N, L, MS/N, P, P/N), equality of the solutions, the run script, test 3 (Braudeau), mesh convergence on the manufactured solution, PETSc = GMRES/ILU (skipped if petsc4py is missing), and that the figure scripts load.

## Reproducing the experiments

    python adaptatif/code/lancer_LN.py test1 --n 5 9 17 33 --tau 0.01      # test 1, all methods
    python adaptatif/code/lancer_LN.py verif --n 10 20 30 40               # Richards verification
    python adaptatif/code/validation_LN.py espace --n 5 9 17 --n_ref 33     # manufactured solution (space)
    python adaptatif/code/valider_LN.py                                    # checks of Section 4
    mpiexec -n 4 python adaptatif/code/lancer_LN.py test1 --n 17 --solveur petsc

Results are written to `adaptatif/resultats/*.json`; figures: `adaptatif/code/figures_LN.py`, `adaptatif/code/figures_mms.py`, `champs_LN.py`. Cluster (SLURM) scripts and the full list of runs of the article: `cluster_solveurs/` (see `cluster_solveurs/LISEZMOI.txt`).

## Layout

| Folder | Content |
|---|---|
| `src/FEM` | P1 mesh, mass, stiffness, right-hand side, errors |
| `src/models`, `src/physique` | Braudeau model laws and their derivatives |
| `solvers` | Richards verification laws, Newton/L reference solvers |
| `adaptatif/code/hybride.py` | Residual, Jacobian, schemes, estimators, C_N, switching algorithm |
| `adaptatif/code/cas_LN.py` | Tests 1–4 and verification case |
| `adaptatif/code/solveur_parallele.py` | PETSc/MPI linear solver |
| `cluster_solveurs` | SLURM job arrays and comparison GMRES/ILU vs PETSc |
| `tests` | Test of the whole code |

## License

MIT (see `LICENSE`).
