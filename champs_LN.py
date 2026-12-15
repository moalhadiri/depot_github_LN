"""
Champs 3D de l'article L/N : charge de pression psi et teneur en eau
Theta(psi), à l'instant final de chaque test, sur une coupe
verticale. Les solutions sont calculées par la méthode de Newton (ou par
MS/N si Newton échoue), avec le code de l'article.

  python champs_LN.py
"""
import sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE))
from adaptatif.code.hybride import Probleme, Solveur, resoudre_pas
from adaptatif.code import cas_LN as C
from src.models.e import e as e_modele
from src.physique.physical_parallele import laws

SORTIE = RACINE / "adaptatif" / "article" / "figures"
SORTIE.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": True, "font.size": 10, "axes.labelsize": 11,
    "axes.titlesize": 11, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
    "ytick.right": True, "axes.linewidth": 0.8, "pdf.fonttype": 42, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def resoudre(cas, methodes=("N", "MSN")):
    """Solution à chaque pas de temps (liste), avec la première méthode qui converge."""
    for m in methodes:
        pb = Probleme(cas.mh, cas.lois, Solveur())
        u, hist_u, ok = cas.u0.copy(), [], True
        t0 = time.perf_counter()
        for n in range(1, cas.n_pas + 1):
            tn = n * cas.tau
            u0 = pb.nouveau_pas(u, cas.ub(tn), cas.bf(tn), cas.tau)
            u, _, ok = resoudre_pas(pb, u0, m, L=cas.L1, M=1.0, tol=1e-7,
                                    iter_max=60 if m == "N" else 2000, L_max=cas.L2)
            if not ok:
                break
            hist_u.append(u.copy())
        print(f"  {cas.nom}: méthode {m} {'ok' if ok else 'ECHEC'} "
              f"({time.perf_counter() - t0:.1f} s)", flush=True)
        if ok:
            return hist_u, m
    raise RuntimeError(cas.nom)


def indice_vides(cas, u):
    if cas.nom == "test3":
        return laws(np.minimum(u, 0.0))["g1"] - 1.0
    return e_modele(u, 3.0)


def coupe(p, valeurs, axe, val):
    """Noeuds du plan {axe = val} et triangulation de Delaunay du plan."""
    k = np.isclose(p[:, axe], val, atol=1e-9 * max(1.0, abs(val) + 1))
    autres = [a for a in range(3) if a != axe]
    X, Z = p[k, autres[0]], p[k, 2]
    return mtri.Triangulation(X, Z), [v[k] for v in valeurs]


def figure(cas, u, axe, val, titre_t, nom, unite=""):
    p = cas.mh.p
    th = cas.lois.theta(u)
    tri, (cu, cth) = coupe(p, [u, th], axe, val)
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3))
    lab_x = r"$x$" + unite
    for ax, c, t in zip(axs, (cu, cth),
                        (r"$\psi$" + titre_t, r"$\Theta(\psi)$" + titre_t)):
        cf = ax.tripcolor(tri, c, shading="gouraud", cmap="viridis", rasterized=True)
        cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=8, direction="in")
        cb.formatter = matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:.2f}$")
        cb.locator = matplotlib.ticker.MaxNLocator(7); cb.update_ticks()
        ax.set_aspect("equal")
        ax.set_xlim(tri.x.min(), tri.x.max()); ax.set_ylim(tri.y.min(), tri.y.max())
        ax.set_xlabel(lab_x); ax.set_ylabel(r"$z$" + unite)
        ax.set_title(t)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(SORTIE / nom)
    plt.close(fig)
    print("   ->", nom, f"psi in [{u.min():.3g}, {u.max():.3g}]")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 17
    print("test 1"); cas = C.test1(n)
    U, _ = resoudre(cas)
    figure(cas, U[-1], 1, 0.5, r"$\ \ (t = \tau = 0.01,\ y = 1/2)$", "ln_test1_champs.pdf")
    print("test 2"); cas = C.test2(n)
    U, _ = resoudre(cas)
    figure(cas, U[-1], 1, 0.5, r"$\ \ (t = \tau = 0.01,\ y = 1/2)$", "ln_test2_champs.pdf")
    print("test 3"); cas = C.test3(12.5)
    U, _ = resoudre(cas)
    figure(cas, U[-1], 1, 0.0, r"$\ \ (t = 1000,\ y = 0)$", "ln_test3_champs.pdf",
           unite=r"$\ \mathrm{(cm)}$")
    print("test 4"); cas = C.test4(17)
    U, _ = resoudre(cas)
    figure(cas, U[-1], 1, 0.5, r"$\ \ (t = 2,\ y = 1/2)$", "ln_test4_champs.pdf")
