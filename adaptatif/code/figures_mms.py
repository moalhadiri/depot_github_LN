"""
Figures de la validation par solution manufacturée (style Mitra et Pop 2019,
Fig. 1) et tableau des erreurs, à partir de adaptatif/resultats/mms_*.json.

  python adaptatif/code/figures_mms.py
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RACINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RACINE))
import adaptatif.code.figures_LN as F          # même style que les autres figures

RES = RACINE / "adaptatif" / "resultats"
FIG = RACINE / "adaptatif" / "article" / "figures"
TAB = RACINE / "adaptatif" / "article" / "tableaux"
FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
NOMS = {"N": "N", "LN": "LN", "MSN": "MSN", "L1": "L1", "L2": "L2"}


def charger(motif):
    R = []
    for f in sorted(RES.glob(motif)):
        R += json.loads(f.read_text())
    return R


def fig_solution_et_linearisation(n_sol=17, tau_lin=0.01, n_lin=17):
    """(gauche) solution exacte et numérique sur le plan y = 1/2 ;
    (droite) log10 eta_lin au dernier pas de temps pour chaque méthode."""
    fsol = sorted(RES.glob(f"mms_err*_n{n_sol}_solution.npz"))
    R = [r for r in charger("mms_lin*.json")
         if abs(r["h"] - 1 / (n_lin - 1)) < 1e-12 and abs(r["tau"] - tau_lin) < 1e-12 and "hist" in r]
    if not fsol and not R:
        return
    fig = plt.figure(figsize=(7.6, 3.3))
    if fsol:
        d = np.load(fsol[0]); p, u, ex = d["p"], d["u"], d["ex"]
        k = np.isclose(p[:, 1], 0.5)
        x, z = p[k, 0], p[k, 2]
        ax = fig.add_subplot(1, 2, 1, projection="3d")
        xs, zs = np.unique(x), np.unique(z)
        X, Z = np.meshgrid(xs, zs)
        E = 1 - (1 + 0.5**2) * (1 + X**2 + 0.25 + Z**2)
        ax.plot_surface(X, Z, E, cmap="viridis", alpha=0.85, linewidth=0, antialiased=True)
        ax.plot(x, z, u[k], "o", ms=2.2, mfc="white", mec="k", mew=0.5, ls="none")
        ax.set_xlabel(r"$x$", labelpad=-2); ax.set_ylabel(r"$z$", labelpad=-2)
        ax.set_zlabel(r"$\psi$", labelpad=-2)
        ax.tick_params(labelsize=7, pad=-2)
        ax.view_init(elev=22, azim=-125)
        for axe in (ax.xaxis, ax.yaxis, ax.zaxis):      # pas de panneaux gris ni de grille
            axe.pane.fill = False
            axe.pane.set_edgecolor("0.6")
        ax.grid(False)
        ax.set_title(r"$t = 0.5,\ y = 1/2$")
        ax.plot([], [], "-", lw=4, color=plt.cm.viridis(0.6), label=r"$\mathrm{exacte}$")
        ax.plot([], [], "o", mfc="white", mec="k", ms=4, label=r"$\mathrm{num\acute{e}rique}$")
        ax.legend(loc="upper left", fontsize=8, frameon=True, edgecolor="k", fancybox=False)
    if R:
        ax = fig.add_subplot(1, 2, 2)
        series = []
        for m in ["MSN", "LN", "N", "L1", "L2"]:
            rr = [r for r in R if r["methode"] == m]
            if not rr:
                continue
            h = rr[0]["hist"]
            series.append((NOMS[m], [x["i"] for x in h], [np.log10(x["eta_lin"]) for x in h]))
        ax.axhline(-7, color="k", ls=":", lw=0.8)
        F.historiques(ax, series)   # axes adaptés aux données, encart sur Newton
        ax.set_xlabel(r"$\mathrm{nombre\ d'it\acute{e}rations}$")
        ax.set_ylabel(r"$\log_{10}(\eta^i_{\mathrm{lin}})$")
        ax.set_title(rf"$t = 0.5,\ \tau = {tau_lin:g},\ h = 1/{n_lin - 1}$")
        F.legende(ax, [m for m in ["MSN", "LN", "N", "L1", "L2"]
                       if any(r["methode"] == m for r in R)], loc="upper right")
    fig.tight_layout(w_pad=2.5)
    fig.savefig(FIG / "ln_mms.pdf")
    plt.close(fig)


def fig_ordre():
    R = sorted([r for r in charger("mms_err*.json") if r["succes"]], key=lambda r: -r["h"])
    if len(R) < 2:
        return
    h = np.array([r["h"] for r in R]); e2 = np.array([r["L2"] for r in R])
    ei = np.array([r["Linf_rel"] for r in R])
    fig, ax = plt.subplots(figsize=(4.0, 3.2))
    ax.plot(np.log10(h), np.log10(e2), color="#0072BD", marker="o", mfc="none", label=r"$\|\psi_h - \psi\|_{L^2}$")
    ax.plot(np.log10(h), np.log10(ei), color="#D95319", marker="s", ls="--", mfc="none",
            label=r"$\|\psi_h - \psi\|_{L^\infty}/\|\psi\|_{L^\infty}$")
    x0, y0 = np.log10(h[-1]), np.log10(min(e2[-1], ei[-1])) - 0.15
    ax.plot([x0, x0 + 0.2, x0 + 0.2, x0], [y0, y0, y0 + 0.4, y0], "k-", lw=0.8)
    ax.text(x0 + 0.22, y0 + 0.2, r"$2$", ha="left", va="center", fontsize=9)
    ax.text(x0 + 0.1, y0 - 0.03, r"$1$", ha="center", va="top", fontsize=9)
    ax.set_xlabel(r"$\log_{10}(h)$"); ax.set_ylabel(r"$\log_{10}(\mathrm{erreur})$")
    ax.set_title(r"$t = 0.5$")
    ax.legend(loc="lower right", fontsize=8, frameon=True, edgecolor="k", fancybox=False)
    fig.tight_layout(); fig.savefig(FIG / "ln_mms_ordre.pdf"); plt.close(fig)
    lignes = []
    for k, r in enumerate(R):
        o = "---" if k == 0 else f"{np.log(R[k-1]['L2'] / r['L2']) / np.log(R[k-1]['h'] / r['h']):.2f}".replace(".", "{,}")
        lignes.append(rf"$1/{round(1 / r['h'])}$ & \num{{{r['tau']:.2e}}} & \num{{{r['L2']:.2e}}} & {o} & "
                      rf"\num{{{r['Linf_rel']:.2e}}} & \num{{{r['iterations'] / r['n_pas']:.1f}}}\\")
    (TAB / "ln_mms.tex").write_text("\n".join(lignes) + "\n")


def fig_temps():
    """Convergence en temps à h fixé : erreur par rapport à la solution de
    référence (même maillage, tau_ref) et par rapport à la solution exacte."""
    R = [r for r in charger("mms_temps*.json") if r["succes"] and not r.get("reference")]
    if not R:
        return
    fig, ax = plt.subplots(figsize=(4.0, 3.2))
    cols = ["#0072BD", "#D95319", "#77AC30"]
    lignes = []
    for k, h in enumerate(sorted({r["h"] for r in R}, reverse=True)):
        rr = sorted([r for r in R if r["h"] == h], key=lambda r: -r["tau"])
        t = np.array([r["tau"] for r in rr]); e = np.array([r["L2_ref"] for r in rr])
        ax.plot(np.log10(t), np.log10(e), color=cols[k % 3], marker="o", mfc="none",
                label=rf"$h = 1/{round(1 / h)}$")
        for j, r in enumerate(rr):
            o = "---" if j == 0 else f"{np.log(rr[j-1]['L2_ref'] / r['L2_ref']) / np.log(rr[j-1]['tau'] / r['tau']):.2f}".replace(".", "{,}")
            lignes.append(rf"$1/{round(1 / h)}$ & \num{{{r['tau']:.4g}}} & \num{{{r['L2_ref']:.2e}}} & {o} & "
                          rf"\num{{{r['L2']:.2e}}}\\")
        lignes.append(r"\midrule")
    x0 = np.log10(min(r["tau"] for r in R)); y0 = np.log10(min(r["L2_ref"] for r in R)) - 0.2
    ax.plot([x0, x0 + 0.4, x0 + 0.4, x0], [y0, y0, y0 + 0.4, y0], "k-", lw=0.8)
    ax.text(x0 + 0.43, y0 + 0.2, r"$1$", ha="left", va="center", fontsize=9)
    ax.set_xlabel(r"$\log_{10}(\tau)$")
    ax.set_ylabel(r"$\log_{10}\|\psi_{h,\tau} - \psi_{h,\tau_{\mathrm{ref}}}\|_{L^2}$")
    ax.set_title(r"$t = 0.5$")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True, edgecolor="k", fancybox=False)
    fig.tight_layout(); fig.savefig(FIG / "ln_mms_temps.pdf"); plt.close(fig)
    (TAB / "ln_mms_temps.tex").write_text("\n".join(lignes[:-1]) + "\n")


if __name__ == "__main__":
    fig_solution_et_linearisation()
    fig_ordre()
    fig_temps()
    print(sorted(p.name for p in FIG.glob("ln_mms*.pdf")))
