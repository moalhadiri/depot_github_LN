"""
Figures et tableaux de l'article L/N à partir de adaptatif/resultats/*.json.
Écrit dans adaptatif/article/figures/ et adaptatif/article/tableaux/.

  python adaptatif/code/figures_LN.py
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

RACINE = Path(__file__).resolve().parents[2]
RES = RACINE / "adaptatif" / "resultats"
FIG = RACINE / "adaptatif" / "article" / "figures"
TAB = RACINE / "adaptatif" / "article" / "tableaux"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# Les textes accentués sont écrits en mode mathématique (\acute{e}), car la
# police cmr10 de matplotlib n'a pas de caractères accentués.
# Style des figures : celui de Mitra et Pop (CAMWA 77, 2019), produit par
# MATLAB : cadre complet, graduations vers l'intérieur, police Computer
# Modern, légende encadrée, couleurs MATLAB, courbes avec marqueurs, échelle
# log10 portée par l'axe (« log10(...) ») et titres en mode mathématique.
STYLE = {
    "LN": dict(c="#A2142F", m="+", ls="-", nom="L/N"),
    "MSN": dict(c="#4DBEEE", m="o", ls="-", nom="MS/N"),
    "N": dict(c="#000000", m="d", ls="-", nom="N"),
    "L1": dict(c="#77AC30", m="^", ls="-.", nom=r"L$_1$"),
    "L2": dict(c="#EDB120", m="v", ls=":", nom=r"L$_2$"),
    "Ladapt": dict(c="#D95319", m="s", ls="--", nom="adaptive L"),
}
ORDRE = ["LN", "MSN", "N", "L1", "L2", "Ladapt"]
ENCRE, ENCRE2, GRILLE = "#000000", "#000000", "#d9d9d9"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": True, "font.size": 11, "axes.labelsize": 12,
    "legend.fontsize": 9, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "axes.titlesize": 12, "axes.linewidth": 0.8, "axes.edgecolor": "black",
    "axes.spines.top": True, "axes.spines.right": True, "axes.grid": False,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
    "ytick.right": True, "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    "xtick.minor.visible": False, "ytick.minor.visible": False,
    "lines.linewidth": 1.5, "lines.markersize": 6, "lines.markeredgewidth": 1.2,
    "legend.frameon": True, "legend.fancybox": False, "legend.framealpha": 1.0,
    "legend.edgecolor": "black", "legend.borderpad": 0.35, "legend.handlelength": 2.4,
    "legend.labelspacing": 0.25, "patch.linewidth": 0.8, "pdf.fonttype": 42,
    "axes.formatter.use_locale": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def trace(ax, x, y, m, **kw):
    st = STYLE[m]
    return ax.plot(x, y, color=st["c"], marker=st["m"], ls=st["ls"],
                   mfc=st["c"] if st["m"] in "ds^v" else "none", **kw)


def historiques(ax, series, zoom=True):
    """Courbes log10(eta_lin) sur toute la plage d'itérations (axes adaptés
    aux données). Les courbes longues (schémas L) gardent ~25 marqueurs ;
    si elles sont beaucoup plus longues que les autres, un encart agrandit
    les premières itérations, où convergent Newton, L/N et MS/N."""
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    nmax = max(len(i) for _, i, _ in series)
    for m, i, v in series:
        n = len(i); me = max(1, -(-n // 20))
        trace(ax, i, v, m, markevery=sorted(set(range(0, n, me)) | {n - 1}))
    courts = [len(i) for _, i, _ in series if len(i) < 0.25 * nmax]
    ax.set_xlim(0, nmax * 1.03 + 1)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=6))
    vmin = min(min(v) for _, _, v in series); vmax = max(max(v) for _, _, v in series)
    bas = min(vmin, -7)
    if zoom and courts and nmax > 30:
        ax.set_ylim(bas - 0.55 * (vmax - bas), vmax + 0.5)   # place pour l'encart
    else:
        ax.set_ylim(bas - 0.5, vmax + 0.5)
    if zoom and courts and nmax > 30:
        kz = max(courts) + 2
        axi = inset_axes(ax, width="45%", height="33%", loc="lower right", borderpad=0.9)
        for m, i, v in series:
            ii = [a for a in i if a <= kz]; vv = list(v[:len(ii)])
            if ii:
                trace(axi, ii, vv, m, ms=3.5, lw=1.0)
        axi.axhline(-7, color="k", ls=":", lw=0.8)
        axi.set_xlim(0.5, kz + 0.5)
        axi.set_ylim(min(vmin, -7) - 0.5, vmax + 0.5)
        axi.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=4))
        axi.tick_params(labelsize=7)
    return ax


def charger(nom):
    """<nom>.json (portable) et <nom>__*.json (tâches du cluster)."""
    R = []
    for f in [RES / f"{nom}.json"] + sorted(RES.glob(f"{nom}__*.json")):
        if f.exists():
            R += json.loads(f.read_text())
    return R


def virgule(x, nd=2):
    return f"{x:.{nd}f}".replace(".", "{,}")


ECHEC = "failure"


def legende(ax, methodes, loc="best", echec=None, externe=False):
    h = [plt.Line2D([], [], color=STYLE[m]["c"], marker=STYLE[m]["m"], ls=STYLE[m]["ls"],
                    mfc=STYLE[m]["c"] if STYLE[m]["m"] in "ds^v" else "none")
         for m in methodes]
    noms = [STYLE[m]["nom"] for m in methodes]
    if echec:
        h.append(plt.Line2D([], [], color="k", marker="x", ls="none", mew=1.5)); noms.append(echec)
    if externe:   # sous les deux panneaux, sur une ligne
        ax.figure.legend(h, noms, loc="upper center", ncol=len(noms), bbox_to_anchor=(0.5, 0.0),
                         handlelength=2.0, columnspacing=1.2)
    else:
        ax.legend(h, noms, loc=loc)


def marge_y(ax, bas=0.3, haut=0.2):
    """Agrandit l'axe vertical pour laisser la place aux annotations."""
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0 - bas, y1 + haut)


def annoter(ax, x, rr, m):
    """Écrit le nombre d'itérations (itérations L / itérations N) à côté des points des
    stratégies adaptatives (L/N au-dessus, MS/N et P/N au-dessous)."""
    return  # annotations removed (overlapping labels; values are in the tables)
    if m not in ("LN", "MSN", "PN"):
        return
    dy = 9 if m == "LN" else -10
    n = len(rr)
    for k, (xi, r) in enumerate(zip(x, rr)):
        if not r["succes"]:
            continue
        ha, dx = ("left", -3) if k == 0 else (("right", 3) if k == n - 1 else ("center", 0))
        ax.annotate(f"{r['iterations']} ({r.get('nL', 0)}/{r.get('nN', 0)})",
                    (xi, np.log10(r["iterations"])), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, va="center", fontsize=7, color=STYLE[m]["c"],
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85),
                    zorder=5)


# ----------------------------------------------------------------------
def _titre_tau(R):
    t = sorted({r["tau"] for r in R})
    return rf"$\tau = {t[0]:g}$" if len(t) == 1 else ""


def fig_maillage(nom_json, sortie, cle_h="h"):
    """(gauche) log10(itérations) et (droite) log10(temps) en fonction de 1/h."""
    R = [r for r in charger(nom_json) if r.get("variante", "article") == "article"]
    if not R:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.1))
    meth = [m for m in ORDRE if any(r["methode"] == m for r in R)]
    echec = False
    for m in meth:
        rr = sorted([r for r in R if r["methode"] == m], key=lambda r: -r["info"][cle_h])
        x = np.array([1 / r["info"][cle_h] for r in rr])
        it = np.array([np.log10(r["iterations"]) if r["succes"] else np.nan for r in rr])
        tt = np.array([np.log10(max(r["temps_s"], 1e-2)) if r["succes"] else np.nan for r in rr])
        trace(a1, x, it, m)
        annoter(a1, x, rr, m)
        trace(a2, x, tt, m)
        for xi, r in zip(x, rr):          # échecs : croix au plafond d'itérations
            if not r["succes"]:
                echec = True
                a1.plot([xi], [np.log10(r["iterations"])], marker="x", color=STYLE[m]["c"],
                        ms=7, mew=1.5, ls="none")
    a1.set_xlabel(r"$1/h$"); a2.set_xlabel(r"$1/h$")
    a1.set_ylabel(r"$\log_{10}(\mathrm{number\ of\ iterations})$")
    a2.set_ylabel(r"$\log_{10}(\mathrm{computing\ time\ (s)})$")
    titre = _titre_tau(R)
    a1.set_title(titre); a2.set_title(titre)
    xs = sorted({1 / r["info"][cle_h] for r in R})
    for a in (a1, a2):
        a.set_xscale("log", base=2)
        a.set_xticks(xs)
        a.set_xticklabels([f"{v:g}" for v in xs])
        a.minorticks_off()
    marge_y(a1)
    legende(a1, meth, echec=ECHEC if echec else None, externe=True)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG / sortie)
    plt.close(fig)


def fig_tau(nom_json, sortie):
    """(gauche) log10(itérations) et (droite) log10(temps) en fonction de log10(tau)."""
    R = [r for r in charger(nom_json) if r.get("variante", "article") == "article"]
    if not R:
        return
    meth = [m for m in ORDRE if any(r["methode"] == m for r in R)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.1))
    for m in meth:
        rr = sorted([r for r in R if r["methode"] == m], key=lambda r: r["tau"])
        x = np.log10([r["tau"] for r in rr])
        it = np.array([np.log10(r["iterations"]) if r["succes"] else np.nan for r in rr])
        tt = np.array([np.log10(max(r["temps_s"], 1e-2)) if r["succes"] else np.nan for r in rr])
        trace(a1, x, it, m)
        annoter(a1, x, rr, m)
        trace(a2, x, tt, m)
        for xi, r in zip(x, rr):
            if not r["succes"]:
                a1.plot([xi], [np.log10(r["iterations"])], marker="x", color=STYLE[m]["c"],
                        ms=7, mew=1.5, ls="none")
    hs = sorted({round(1 / r["info"]["h"]) for r in R})
    for a in (a1, a2):
        a.set_xlabel(r"$\log_{10}(\tau)$")
        a.set_title(rf"$h = 1/{hs[0]}$" if len(hs) == 1 else "")
    a1.set_ylabel(r"$\log_{10}(\mathrm{number\ of\ iterations})$")
    a2.set_ylabel(r"$\log_{10}(\mathrm{computing\ time\ (s)})$")
    legende(a1, meth, echec=ECHEC if any(not r["succes"] for r in R) else None, externe=True)
    marge_y(a1)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG / sortie)
    plt.close(fig)


def fig_bascule(nom_json, sortie, h=None):
    """(gauche) log10 des rapports de basculement ; (droite) indices d'efficacité."""
    R = [r for r in charger(nom_json) if r["methode"] in ("LN", "MSN") and r["succes"]
         and r.get("variante", "article") == "article"]
    if not R:
        return
    if h is None:
        h = min(r["info"]["h"] for r in R)
    _ieff = any("Ieff" in x and x["schema"] == "N" for r in R if abs(r["info"]["h"] - h) < 1e-12
                for x in r["pas"][0]["hist"])
    if _ieff:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.1))
    else:
        fig, a1 = plt.subplots(1, 1, figsize=(3.8, 3.1)); a2 = None
    meth = []
    tau = None
    for m in ("LN", "MSN"):
        rr = [r for r in R if r["methode"] == m and abs(r["info"]["h"] - h) < 1e-12]
        if not rr:
            continue
        meth.append(m); tau = rr[0]["tau"]
        hist = rr[0]["pas"][0]["hist"]
        st = STYLE[m]
        pts = [(x["i"], np.log10(x["ratio"]), x["schema"]) for x in hist
               if "ratio" in x and np.isfinite(x["ratio"]) and x["ratio"] > 0]
        if pts:
            i, v, sch = zip(*pts)
            a1.plot(i, v, color=st["c"], ls=st["ls"], lw=1.1)
            for ii, vv, ss in pts:        # plein : après un pas L ; creux : après N
                a1.plot([ii], [vv], ls="none", marker=st["m"], color=st["c"],
                        mfc=st["c"] if ss == "L" else "white", mew=1.1)
        ie = [(x["i"], x["Ieff"]) for x in hist if "Ieff" in x and x["schema"] == "N"]
        if ie and a2 is not None:
            i, v = zip(*ie)
            trace(a2, i, v, m)
    a1.axhline(np.log10(1.5), color="k", ls="--", lw=1)
    a1.text(0.98, np.log10(1.5), r"$C_{\mathrm{tol}}$", transform=a1.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=10)
    a1.set_xlabel(r"$\mathrm{number\ of\ iterations}$")
    a1.set_ylabel(r"$\log_{10}(\eta^i_{X\to N}/\eta^i_{\mathrm{lin}})$")
    titre = rf"$h = 1/{round(1 / h)},\ \tau = {tau:g}$" if tau else ""
    a1.set_title(titre)
    axes = (a1,) if a2 is None else (a1, a2)
    if a2 is not None:
        a2.axhline(1, color="k", lw=0.8, ls=":")
        a2.set_xlabel(r"$\mathrm{number\ of\ iterations}$"); a2.set_ylabel(r"$I^i_{\mathrm{eff}}$")
        a2.set_title(titre); legende(a2, meth)
    for a in axes:
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    legende(a1, meth, loc="best")
    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG / sortie)
    plt.close(fig)


def fig_pas(nom_json, sortie, h=None):
    """log10(itérations par pas de temps) en fonction du temps."""
    R = [r for r in charger(nom_json) if r.get("variante", "article") == "article"
         and not r.get("flux_equilibre")]
    if not R:
        return
    if h is None:
        h = min(r["info"]["h"] for r in R)
    R = [r for r in R if abs(r["info"]["h"] - h) < 1e-12]
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    meth = [m for m in ORDRE if any(r["methode"] == m for r in R)]
    for m in meth:
        r = [r for r in R if r["methode"] == m][0]
        t = [p["n"] * r["tau"] for p in r["pas"]]
        it = [np.log10(p["iterations"]) for p in r["pas"]]
        trace(ax, t, it, m)
    ax.set_xlabel(r"temps $t$")
    ax.set_ylabel(r"$\log_{10}(\mathrm{it\acute{e}rations\ par\ pas})$")
    ax.set_title(rf"$\tau = {R[0]['tau']:g}$")
    legende(ax, meth)
    fig.tight_layout()
    fig.savefig(FIG / sortie)
    plt.close(fig)


def fig_Ladapt(sortie):
    R = [r for r in charger("Ladapt") if r["methode"] == "Ladapt"]
    if not R:
        return
    r = R[0]
    hist = r["pas"][0]["hist"]
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    pts = [(x["i"], np.log10(x["ratio"])) for x in hist
           if "ratio" in x and np.isfinite(x["ratio"]) and x["ratio"] > 0]
    i, v = zip(*pts)
    trace(ax, i, v, "Ladapt", ms=3)
    ax.axhline(0, color="k", ls="--", lw=1)
    ax.set_xlabel(r"$\mathrm{number\ of\ iterations}$")
    ax.set_ylabel(r"$\log_{10}(\eta^i_{L\to L}/\eta^i_{\mathrm{lin}})$")
    ax.set_title(rf"$h = 1/{round(1 / r['info']['h'])},\ \tau = {r['tau']:g}$")
    fig.tight_layout()
    fig.savefig(FIG / sortie)
    plt.close(fig)


def fig_historique(nom_json, sortie, h=None, pas=0, xmax=None):
    """Comme Mitra et Pop (Fig. 2, 5) : log10(eta_lin) en fonction du numéro
    d'itération, au pas de temps `pas`, une courbe par méthode."""
    R = [r for r in charger(nom_json) if r.get("variante", "article") == "article"
         and not r.get("flux_equilibre")]
    if not R:
        return
    if h is None:
        h = min(r["info"]["h"] for r in R)
    R = [r for r in R if abs(r["info"]["h"] - h) < 1e-12]
    fig, ax = plt.subplots(figsize=(4.4, 3.5))
    meth = [m for m in ORDRE if any(r["methode"] == m for r in R)]
    series = []
    for m in meth:
        r = [r for r in R if r["methode"] == m][0]
        if len(r["pas"]) <= pas:
            continue
        hist = r["pas"][pas]["hist"]
        pts = [(x["i"], np.log10(x["eta_lin"])) for x in hist
               if "eta_lin" in x and np.isfinite(x["eta_lin"]) and x["eta_lin"] > 0]
        if pts:
            i, v = zip(*pts)
            series.append((m, list(i), list(v)))
    ax.axhline(np.log10(1e-7), color="k", ls=":", lw=0.9)
    historiques(ax, series)
    ax.set_xlabel(r"$\mathrm{number\ of\ iterations}$")
    ax.set_ylabel(r"$\log_{10}(\eta^i_{\mathrm{lin}})$")
    hh = f"1/{round(1 / h)}" if h < 1 else f"{h:g}"
    ax.set_title(rf"$t = {(pas + 1) * R[0]['tau']:g},\ \tau = {R[0]['tau']:g},\ h = {hh}$")
    legende(ax, meth, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / sortie)
    plt.close(fig)


# ----------------------------------------------------------------------
def cellule(r):
    if r is None:
        return "---"
    if not r["succes"]:
        return r"\'echec" if r["methode"] == "N" else rf"$>{r['iterations']}$"
    s = f"{r['iterations']}"
    if r["methode"] in ("LN", "MSN"):
        s += f" ({r['nL']}/{r['nN']})"
    return s


def tab_verif():
    R = charger("verif")
    if not R:
        return
    ns = sorted({r["info"]["n_part"] for r in R})
    stokke = {10: ("5 (1/4)", "5", "24", "33"), 20: ("5 (1/4)", "5", "24", "34"),
              30: ("6 (1/5)", "7", "25", "35"), 40: ("8 (1/7)", "8", "25", "35"),
              50: ("8 (2/6)", "échec", "25", "35"), 60: ("9 (2/7)", "échec", "26", "35"),
              70: ("10 (3/7)", "échec", "26", "35"), 80: ("11 (3/8)", "échec", "26", "36")}
    lignes = []
    for n in ns:
        get = lambda m: next((r for r in R if r["info"]["n_part"] == n and r["methode"] == m), None)
        s = stokke.get(n, ("",) * 4)
        lignes.append(rf"$\sqrt2/{n}$ & {cellule(get('LN'))} & {cellule(get('N'))} & "
                      rf"{cellule(get('L1'))} & {cellule(get('L2'))} & "
                      rf"{s[0]} & {s[1]} & {s[2]} & {s[3]}\\")
    (TAB / "ln_verif_richards.tex").write_text("\n".join(lignes) + "\n")


def tab_pas(nom_json, sortie):
    R = [r for r in charger(nom_json) if r.get("variante", "article") == "article"]
    if not R:
        return
    lignes = []
    for h in sorted({r["info"]["h"] for r in R}, reverse=True):
        for m in ORDRE:
            rr = [r for r in R if r["methode"] == m and r["info"]["h"] == h]
            if not rr:
                continue
            r = rr[0]
            nom = STYLE[m]["nom"]
            if r["succes"]:
                moy = virgule(r["iterations"] / r["n_pas"], 1)
                tot = cellule(r)
                tps = virgule(r["temps_s"], 1)
            else:
                moy, tot, tps = r"\'echec", f"(pas {len(r['pas'])})", "---"
            lignes.append(rf"{virgule(h, 2) if nom_json == 'test3' else h} & {nom} & {moy} & {tot} & {tps}\\")
    (TAB / sortie).write_text("\n".join(lignes) + "\n")


def tab_flux():
    R = charger("test4") + charger("test4_flux")
    R = [r for r in R if r["methode"] in ("LN", "N", "L1", "L2", "MSN")]
    if not R:
        return
    lignes = []
    for m in ORDRE:
        for fe in (False, True):
            rr = [r for r in R if r["methode"] == m and bool(r.get("flux_equilibre")) == fe]
            if not rr:
                continue
            r = rr[0]
            nom = STYLE[m]["nom"] + (r" avec $\boldsymbol\sigma$" if fe else "")
            lignes.append(rf"{nom} & {cellule(r)} & "
                          rf"{virgule(r['temps_s'], 1) if r['succes'] else '---'}\\")
    (TAB / "ln_test4.tex").write_text("\n".join(lignes) + "\n")


def tab_msn():
    """L/N, MS/N et N sur les quatre tests, au maillage le plus fin calculé."""
    choix = []
    for nom in ("test1", "test2", "test3", "test4"):
        R = [r for r in charger(nom) if r.get("variante", "article") == "article"
             and not r.get("flux_equilibre")]
        if not R:
            choix.append(({}, None)); continue
        h = min(r["info"]["h"] for r in R)
        choix.append(({r["methode"]: r for r in R if r["info"]["h"] == h}, h))
    lignes = []
    for m in ("LN", "MSN", "N"):
        cells = [cellule(d.get(m)) for d, _ in choix]
        lignes.append(STYLE[m]["nom"] + " & " + " & ".join(cells) + r"\\")
    (TAB / "ln_msn.tex").write_text("\n".join(lignes) + "\n")


if __name__ == "__main__":
    fig_maillage("test1", "ln_test1_maillage.pdf")
    fig_tau("test1_tau", "ln_test1_tau.pdf")
    fig_bascule("test1", "ln_test1_bascule.pdf")
    fig_maillage("test2", "ln_test2_maillage.pdf")
    fig_bascule("test2", "ln_test2_bascule.pdf")
    print(sorted(p.name for p in FIG.glob("*.pdf")))
