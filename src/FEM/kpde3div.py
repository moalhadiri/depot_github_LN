"""
Assemblage de la matrice d'advection 3D.

Traduction Python de kpde3div.m.

D_ij = intégrale_T (nu · grad(phi_j)) phi_i dx
"""

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from src.FEM.kpde3dgphi import kpde3dgphi


def kpde3div(p, t, nu1, nu2, nu3):
    """
    Assemble la matrice d'advection 3D.

    Parameters
    ----------
    p : ndarray, shape (np_nodes, 3)
        Coordonnées des noeuds.

    t : ndarray, shape (nt, 4)
        Connectivité des tétraèdres.

    nu1, nu2, nu3 :
        Composantes de la vitesse.
        Chaque composante peut être :
        - un scalaire ;
        - un vecteur de longueur nt ;
        - un vecteur de longueur np_nodes.

    Returns
    -------
    D : scipy.sparse.csr_matrix
        Matrice d'advection globale.
    """

    p = np.asarray(p, dtype=float)
    t = np.asarray(t, dtype=int)

    np_nodes = p.shape[0]
    nt = t.shape[0]

    # =========================================================
    # 1. Coefficients constants par élément
    # =========================================================

    def coefficient_element(nu, name):

        nu = np.asarray(nu, dtype=float).reshape(-1)

        # Scalaire
        if nu.size == 1:
            return np.full(nt, nu[0], dtype=float)

        # Coefficient défini par élément
        if nu.size == nt:
            return nu

        # Coefficient défini aux noeuds :
        # moyenne des valeurs aux 4 sommets du tétraèdre
        if nu.size == np_nodes:
            return (
                nu[t[:, 0]]
                + nu[t[:, 1]]
                + nu[t[:, 2]]
                + nu[t[:, 3]]
            ) / 4.0

        raise ValueError(
            f"{name} doit être un scalaire ou un vecteur "
            f"de longueur np={np_nodes} ou nt={nt}."
        )

    c1 = coefficient_element(nu1, "nu1")
    c2 = coefficient_element(nu2, "nu2")
    c3 = coefficient_element(nu3, "nu3")

    # =========================================================
    # 2. Volumes et gradients des fonctions de forme
    # =========================================================

    vol, g1, g2, g3, g4, _ = kpde3dgphi(p, t)

    g = [g1, g2, g3, g4]

    # =========================================================
    # 3. Facteur de pondération
    # MATLAB : coef = vol / 20
    # =========================================================

    coef = vol / 20.0

    # =========================================================
    # 4. Assemblage
    # =========================================================

    D = csr_matrix((np_nodes, np_nodes), dtype=float)

    for i in range(4):
        for j in range(4):

            # MATLAB :
            # vdotgrad = c1.*g{j}(:,1)
            #          + c2.*g{j}(:,2)
            #          + c3.*g{j}(:,3)

            vdotgrad = (
                c1 * g[j][:, 0]
                + c2 * g[j][:, 1]
                + c3 * g[j][:, 2]
            )

            # MATLAB :
            # if i == j
            #     weight = vol / 10;
            # else
            #     weight = vol / 20;
            # end

            if i == j:
                weight = vol / 10.0
            else:
                weight = coef

            valeurs = weight * vdotgrad

            Dij = coo_matrix(
                (
                    valeurs,
                    (t[:, i], t[:, j]),
                ),
                shape=(np_nodes, np_nodes),
            ).tocsr()

            D = D + Dij

    return D.tocsr()