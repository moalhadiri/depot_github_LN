"""
Calcul des erreurs L2 et H1 pour une approximation P1 3D.

Traduction Python de kpde3derr.m.
"""

import numpy as np

from src.FEM.kpde3dgphi import kpde3dgphi

from src.models.uex import uex


def kpde3derr(p, t, u, time):
    """
    Calcule les erreurs L2 et H1.

    Parameters
    ----------
    p : ndarray
        Coordonnées des noeuds, shape (np_nodes, 3).

    t : ndarray
        Connectivité des tétraèdres, shape (nt, 4).

    u : ndarray
        Solution numérique aux noeuds.

    time : float
        Temps auquel l'erreur est calculée.

    uex : callable
        Solution exacte.
        Doit retourner :
        ue, dxue, dyue, dzue

    Returns
    -------
    eL2 : float
        Erreur L2.

    eH1 : float
        Erreur H1.
    """

    p = np.asarray(p, dtype=float)
    t = np.asarray(t, dtype=int)
    u = np.asarray(u, dtype=float).reshape(-1)

    # =========================================================
    # 1. Points et poids de Gauss
    # =========================================================

    a = (1.0 + np.sqrt(5.0 / 14.0)) / 4.0
    b = 1.0 - np.sqrt(5.0 / 14.0)

    xg = np.array([
        1.0 / 4.0,
        11.0 / 14.0,
        1.0 / 14.0,
        1.0 / 14.0,
        1.0 / 14.0,
        a, a, a,
        b, b, b
    ])

    yg = np.array([
        1.0 / 4.0,
        1.0 / 14.0,
        11.0 / 14.0,
        1.0 / 14.0,
        1.0 / 14.0,
        a, b, b,
        a, a, b
    ])

    zg = np.array([
        1.0 / 4.0,
        1.0 / 14.0,
        1.0 / 14.0,
        11.0 / 14.0,
        1.0 / 14.0,
        b, a, b,
        a, b, a
    ])

    wg = np.array([
        -74.0 / 5625.0,
        343.0 / 45000.0,
        343.0 / 45000.0,
        343.0 / 45000.0,
        343.0 / 45000.0,
        56.0 / 2250.0,
        56.0 / 2250.0,
        56.0 / 2250.0,
        56.0 / 2250.0,
        56.0 / 2250.0,
        56.0 / 2250.0
    ])

    nt = t.shape[0]

    # =========================================================
    # 2. Valeurs nodales sur les tétraèdres
    # =========================================================

    it1 = t[:, 0]
    it2 = t[:, 1]
    it3 = t[:, 2]
    it4 = t[:, 3]

    ut1 = u[it1]
    ut2 = u[it2]
    ut3 = u[it3]
    ut4 = u[it4]

    # =========================================================
    # 3. Volumes et gradients P1
    # =========================================================

    vol, g1, g2, g3, g4, _ = kpde3dgphi(p, t)

    # =========================================================
    # 4. Gradient de la solution numérique
    #    sur chaque tétraèdre
    # =========================================================

    dxuh = (
        ut1 * g1[:, 0]
        + ut2 * g2[:, 0]
        + ut3 * g3[:, 0]
        + ut4 * g4[:, 0]
    )

    dyuh = (
        ut1 * g1[:, 1]
        + ut2 * g2[:, 1]
        + ut3 * g3[:, 1]
        + ut4 * g4[:, 1]
    )

    dzuh = (
        ut1 * g1[:, 2]
        + ut2 * g2[:, 2]
        + ut3 * g3[:, 2]
        + ut4 * g4[:, 2]
    )

    # =========================================================
    # 5. Boucle de Gauss
    # =========================================================

    errl = 0.0
    errh = 0.0

    for i in range(nt):

        it = t[i, :]

        ut = u[it]

        xt = p[it, 0]
        yt = p[it, 1]
        zt = p[it, 2]

        # Coordonnée barycentrique associée au premier sommet
        phi1 = 1.0 - xg - yg - zg

        # -----------------------------------------------------
        # uh aux points de Gauss
        # -----------------------------------------------------

        uh = (
            phi1 * ut[0]
            + xg * ut[1]
            + yg * ut[2]
            + zg * ut[3]
        )

        # -----------------------------------------------------
        # Points de Gauss sur le tétraèdre réel
        # -----------------------------------------------------

        x = (
            phi1 * xt[0]
            + xg * xt[1]
            + yg * xt[2]
            + zg * xt[3]
        )

        y = (
            phi1 * yt[0]
            + xg * yt[1]
            + yg * yt[2]
            + zg * yt[3]
        )

        z = (
            phi1 * zt[0]
            + xg * zt[1]
            + yg * zt[2]
            + zg * zt[3]
        )

        # -----------------------------------------------------
        # Solution exacte et gradient exact
        # -----------------------------------------------------

        ue, dxue, dyue, dzue = uex(x, y, z, time)

        ue = np.asarray(ue, dtype=float)
        dxue = np.asarray(dxue, dtype=float)
        dyue = np.asarray(dyue, dtype=float)
        dzue = np.asarray(dzue, dtype=float)

        # -----------------------------------------------------
        # Erreur L2
        # -----------------------------------------------------

        ee1 = vol[i] * wg * (uh - ue) ** 2

        # -----------------------------------------------------
        # Erreur sur le gradient
        # -----------------------------------------------------

        ee2 = (
            vol[i] * wg * (dxuh[i] - dxue) ** 2
            + vol[i] * wg * (dyuh[i] - dyue) ** 2
            + vol[i] * wg * (dzuh[i] - dzue) ** 2
        )

        errl = errl + np.sum(ee1)

        errh = errh + (
            np.sum(ee1)
            + np.sum(ee2)
        )

    # =========================================================
    # 6. Normes finales
    # =========================================================

    eL2 = np.sqrt(errl)
    eH1 = np.sqrt(errh)

    return eL2, eH1