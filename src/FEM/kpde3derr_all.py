"""
Calcul des erreurs L2, H1, L1 et Linf pour une approximation P1 3D.

Traduction Python de kpde3derr_all.m.
"""

import numpy as np

from src.FEM.kpde3dgphi import kpde3dgphi
from src.models.uex import uex


def kpde3derr_all(p, t, u, time, test_cond):

    p = np.asarray(p, dtype=float)
    t = np.asarray(t, dtype=int)
    u = np.asarray(u, dtype=float).reshape(-1)

    # =========================================================
    # 1. Règle de Gauss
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
    # 2. Valeurs nodales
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
    # 4. Initialisation des erreurs
    # =========================================================

    errL2 = 0.0
    errH1 = 0.0
    errL1 = 0.0
    Linf = 0.0

    # =========================================================
    # 5. Boucle sur les tétraèdres
    # =========================================================

    for i in range(nt):

        it = t[i, :]

        xt = p[it, 0]
        yt = p[it, 1]
        zt = p[it, 2]

        ut = u[it]

        # Fonctions de forme aux points de Gauss
        N1 = 1.0 - xg - yg - zg
        N2 = xg
        N3 = yg
        N4 = zg

        # Solution EF aux points de Gauss
        uh = (
            N1 * ut[0]
            + N2 * ut[1]
            + N3 * ut[2]
            + N4 * ut[3]
        )

        # Points de Gauss dans l'élément réel
        x = (
            N1 * xt[0]
            + N2 * xt[1]
            + N3 * xt[2]
            + N4 * xt[3]
        )

        y = (
            N1 * yt[0]
            + N2 * yt[1]
            + N3 * yt[2]
            + N4 * yt[3]
        )

        z = (
            N1 * zt[0]
            + N2 * zt[1]
            + N3 * zt[2]
            + N4 * zt[3]
        )

        # Solution exacte et gradient exact
        ue, dxue, dyue, dzue = uex(
            x, y, z, time, test_cond
        )

        # Erreurs
        e = uh - ue

        gx = dxuh[i] - dxue
        gy = dyuh[i] - dyue
        gz = dzuh[i] - dzue

        # L2
        errL2 = (
            errL2
            + vol[i] * np.sum(wg * e**2)
        )

        # H1
        errH1 = (
            errH1
            + vol[i]
            * np.sum(
                wg * (
                    e**2
                    + gx**2
                    + gy**2
                    + gz**2
                )
            )
        )

        # L1
        errL1 = (
            errL1
            + vol[i] * np.sum(wg * np.abs(e))
        )

        # Linf sur les points de quadrature
        Linf = max(
            Linf,
            np.max(np.abs(e))
        )

    # =========================================================
    # 6. Normes finales
    # =========================================================

    eL2 = np.sqrt(errL2)
    eH1 = np.sqrt(errH1)
    eL1 = errL1
    eLinf = Linf

    return eL2, eH1, eL1, eLinf