"""
Calcul des erreurs L2, H1, L1 et Linf aux noeuds.

Traduction Python de kpde3derrL1Linfty.m.
"""

import numpy as np

from src.FEM.kpde3drhs import kpde3drhs
from src.models.uex import uex


def kpde3derrL1Linfty(p, t, uh, t_eval):

    p = np.asarray(p, dtype=float)
    t = np.asarray(t, dtype=int)
    uh = np.asarray(uh, dtype=float).reshape(-1)

    # =========================================================
    # 1. Solution exacte et dérivées aux noeuds
    # =========================================================

    u_exact, dux, duy, duz = uex(
        p[:, 0],
        p[:, 1],
        p[:, 2],
        t_eval
    )

    # =========================================================
    # 2. Erreur nodale absolue
    # =========================================================

    err = np.abs(uh - u_exact)

    # =========================================================
    # 3. Erreur L2
    # MATLAB :
    # sqrt(sum(kpde3drhs(p,t,err.^2)))
    # =========================================================

    eL2 = np.sqrt(
        np.sum(
            kpde3drhs(p, t, err**2)
        )
    )

    # =========================================================
    # 4. Erreur H1
    #
    # Traduction STRICTE du MATLAB fourni.
    # =========================================================

    eH1 = np.sqrt(
        np.sum(
            kpde3drhs(
                p,
                t,
                dux**2 + duy**2 + duz**2
            )
        )
    )

    # =========================================================
    # 5. Erreur L1
    # =========================================================

    eL1 = np.sum(
        kpde3drhs(p, t, err)
    )

    # =========================================================
    # 6. Erreur Linf
    # =========================================================

    eLinf = np.max(err)

    return eL2, eH1, eL1, eLinf