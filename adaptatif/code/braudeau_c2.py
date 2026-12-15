"""
Courbe de retrait de Braudeau régularisée en classe C^2.

La courbe de Braudeau (physical_parallele.laws) raccorde des segments
linéaires par des branches exponentielles : e et e' sont continues (C^1),
mais e'' saute aux quatre points SL, AE, LM, MS. On remplace, sur
[Theta_k - d, Theta_k + d], e par
    e_d = e_G + s(t) (e_D - e_G),   t = (Theta - Theta_k + d) / (2 d),
où e_G, e_D sont les deux branches analytiques prolongées et
s(t) = 6t^5 - 15t^4 + 10t^3 (s, s', s'' continues, s'(0)=s'(1)=s''(0)=s''(1)=0).
Comme e_G et e_D ont même valeur et même pente en Theta_k,
|e_d - e| = O(d^2 [e'']) : la loi physique n'est pas modifiée à l'échelle
des données, et e_d est C^2.
"""
import numpy as np
import src.physique.physical_parallele as P
from cas_sphere import LoisBraudeau

SL, AE, LM, MS = P.SL, P.AE, P.LM, P.MS
ESL, EAE, ELM, EMS, KR, K0 = P.ESL, P.EAE, P.ELM, P.EMS, P.KR, P.K0
E1 = np.e - 1


def _branches(q):
    """(e, e', e'') en Theta des cinq branches, prolongées à tout Theta."""
    z = np.zeros_like(q)
    v = (q - SL) / (AE - SL); F1 = KR * (AE - SL) / E1
    b1 = (ESL + F1 * (np.exp(v) - 1 - v), F1 * (np.exp(v) - 1) / (AE - SL),
          F1 * np.exp(v) / (AE - SL) ** 2)
    v3 = (q - MS) / (LM - MS); w = (q - LM) / (LM - MS); F3 = (LM - MS) / E1
    b3 = (ELM + F3 * ((KR - K0) * (np.exp(v3) - np.e) - w * (KR - K0 * np.e)),
          F3 * ((KR - K0) * np.exp(v3) - (KR - K0 * np.e)) / (LM - MS),
          F3 * (KR - K0) * np.exp(v3) / (LM - MS) ** 2)
    return [(ESL + z, z, z), b1, (EAE + KR * (q - AE), KR + z, z), b3,
            (EMS + K0 * (q - MS), K0 + z, z)]


def e_theta(q, d=0.01):
    q = np.asarray(q, float)
    B = _branches(q)
    noeuds = [SL, AE, LM, MS]
    k = np.searchsorted(noeuds, q, side="left")          # branche 0..4
    e = np.choose(k, [b[0] for b in B]); de = np.choose(k, [b[1] for b in B])
    dde = np.choose(k, [b[2] for b in B])
    if d > 0:
        for j, tk in enumerate(noeuds):
            m = np.abs(q - tk) < d
            if not m.any():
                continue
            t = (q[m] - tk + d) / (2 * d)
            s = t**3 * (10 - 15 * t + 6 * t**2)
            s1 = 30 * t**2 * (1 - t) ** 2 / (2 * d)
            s2 = 60 * t * (1 - t) * (1 - 2 * t) / (2 * d) ** 2
            G = [x[m] for x in B[j]]; D = [x[m] for x in B[j + 1]]
            dif = [D[i] - G[i] for i in range(3)]
            e[m] = G[0] + s * dif[0]
            de[m] = G[1] + s1 * dif[0] + s * dif[1]
            dde[m] = G[2] + s2 * dif[0] + 2 * s1 * dif[1] + s * dif[2]
    return e, de, dde


def laws_c2(u, d=0.01):
    """Même sortie que physical_parallele.laws, avec e régularisée C^2."""
    q0 = P.laws(u)                       # pour kh, c, cp (inchangés)
    u = np.asarray(u, float)
    a = np.abs(u); x = (P.ALPHA * a) ** P.N
    se = (1 + x) ** (-P.M)
    ds = -P.M * P.N * P.ALPHA**P.N * a**(P.N - 1) * np.sign(u) * (1 + x) ** (-P.M - 1)
    dds = (-P.M * P.N * P.ALPHA**P.N * (P.N - 1) * a**(P.N - 2) * (1 + x) ** (-P.M - 1)
           + P.M * P.N * P.ALPHA**P.N * (P.M + 1) * P.N * P.ALPHA**P.N
           * a**(2 * P.N - 2) * (1 + x) ** (-P.M - 2))
    th, dt, ddt = P.TR + (P.TS - P.TR) * se, (P.TS - P.TR) * ds, (P.TS - P.TR) * dds
    eT, deT, ddeT = e_theta(th, d)
    e, de, dde = eT, deT * dt, ddeT * dt**2 + deT * ddt
    g1, dg1, d2g1 = 1 + e, de, dde
    gz = (1 + ESL) / g1
    dgz = -(1 + ESL) * de / g1**2
    d2gz = -(1 + ESL) * (g1 * dde - 2 * de**2) / g1**3
    g2 = g1 * gz
    dg2 = dg1 * gz + g1 * dgz
    d2g2 = d2g1 * gz + 2 * dg1 * dgz + g1 * d2gz
    kh, khp, khpp = q0["kh"], q0["khp"], q0["khpp"]
    ell = kh * gz**2
    ellp = khp * gz**2 + 2 * kh * dgz * gz
    ellpp = khpp * gz**2 + 4 * khp * dgz * gz + 2 * kh * d2gz * gz + 2 * kh * dgz**2
    return dict(g1=g1, dg1=dg1, d2g1=d2g1, gz=gz, dgz=dgz, d2gz=d2gz, g2=g2, dg2=dg2,
                d2g2=d2g2, kh=kh, khp=khp, khpp=khpp, ell=ell, ellp=ellp, ellpp=ellpp,
                c=q0["c"], cp=q0["cp"])


class LoisBraudeauC2(LoisBraudeau):
    d = 0.01

    def lois(self, u):
        u = np.asarray(u, dtype=float)
        q = laws_c2(np.minimum(u, 0.0), self.d)
        sat = u > 0
        if np.any(sat):
            for k in self._DERIVEES:
                q[k] = np.where(sat, 0.0, q[k])
        return q


# ======================================================================
#  Lois de Braudeau entièrement cohérentes et de classe C^2
# ======================================================================
def _vg_mualem(y):
    """y = -psi > 0. Renvoie S, S_y, S_yy, K, K_y, K_yy (exacts, sans
    bornage) ; 1 - S^(1/M) est calculé comme x/(1+x), sans perte de
    précision près de la saturation."""
    with np.errstate(all="ignore"):
        return _vg_mualem_(y)


def _vg_mualem_(y):
    a, n, m, ks = P.ALPHA, P.N, P.M, P.KS
    x = (a * y) ** n
    xy = n * x / y
    xyy = n * (n - 1) * x / y**2
    S = (1 + x) ** (-m)
    Sy = -m * (1 + x) ** (-m - 1) * xy
    Syy = m * (m + 1) * (1 + x) ** (-m - 2) * xy**2 - m * (1 + x) ** (-m - 1) * xyy
    om = x / (1 + x)
    omy = xy / (1 + x) ** 2
    omyy = xyy / (1 + x) ** 2 - 2 * xy**2 / (1 + x) ** 3
    Pm = om**m
    Py = m * om ** (m - 1) * omy
    Pyy = m * (m - 1) * om ** (m - 2) * omy**2 + m * om ** (m - 1) * omyy
    A = np.sqrt(S); Ay = 0.5 * Sy / A; Ayy = -0.25 * Sy**2 / S**1.5 + 0.5 * Syy / A
    B = (1 - Pm) ** 2; By = -2 * (1 - Pm) * Py; Byy = 2 * Py**2 - 2 * (1 - Pm) * Pyy
    K = ks * A * B; Ky = ks * (Ay * B + A * By); Kyy = ks * (Ayy * B + 2 * Ay * By + A * Byy)
    return S, Sy, Syy, K, Ky, Kyy


def _hermite5(y, d, f0, f1):
    """Polynôme de degré 5 sur [0, d] : valeurs, dérivées premières et
    secondes f0 = (v, v', v'') en 0 et f1 en d. Renvoie (p, p', p'')."""
    t = y / d
    h = [1 - 10 * t**3 + 15 * t**4 - 6 * t**5, t - 6 * t**3 + 8 * t**4 - 3 * t**5,
         0.5 * t**2 - 1.5 * t**3 + 1.5 * t**4 - 0.5 * t**5, 10 * t**3 - 15 * t**4 + 6 * t**5,
         -4 * t**3 + 7 * t**4 - 3 * t**5, 0.5 * t**3 - t**4 + 0.5 * t**5]
    dh = [-30 * t**2 + 60 * t**3 - 30 * t**4, 1 - 18 * t**2 + 32 * t**3 - 15 * t**4,
          t - 4.5 * t**2 + 6 * t**3 - 2.5 * t**4, 30 * t**2 - 60 * t**3 + 30 * t**4,
          -12 * t**2 + 28 * t**3 - 15 * t**4, 1.5 * t**2 - 4 * t**3 + 2.5 * t**4]
    ddh = [-60 * t + 180 * t**2 - 120 * t**3, -36 * t + 96 * t**2 - 60 * t**3,
           1 - 9 * t + 18 * t**2 - 10 * t**3, 60 * t - 180 * t**2 + 120 * t**3,
           -24 * t + 84 * t**2 - 60 * t**3, 3 * t - 12 * t**2 + 10 * t**3]
    c = [f0[0], d * f0[1], d**2 * f0[2], f1[0], d * f1[1], d**2 * f1[2]]
    p = sum(ci * hi for ci, hi in zip(c, h))
    dp = sum(ci * hi for ci, hi in zip(c, dh)) / d
    ddp = sum(ci * hi for ci, hi in zip(c, ddh)) / d**2
    return p, dp, ddp


def laws_coherentes(u, d_e=0.01, d_K=0.01):
    """Lois de Braudeau (mêmes données que physical_parallele.laws) :
    Theta, Theta', Theta'' exacts (pas de plancher 1e-8) ; K, K', K''
    exacts pour psi < -d_K ; sur -d_K < psi < 0, raccord de degré 5 (C^2)
    de S_e vers 1 et de K vers Ks, à dérivées nulles en psi = 0 (avec
    n = 2,088, Theta'' et K'' se comportent comme |psi|^(n-2) et |psi|^(n-3)
    sans ce raccord) ; e régularisée C^2 (largeur d_e en Theta).
    Pour psi >= 0 : valeurs de saturation, dérivées nulles."""
    u = np.asarray(u, float)
    y = np.maximum(-u, 0.0)
    ys = np.maximum(y, 1e-300)
    S, Sy, Syy, K, Ky, Kyy = _vg_mualem(ys)
    sat = u >= 0
    # raccord C^2 de S et de K sur 0 < y < d_K (vers S = 1, K = Ks,
    # dérivées nulles en psi = 0) : Theta'' et K'' y sont bornés et continus
    Sd, Syd, Syyd, Kd, Kyd, Kyyd = _vg_mualem(np.array([d_K]))
    bande = (y < d_K)
    if bande.any():
        q, dq, ddq = _hermite5(y[bande], d_K, (1.0, 0.0, 0.0), (Sd[0], Syd[0], Syyd[0]))
        S = S.copy(); Sy = Sy.copy(); Syy = Syy.copy()
        S[bande], Sy[bande], Syy[bande] = q, dq, ddq
        p, dp, ddp = _hermite5(y[bande], d_K, (P.KS, 0.0, 0.0), (Kd[0], Kyd[0], Kyyd[0]))
        K = K.copy(); Ky = Ky.copy(); Kyy = Kyy.copy()
        K[bande], Ky[bande], Kyy[bande] = p, dp, ddp
    S = np.where(sat, 1.0, S); Sy = np.where(sat, 0.0, Sy); Syy = np.where(sat, 0.0, Syy)
    K = np.where(sat, P.KS, K); Ky = np.where(sat, 0.0, Ky); Kyy = np.where(sat, 0.0, Kyy)
    TSR = P.TS - P.TR
    th = P.TR + TSR * S
    dt, ddt = -TSR * Sy, TSR * Syy               # dérivées en psi (y = -psi)
    kh, khp, khpp = K, -Ky, Kyy
    eT, deT, ddeT = e_theta(th, d_e)
    e, de, dde = eT, deT * dt, ddeT * dt**2 + deT * ddt
    g1, dg1, d2g1 = 1 + e, de, dde
    gz = (1 + ESL) / g1
    dgz = -(1 + ESL) * de / g1**2
    d2gz = -(1 + ESL) * (g1 * dde - 2 * de**2) / g1**3
    # g2 = g1 gz = 1 + e_r exactement : constante, dérivées nulles
    g2 = np.full_like(g1, 1 + ESL)
    dg2 = np.zeros_like(g1)
    d2g2 = np.zeros_like(g1)
    ell = kh * gz**2
    ellp = khp * gz**2 + 2 * kh * dgz * gz
    ellpp = khpp * gz**2 + 4 * khp * dgz * gz + 2 * kh * d2gz * gz + 2 * kh * dgz**2
    return dict(theta=th, g1=g1, dg1=dg1, d2g1=d2g1, gz=gz, dgz=dgz, d2gz=d2gz, g2=g2,
                dg2=dg2, d2g2=d2g2, kh=kh, khp=khp, khpp=khpp, ell=ell, ellp=ellp,
                ellpp=ellpp, c=dt, cp=ddt)


class LoisBraudeauCoherentes(LoisBraudeau):
    """Toutes les lois et leurs dérivées sont cohérentes et de classe C^2."""
    d_e, d_K = 0.01, 0.01

    def lois(self, u):
        return laws_coherentes(u, self.d_e, self.d_K)

    def theta(self, u):
        return self.lois(u)["theta"]
