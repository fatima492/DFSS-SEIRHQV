"""SEIRHQV model with two delays and DFSS (time-indexed) rates.
Order of a rate row: beta, gamma, kappa, nu, eta, alpha, gammaH
Order of const:      Lambda, mu, sigma_p, delta, delta_h, delta_q, N, tau1, tau2
Order of the state:  S, E, I, H, Q, R, V
"""
import os
import numpy as np
from numba import njit

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # paths are relative to the package folder, wherever a script is started

NAMES = ["beta", "gamma", "kappa", "nu", "eta", "alpha", "gammaH"]
STATE = ["S", "E", "I", "H", "Q", "R", "V"]

@njit(cache=True)
def _row(rates, t):
    """Rates in force on day floor(t); the last row holds afterwards."""
    k = int(np.floor(t + 1e-9))
    return rates[min(max(k, 0), rates.shape[0] - 1)]

@njit(cache=True)
def _hist(Y, n, h, t, y0):
    """State at time t <= n*h, linear interpolation; y0 at t=0; nothing is in the delay pipelines before."""
    if t <= 0:
        return y0
    x = t / h
    i = int(np.floor(x + 1e-9))
    if i >= n:
        return Y[n]
    w = x - i
    return (1 - w) * Y[i] + w * Y[i + 1]

@njit(cache=True)
def _rhs(y, t, Y, n, h, y0, rates, c):
    # t: stage time; n*h: start of the step, which decides whether a delay pipeline has begun to deliver
    L, mu, sp, d, dh, dq, N, t1, t2 = c
    b, g, k, nu, e, a, gH = _row(rates, t)
    y1 = _hist(Y, n, h, t - t1, y0) if t1 > 0 else y
    y2 = _hist(Y, n, h, t - t2, y0) if t2 > 0 else y
    b1 = _row(rates, t - t1)[0]
    v2 = _row(rates, t - t2)[3]
    S, E, I, H, Q, R, V = y
    inflow = b1 * y1[0] * y1[2] * np.exp(-mu * t1) / N if n * h - t1 > -1e-9 else 0.   # empty pipelines before t=0
    vacc = v2 * y2[0] * np.exp(-mu * t2) if n * h - t2 > -1e-9 else 0.
    f = np.empty(7)
    f[0] = L - b * S * I / N - (nu + mu) * S
    f[1] = inflow - (sp + mu) * E
    f[2] = sp * E - (g + k + e + mu + d) * I
    f[3] = e * I - (gH + mu + dh) * H
    f[4] = k * I - (a + mu + dq) * Q
    f[5] = g * I + a * Q + gH * H - mu * R
    f[6] = vacc - mu * V
    return f

@njit(cache=True)
def euler(y0, rates, c, h, T):
    n = int(round(T / h)); Y = np.zeros((n + 1, 7)); Y[0] = y0
    for i in range(n):
        Y[i + 1] = Y[i] + h * _rhs(Y[i], i * h, Y, i, h, y0, rates, c)
    return Y

@njit(cache=True)
def rk4(y0, rates, c, h, T):
    n = int(round(T / h)); Y = np.zeros((n + 1, 7)); Y[0] = y0
    for i in range(n):
        t = i * h
        k1 = _rhs(Y[i], t, Y, i, h, y0, rates, c)
        k2 = _rhs(Y[i] + h / 2 * k1, t + h / 2, Y, i, h, y0, rates, c)
        k3 = _rhs(Y[i] + h / 2 * k2, t + h / 2, Y, i, h, y0, rates, c)
        k4 = _rhs(Y[i] + h * k3, t + h, Y, i, h, y0, rates, c)
        Y[i + 1] = Y[i] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return Y

@njit(cache=True)
def nsfd(y0, rates, c, h, T):
    """Conservative NSFD scheme of the revised manuscript; psi = (1-exp(-mu h))/mu."""
    L, mu, sp, d, dh, dq, N, t1, t2 = c
    n = int(round(T / h)); Y = np.zeros((n + 1, 7)); Y[0] = y0
    psi = (1 - np.exp(-mu * h)) / mu if mu > 0 else h
    p1 = int(np.floor(t1 / h + 1e-9)); p2 = int(np.floor(t2 / h + 1e-9))
    F = np.zeros(n); G = np.zeros(n)
    s1 = np.exp(-mu * t1); s2 = np.exp(-mu * t2)
    for i in range(n):
        b, g, k, nu, e, a, gH = _row(rates, i * h)
        S, E, I, H, Q, R, V = Y[i]
        S1 = (S + psi * L) / (1 + psi * (b * I / N + nu + mu))
        F[i] = b * S1 * I / N; G[i] = nu * S1
        Fd = F[i - p1] if i >= p1 else 0.
        Gd = G[i - p2] if i >= p2 else 0.
        E1 = (E + psi * s1 * Fd) / (1 + psi * (sp + mu))
        I1 = (I + psi * sp * E1) / (1 + psi * (g + k + e + mu + d))
        H1 = (H + psi * e * I1) / (1 + psi * (gH + mu + dh))
        Q1 = (Q + psi * k * I1) / (1 + psi * (a + mu + dq))
        R1 = (R + psi * (g * I1 + a * Q1 + gH * H1)) / (1 + psi * mu)
        V1 = (V + psi * s2 * Gd) / (1 + psi * mu)
        Y[i + 1] = np.array([S1, E1, I1, H1, Q1, R1, V1])
    return Y

def r0(x, c, S0=None):
    """Closed-form reproduction number; S0 defaults to the DFE value."""
    b, g, k, nu, e, a, gH = x
    L, mu, sp, d, dh, dq, N, t1, t2 = c
    if S0 is None:
        S0 = L / (nu + mu)
    return b * sp * S0 * np.exp(-mu * t1) / (N * (sp + mu) * (g + k + e + mu + d))

# ---------- fuzzy numbers ----------
def centroid(t): return sum(t) / 3
def mom(t): return t[1]
def bisector(t):
    l, m, n = t; A = (n - l) / 2
    if m - l >= n - m: return l + np.sqrt(A * (m - l))
    return n - np.sqrt(A * (n - m))
def mean_alpha(t): return (t[0] + 2 * t[1] + t[2]) / 4
DEFUZZ = {"Centroid": centroid, "Mean of maxima": mom, "Bisector": bisector, "Mean alpha-cut": mean_alpha}
def cut(t, a): return t[0] + a * (t[1] - t[0]), t[2] - a * (t[2] - t[1])

# ---------- parameter sets ----------
# Set A: values of the submitted manuscript (numerical benchmark); gammaH was missing there.
A = dict(beta=(.10, .35, .60), gamma=(.25, .50, .75), kappa=(.40, .60, .80), nu=(.05, .25, .55),
         eta=(.30, .55, .75), alpha=(.15, .40, .65), gammaH=(.10, .20, .30))
cA = np.array([5.0, .005, .15, .020, .015, .010, 1000.0, 10.0, 20.0])
yA = np.array([900., 50., 40., 0., 3., 5., 2.])
# Set B: dengue values from the literature (sources in the manuscript, Table 5)
muB = 1 / (78 * 365)
g = (1 / 12, 1 / 4.5, 1 / 3)
fh = (67 / 528 * .18, 96 / 390 * .18, 136 / 284 * .18)      # hospitalised share of infections
eta = tuple(f / (1 - f) * g[1] for f in fh)
R0T = (1.0, 2.03, 3.44)
NB = 500000.0
cB = np.array([muB * NB, muB, 1 / 5.9, 0.0, .0013 * .25, 0.0, NB, 10.0, 28.0])
_K = centroid(g) + centroid(eta) + muB
beta = tuple(r * _K * (cB[2] + muB) / cB[2] * np.exp(muB * 10) for r in R0T)
B = dict(beta=beta, gamma=g, kappa=(0., 0., 0.), nu=(0., 0., 0.), eta=eta, alpha=g, gammaH=(1 / 7, 1 / 4, 1 / 3))
# The fuzzy inputs of set B are R0, gamma, eta and gammaH. beta is not an independent fuzzy input: it is derived from R0,
# gamma and eta, so that R0 keeps its published range. B["beta"] above is its range with gamma and eta at their centroids.
INB = dict(R0=R0T, gamma=g, eta=eta, gammaH=B["gammaH"])
def rowB(r, ga, e, gH):
    b = r * (ga + e + muB) * (cB[2] + muB) / cB[2] * np.exp(muB * cB[7])
    return np.array([b, ga, 0., 0., e, centroid(g), gH])
def vecB(f): return rowB(*(f(t) for t in INB.values()))
yB = np.array([NB - 60, 30., 30., 0., 0., 0., 0.])
def vec(P, f=centroid): return np.array([f(P[k]) for k in NAMES], float)
