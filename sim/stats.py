"""Small statistics helpers, standard library only: OLS with robust (HC1) standard errors and a normal p-value."""
import math


def _invert(a):
    """Inverse of a small square matrix (Gauss-Jordan with partial pivoting)."""
    n = len(a)
    m = [list(row) + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            raise ValueError('singular matrix (collinear columns)')
        m[col], m[piv] = m[piv], m[col]
        d = m[col][col]
        m[col] = [v / d for v in m[col]]
        for r in range(n):
            if r != col and m[r][col] != 0.0:
                f = m[r][col]
                m[r] = [v - f * w for v, w in zip(m[r], m[col])]
    return [row[n:] for row in m]


def ols(X, y):
    """Least squares y ~ X (X rows include their own intercept column). Returns (coef, robust_se)."""
    n, p = len(X), len(X[0])
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, yi in zip(X, y):
        for i in range(p):
            xi = row[i]
            if xi == 0.0:
                continue
            xty[i] += xi * yi
            xrow = xtx[i]
            for j in range(p):
                xrow[j] += xi * row[j]
    inv = _invert(xtx)
    coef = [sum(inv[i][j] * xty[j] for j in range(p)) for i in range(p)]
    meat = [[0.0] * p for _ in range(p)]
    for row, yi in zip(X, y):
        e2 = (yi - sum(c * v for c, v in zip(coef, row))) ** 2
        for i in range(p):
            xi = row[i] * e2
            if xi == 0.0:
                continue
            mrow = meat[i]
            for j in range(p):
                mrow[j] += xi * row[j]
    # sandwich: inv * meat * inv, scaled by n / (n - p)  (HC1)
    tmp = [[sum(inv[i][k] * meat[k][j] for k in range(p)) for j in range(p)] for i in range(p)]
    scale = n / float(max(1, n - p))
    se = [math.sqrt(max(0.0, scale * sum(tmp[i][k] * inv[k][i] for k in range(p)))) for i in range(p)]
    return coef, se


def p_value(coef, se):
    """Two-sided p-value from a normal approximation (fine at the sample sizes used here)."""
    if se <= 0:
        return 1.0
    return math.erfc(abs(coef / se) / math.sqrt(2.0))
