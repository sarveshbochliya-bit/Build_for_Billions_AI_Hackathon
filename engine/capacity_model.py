"""Capacity model: predicts how much a borrower could repay, as a set of quantiles (low / middle / high guesses).

Trained offline (scripts/train_capacity.py). At run time it is just a handful of coefficients read from JSON and a
few multiplications, so run.py needs no machine-learning library.

Each quantile tau has its own linear model of log(1 + repayable rupees):
    z_tau = coef_tau . features        capacity_tau = expm1(z_tau)
tau = 0.07 means: "about 7% of borrowers like this could repay less than this amount".
"""
import json
import math

Z_MIN, Z_MAX = 0.0, 13.0      # clamp in log space: capacity between Rs 0 and about Rs 440,000


class CapacityModel:
    def __init__(self, taus, coefs, feature_names, meta=None):
        if len(taus) != len(coefs) or list(taus) != sorted(taus):
            raise ValueError('taus must be sorted and match coefs')
        self.taus = list(taus)
        self.coefs = [list(c) for c in coefs]
        self.feature_names = list(feature_names)
        self.meta = dict(meta or {})

    @classmethod
    def load(cls, path):
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        return cls(d['taus'], d['coefs'], d['feature_names'], d.get('meta'))

    def save(self, path):
        with open(path, 'w', encoding='utf-8', newline='\n') as f:
            json.dump({'taus': self.taus, 'feature_names': self.feature_names,
                       'coefs': [[round(v, 10) for v in c] for c in self.coefs], 'meta': self.meta},
                      f, indent=1, sort_keys=True)
            f.write('\n')

    def quantiles(self, x):
        """Rupee capacity at every tau, sorted so a higher tau never gives a lower amount."""
        out = []
        for c in self.coefs:
            z = sum(a * b for a, b in zip(c, x))
            z = min(Z_MAX, max(Z_MIN, z))
            out.append(math.expm1(z))
        return sorted(out)

    def at(self, x, tau):
        """Capacity at an arbitrary tau, interpolating between the trained quantiles (flat outside the range)."""
        q = self.quantiles(x)
        if tau <= self.taus[0]:
            return q[0]
        if tau >= self.taus[-1]:
            return q[-1]
        for i in range(1, len(self.taus)):
            if tau <= self.taus[i]:
                w = (tau - self.taus[i - 1]) / (self.taus[i] - self.taus[i - 1])
                return q[i - 1] + w * (q[i] - q[i - 1])
        return q[-1]
