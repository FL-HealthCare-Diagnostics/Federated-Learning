"""Distribution-shift measures used in Phase 4.

- Jensen-Shannon divergence (log base 2, so 0 <= JSD <= 1; it is not a percentage):
  JSD(P,Q) = 1/2 KL(P||M) + 1/2 KL(Q||M) with M = (P+Q)/2. Terms with p_i = 0
  contribute 0 (lim x log x = 0). M_i > 0 whenever p_i > 0 or q_i > 0, so the KL
  terms are always finite.
- Standardised mean difference (tabular): (mean_client - mean_pooled) / std_pooled,
  computed on features standardised with the pooled training statistics.
- Maximum mean discrepancy (embeddings): unbiased MMD^2 with a Gaussian kernel. The
  bandwidth is set once by the median heuristic on the pooled sample and shared
  by all clients.
"""
import numpy as np


def kl(p, q, base=2.0):
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    return float(np.sum(p[m] * (np.log(p[m] / q[m]) / np.log(base))))


def jsd(p, q, base=2.0):
    p = np.asarray(p, float) / np.sum(p)
    q = np.asarray(q, float) / np.sum(q)
    m = 0.5 * (p + q)
    return 0.5 * kl(p, m, base) + 0.5 * kl(q, m, base)


def standardized_mean_difference(X_client, X_pooled):
    mu_p, sd_p = X_pooled.mean(0), X_pooled.std(0, ddof=1)
    sd_p = np.where(sd_p > 0, sd_p, np.nan)
    return (X_client.mean(0) - mu_p) / sd_p


def _sqdist(A, B):
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T, 0.0)


def median_bandwidth(X, rng, max_n=2000):
    idx = rng.choice(len(X), min(max_n, len(X)), replace=False)
    d = _sqdist(X[idx], X[idx])
    return float(np.sqrt(np.median(d[np.triu_indices_from(d, 1)])))


def mmd2_unbiased(X, Y, sigma):
    g = 1.0 / (2 * sigma ** 2)
    Kxx, Kyy, Kxy = np.exp(-g * _sqdist(X, X)), np.exp(-g * _sqdist(Y, Y)), np.exp(-g * _sqdist(X, Y))
    n, m = len(X), len(Y)
    return float((Kxx.sum() - np.trace(Kxx)) / (n * (n - 1)) + (Kyy.sum() - np.trace(Kyy)) / (m * (m - 1))
                 - 2 * Kxy.mean())
