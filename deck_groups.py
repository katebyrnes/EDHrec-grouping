#!/usr/bin/env python3
"""
deck_groups.py - proof of concept: find card "packages" among decklists for one commander.

Idea
----
Treat each deck as a binary vector (card in / card out) and fit a Bernoulli
mixture model with EM. Each mixture component ("group") learns, for every card,
the probability that decks in that group play it. A group is then described by:

  * its share of all decks (e.g. 30%)
  * its signature cards: high play-rate inside the group, low outside it
    (e.g. 90% inside vs 2% in the other 70% of decks)

The number of groups is chosen automatically with BIC.

Usage
-----
  python deck_groups.py --demo                    # synthetic data with planted groups
  python deck_groups.py --decks path/to/folder    # one .txt per deck, one card per line
                                                  # ("1 Sol Ring" / "1x Sol Ring" / "Sol Ring")
Requires only numpy.
"""
import argparse
import re
from pathlib import Path

import numpy as np

EPS = 1e-6


# --------------------------------------------------------------------------- data
def load_decks(folder):
    decks = []
    for p in sorted(Path(folder).glob("*.txt")):
        cards = set()
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith(("//", "#")):
                continue
            line = re.sub(r"^\d+x?\s+", "", line)      # strip quantity
            line = re.sub(r"\s+\(.*$", "", line)        # strip "(SET) 123" suffixes
            cards.add(line)
        if cards:
            decks.append(cards)
    return decks


def synthetic_decks(n=600, seed=0):
    """Fake commander data: staples + 3 planted archetypes + random 'flex' cards."""
    rng = np.random.default_rng(seed)
    staples = [f"Staple {i}" for i in range(15)]
    packages = {
        "Aristocrats": [f"Sac {i}" for i in range(12)],
        "Spellslinger": [f"Spell {i}" for i in range(14)],
        "Voltron": [f"Equip {i}" for i in range(10)],
    }
    weights = [0.30, 0.25, 0.45]  # third bucket = no package ("goodstuff")
    flex = [f"Flex {i}" for i in range(150)]
    decks = []
    for _ in range(n):
        d = {c for c in staples if rng.random() < 0.9}
        k = rng.choice(4, p=[weights[0], weights[1], 0.0, weights[2]][:4]) if False else \
            rng.choice(len(weights), p=weights)
        if k < len(packages):
            pkg = list(packages.values())[k]
            d |= {c for c in pkg if rng.random() < 0.85}
        # light cross-contamination so groups aren't perfectly clean
        for pkg in packages.values():
            d |= {c for c in pkg if rng.random() < 0.02}
        d |= {c for c in flex if rng.random() < 0.08}
        decks.append(d)
    return decks


def to_matrix(decks, min_decks=5):
    """Binary matrix X (decks x cards), dropping very rare cards (noise)."""
    counts = {}
    for d in decks:
        for c in d:
            counts[c] = counts.get(c, 0) + 1
    cards = sorted(c for c, n in counts.items() if n >= min_decks)
    idx = {c: i for i, c in enumerate(cards)}
    X = np.zeros((len(decks), len(cards)), dtype=np.float64)
    for r, d in enumerate(decks):
        for c in d:
            if c in idx:
                X[r, idx[c]] = 1.0
    return X, cards


# --------------------------------------------------------------------------- model
def _log_lik_matrix(X, pi, theta):
    """log pi_k + sum_j [x_j log theta_kj + (1-x_j) log(1-theta_kj)]  -> (N, K)"""
    lt, l1t = np.log(theta), np.log(1 - theta)
    return X @ lt.T + (1 - X) @ l1t.T + np.log(pi)


def fit_bmm(X, K, n_iter=200, tol=1e-5, seed=0):
    """EM for a Bernoulli mixture. Returns (pi, theta, loglik, responsibilities)."""
    rng = np.random.default_rng(seed)
    N, D = X.shape
    # init: random deck-based centroids, smoothed
    seeds = rng.choice(N, size=K, replace=False)
    theta = np.clip(0.5 * X[seeds] + 0.5 * X.mean(0), EPS, 1 - EPS)
    pi = np.full(K, 1.0 / K)
    prev = -np.inf
    for _ in range(n_iter):
        L = _log_lik_matrix(X, pi, theta)
        m = L.max(1, keepdims=True)
        ll = float((m[:, 0] + np.log(np.exp(L - m).sum(1))).sum())
        R = np.exp(L - m)
        R /= R.sum(1, keepdims=True)
        Nk = R.sum(0) + EPS
        pi = Nk / N
        theta = np.clip((R.T @ X + 0.5) / (Nk[:, None] + 1.0), EPS, 1 - EPS)  # light smoothing
        if abs(ll - prev) < tol * abs(ll):
            break
        prev = ll
    return pi, theta, ll, R


def select_model(X, k_range=range(1, 9), restarts=5):
    """Pick K by BIC, best of several random restarts for each K."""
    N, D = X.shape
    best = None
    print("Model selection (lower BIC is better):")
    for K in k_range:
        fits = [fit_bmm(X, K, seed=s) for s in range(restarts)]
        pi, theta, ll, R = max(fits, key=lambda f: f[2])
        n_params = (K - 1) + K * D
        bic = -2 * ll + n_params * np.log(N)
        print(f"  K={K}: loglik={ll:12.1f}  BIC={bic:12.1f}")
        if best is None or bic < best[0]:
            best = (bic, K, pi, theta, R)
    return best[1:]


# --------------------------------------------------------------------------- report
def report(X, cards, K, pi, theta, R, min_in=0.5, max_out=0.10, top=25):
    N = X.shape[0]
    hard = R.argmax(1)
    overall = X.mean(0)
    print(f"\n{N} decks, {len(cards)} distinct cards, {K} groups found\n")

    # staples: played everywhere regardless of group
    staples = [cards[j] for j in np.argsort(-overall) if overall[j] > 0.5 and theta[:, j].min() > 0.5]
    print(f"STAPLES (>50% in every group): {len(staples)} cards")
    print("   " + ", ".join(staples[:top]) + (" ..." if len(staples) > top else "") + "\n")

    for k in np.argsort(-pi):
        members = hard == k
        share = members.mean()
        # play-rate of each card among this group vs. among all other decks
        p_in = X[members].mean(0)
        p_out = X[~members].mean(0) if (~members).any() else np.zeros_like(p_in)
        sig = [j for j in range(len(cards)) if p_in[j] >= min_in and p_out[j] <= max_out]
        sig.sort(key=lambda j: -(p_in[j] - p_out[j]))
        print("=" * 72)
        print(f"GROUP {k}: {share:5.1%} of decks ({members.sum()} decks), "
              f"{len(sig)} signature cards")
        print("-" * 72)
        if not sig:
            print("  (no card is both common here and rare elsewhere: a 'goodstuff' / generic group)")
            # still show what distinguishes it most
            lift = p_in - p_out
            sig = list(np.argsort(-lift)[:10])
        for j in sig[:top]:
            print(f"  {cards[j]:<32} in-group {p_in[j]:4.0%}   everyone else {p_out[j]:4.0%}")
        if len(sig) > top:
            print(f"  ... and {len(sig) - top} more")
    print()


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="use synthetic data")
    ap.add_argument("--decks", help="folder of .txt decklists")
    ap.add_argument("--min-decks", type=int, default=5, help="ignore cards in fewer decks than this")
    ap.add_argument("--max-k", type=int, default=8)
    args = ap.parse_args()

    if args.demo:
        decks = synthetic_decks()
    elif args.decks:
        decks = load_decks(args.decks)
    else:
        ap.error("pass --demo or --decks FOLDER")

    X, cards = to_matrix(decks, args.min_decks)
    K, pi, theta, R = select_model(X, range(1, args.max_k + 1))
    report(X, cards, K, pi, theta, R)


if __name__ == "__main__":
    main()
