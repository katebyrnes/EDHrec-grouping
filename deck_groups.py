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

Two complementary views
-----------------------
  decks view     cluster DECKS into archetypes (the mixture model above)
  packages view  cluster CARDS into packages: sets of cards that tend to show up
                 together (phi correlation + average-linkage clustering). For each
                 package we then measure how many decks "adopt" it (play at least
                 half of it) vs. barely touch it, i.e. the "30% play it, 70% almost
                 never do" shape, and which deck group adopts it.

Usage
-----
  python deck_groups.py --demo                    # synthetic data with planted groups
  python deck_groups.py --decks path/to/folder    # one .txt per deck, one card per line
                                                  # ("1 Sol Ring" / "1x Sol Ring" / "Sol Ring")
  python deck_groups.py --demo --view packages    # only the package view
Requires only numpy.
"""
import argparse
import re
from pathlib import Path

import numpy as np

EPS = 1e-6


# --------------------------------------------------------------------------- data
def parse_decklist(path):
    """Read one decklist file into a set of card names."""
    cards = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith(("//", "#")):
            continue
        line = re.sub(r"^\d+x?\s+", "", line)      # strip quantity
        line = re.sub(r"\s+\(.*$", "", line)        # strip "(SET) 123" suffixes
        cards.add(line)
    return cards


def load_decks(folder):
    decks = [parse_decklist(p) for p in sorted(Path(folder).glob("*.txt"))]
    return [d for d in decks if d]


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
        k = rng.choice(len(weights), p=weights)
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


def select_model(X, k_range=range(1, 9), restarts=5, verbose=True):
    """Pick K by BIC, best of several random restarts for each K."""
    N, D = X.shape
    best = None
    if verbose:
        print("Model selection (lower BIC is better):")
    for K in k_range:
        fits = [fit_bmm(X, K, seed=s) for s in range(restarts)]
        pi, theta, ll, R = max(fits, key=lambda f: f[2])
        n_params = (K - 1) + K * D
        bic = -2 * ll + n_params * np.log(N)
        if verbose:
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


# --------------------------------------------------------------------------- packages
def find_packages(X, min_rate=0.03, max_rate=0.60, threshold=0.75, min_size=3):
    """
    Cluster CARDS into packages of co-occurring cards.

    1. Keep only cards that are neither near-universal staples (> max_rate) nor
       too rare to measure (< min_rate); staples correlate with nothing useful.
    2. Similarity = phi correlation between card columns (negatives clipped to 0);
       distance = 1 - similarity.
    3. Average-linkage agglomerative clustering, merging until the closest pair of
       clusters is farther apart than `threshold` (0.75 ~ average phi of 0.25).
    4. Discard clusters smaller than `min_size`.

    Returns a list of dicts: {"cols": [column indices], "cohesion": mean pairwise phi}.
    """
    rate = X.mean(0)
    cand = np.where((rate >= min_rate) & (rate <= max_rate))[0]
    n = len(cand)
    if n < min_size:
        return []

    C = np.nan_to_num(np.corrcoef(X[:, cand].T))
    D = 1.0 - np.clip(C, 0.0, 1.0)
    np.fill_diagonal(D, np.inf)

    members = {i: [i] for i in range(n)}
    size = np.ones(n)
    while len(members) > 1:
        i, j = divmod(int(np.argmin(D)), n)
        if D[i, j] > threshold:
            break
        # Lance-Williams update for average linkage: merge j into i
        row = (size[i] * D[i] + size[j] * D[j]) / (size[i] + size[j])
        D[i, :] = row
        D[:, i] = row
        D[i, i] = np.inf
        D[j, :] = np.inf
        D[:, j] = np.inf
        members[i] += members.pop(j)
        size[i] += size[j]

    packages = []
    for m in members.values():
        if len(m) < min_size:
            continue
        sub = C[np.ix_(m, m)]
        cohesion = (sub.sum() - len(m)) / (len(m) * (len(m) - 1))
        packages.append({"cols": [int(cand[k]) for k in m], "cohesion": float(cohesion)})
    return packages


def annotate_packages(X, packages, adopt=0.5, ignore=0.15):
    """
    For each package, measure per-deck coverage (fraction of the package's cards
    that the deck plays) and split decks into:
        adopters      coverage >= `adopt`
        non-adopters  coverage <= `ignore`
        partial       everything in between
    A clean "package" shows up as mostly adopters + non-adopters and few partials.
    Returns the packages sorted by adopter share (this order defines package numbers).
    """
    for p in packages:
        cov = X[:, p["cols"]].mean(1)
        p["coverage"] = cov
        p["adopters"] = cov >= adopt
        p["ignorers"] = cov <= ignore
    return sorted(packages, key=lambda p: -p["adopters"].mean())


def report_packages(X, cards, packages, hard=None, adopt=0.5, ignore=0.15, top=25):
    if not packages:
        print("\nNo card packages found (try a higher --pkg-threshold).\n")
        return
    rows = annotate_packages(X, packages, adopt, ignore)

    print(f"\n{'#' * 72}\nCARD PACKAGES: {len(rows)} found "
          f"(adopter = plays >= {adopt:.0%} of the package; non-adopter = <= {ignore:.0%})\n{'#' * 72}\n")

    for n, p in enumerate(rows):
        a, ig = p["adopters"], p["ignorers"]
        partial = 1.0 - a.mean() - ig.mean()
        print("=" * 72)
        print(f"PACKAGE {n}: {len(p['cols'])} cards, cohesion (avg phi) {p['cohesion']:.2f}")
        print(f"  adopters {a.mean():5.1%}  |  partial {partial:5.1%}  |  non-adopters {ig.mean():5.1%}")
        if a.any():
            print(f"  avg package coverage among adopters {p['coverage'][a].mean():.0%}, "
                  f"among non-adopters {p['coverage'][ig].mean() if ig.any() else 0:.0%}")
        if hard is not None:
            parts = []
            for k in np.unique(hard):
                parts.append(f"G{k}: {a[hard == k].mean():.0%}")
            print("  adoption by deck group:  " + "   ".join(parts))
        print("-" * 72)
        order = sorted(p["cols"], key=lambda j: -X[:, j].mean())
        for j in order[:top]:
            r_all = X[:, j].mean()
            r_ad = X[a, j].mean() if a.any() else 0.0
            r_no = X[~a, j].mean() if (~a).any() else 0.0
            print(f"  {cards[j]:<32} all decks {r_all:4.0%}   adopters {r_ad:4.0%}   others {r_no:4.0%}")
        if len(order) > top:
            print(f"  ... and {len(order) - top} more")
    print()


# --------------------------------------------------------------------------- scoring
def demo_sample_deck():
    """A deliberately messy deck for the synthetic dataset: mostly Aristocrats,
    a few Spellslinger cards, two staples missing, one card the data has never seen."""
    return (
        {f"Staple {i}" for i in range(11)}
        | {f"Sac {i}" for i in range(9)}
        | {f"Spell {i}" for i in range(3)}
        | {"Flex 1", "Flex 2", "Brand New Card"}
    )


def score_deck(deck, X, cards, packages, model=None, adopt=0.5, ignore=0.15,
               staple_rate=0.60, top=8):
    """
    Compare one decklist against the discovered structure and print:
      * which deck group it most resembles (if a mixture model is supplied)
      * for each package: played / half-built / not played, plus the missing cards
        (ranked by how often decks that DO run the package include them)
      * widely played staples it is missing
    `packages` must come from annotate_packages() so numbering matches the report.
    """
    idx = {c: i for i, c in enumerate(cards)}
    deck = set(deck)
    known = {c for c in deck if c in idx}
    unknown = sorted(deck - known)
    x = np.zeros(len(cards))
    for c in known:
        x[idx[c]] = 1.0

    print("=" * 72)
    print(f"DECK SCORE: {len(known)} cards recognized"
          + (f", {len(unknown)} not scored (rare or never seen in the data)" if unknown else ""))
    if unknown:
        print("  not scored: " + ", ".join(unknown[:10]) + (" ..." if len(unknown) > 10 else ""))
    print("=" * 72)

    if model is not None:
        pi, theta = model
        L = _log_lik_matrix(x[None, :], pi, theta)[0]
        post = np.exp(L - L.max())
        post /= post.sum()
        order = np.argsort(-post)
        print("Closest deck groups: " + "   ".join(f"G{k} {post[k]:.0%}" for k in order if post[k] >= 0.01))
        print()

    for n, p in enumerate(packages):
        cols = p["cols"]
        have = [j for j in cols if x[j] > 0]
        cov = len(have) / len(cols)
        share = p["adopters"].mean()
        # rank missing cards by how often actual adopters of the package play them
        pop = lambda j: X[p["adopters"], j].mean() if p["adopters"].any() else X[:, j].mean()
        missing = sorted((j for j in cols if x[j] == 0), key=lambda j: -pop(j))

        if cov >= adopt:
            status = "PLAYS IT"
        elif cov <= ignore:
            status = "not played"
        else:
            status = "HALF-BUILT"
        sample = ", ".join(cards[j] for j in sorted(cols, key=lambda j: -X[:, j].mean())[:3])
        print(f"Package {n} [{sample}, ...]  (adopted by {share:.0%} of decks)")
        print(f"  {status}: {len(have)}/{len(cols)} cards ({cov:.0%})")
        if status == "HALF-BUILT":
            need = int(np.ceil(adopt * len(cols))) - len(have)
            print(f"  {need} more card(s) would make this a full package; "
                  f"or cut the {len(have)} you have to avoid a diluted plan")
        if missing and status != "not played":
            print("  missing: " + ", ".join(f"{cards[j]} ({pop(j):.0%})" for j in missing[:top])
                  + (" ..." if len(missing) > top else ""))
        elif status == "not played":
            print("  (consider this a skipped option, not a gap)")
        print()

    rate = X.mean(0)
    gaps = sorted((j for j in range(len(cards)) if rate[j] > staple_rate and x[j] == 0),
                  key=lambda j: -rate[j])
    if gaps:
        print(f"Widely played cards (> {staple_rate:.0%} of decks) this deck is missing:")
        print("  " + ", ".join(f"{cards[j]} ({rate[j]:.0%})" for j in gaps[:15]))
    else:
        print("No widely played staples missing.")
    print()


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="use synthetic data")
    ap.add_argument("--decks", help="folder of .txt decklists")
    ap.add_argument("--view", choices=["decks", "packages", "both", "none"], default="both",
                    help="which analysis report(s) to print ('none' = only print --score output)")
    ap.add_argument("--score", nargs="+", metavar="DECK",
                    help="decklist file(s) to compare against the discovered groups/packages "
                         "(with --demo, use the word 'sample' for a built-in test deck)")
    ap.add_argument("--min-decks", type=int, default=5, help="ignore cards in fewer decks than this")
    ap.add_argument("--max-k", type=int, default=8, help="max deck groups to try")
    ap.add_argument("--pkg-threshold", type=float, default=0.75,
                    help="max avg-linkage distance when merging cards (lower = tighter packages)")
    ap.add_argument("--pkg-min-rate", type=float, default=0.03, help="ignore cards played in fewer decks")
    ap.add_argument("--pkg-max-rate", type=float, default=0.60, help="ignore staples played in more decks")
    ap.add_argument("--pkg-min-size", type=int, default=3)
    args = ap.parse_args()

    if args.demo:
        decks = synthetic_decks()
    elif args.decks:
        decks = load_decks(args.decks)
    else:
        ap.error("pass --demo or --decks FOLDER")

    X, cards = to_matrix(decks, args.min_decks)
    show_decks = args.view in ("decks", "both")
    show_pkgs = args.view in ("packages", "both")

    model = hard = None
    if show_decks or args.score:
        K, pi, theta, R = select_model(X, range(1, args.max_k + 1), verbose=show_decks)
        model, hard = (pi, theta), R.argmax(1)
        if show_decks:
            report(X, cards, K, pi, theta, R)

    pkgs = []
    if show_pkgs or args.score:
        pkgs = annotate_packages(X, find_packages(X, args.pkg_min_rate, args.pkg_max_rate,
                                                  args.pkg_threshold, args.pkg_min_size))
    if show_pkgs:
        report_packages(X, cards, pkgs, hard=hard)

    for spec in args.score or []:
        if spec == "sample" and args.demo:
            deck = demo_sample_deck()
        else:
            deck = parse_decklist(spec)
        print(f"\n>>> {spec}")
        score_deck(deck, X, cards, pkgs, model=model)


if __name__ == "__main__":
    main()
