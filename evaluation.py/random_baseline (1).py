#!/usr/bin/env python3
"""
random_baseline.py
------------------
The RANDOM BASELINE (negative control / lower bracket).

Generates HEA-like compositions with NO learning and NO phase knowledge:
    * pick a random number of elements k (drawn from the training data's
      element-count distribution, so it is structurally HEA-like);
    * pick k random elements from the palette;
    * assign random fractions (Dirichlet) that sum to 1.

Because it ignores the requested phase entirely, it is the floor every real
generator must clear. Its role in the results:

    - FEASIBILITY: random mixes mostly FAIL the physics filter -> shows the
      filter is meaningful and that structured generators are far more feasible.
    - VEC SEPARATION: the negative control. Since generation ignores phase, the
      VEC of "FCC-requested" and "BCC-requested" random sets is statistically
      IDENTICAL (gap ~ 0). That is the proof that the CVAE's / convex-hull's VEC
      separation is real signal, not an artefact of the palette.
    - NOVELTY: trivially ~100%. Paired with terrible feasibility, this exposes
      why novelty ALONE is a worthless metric.

Output schema matches cvae.py / convex_hull.py, so evaluate.py consumes it
directly for a three-way comparison (random < CVAE ? < convex-hull).

Usage
    python random_baseline.py --train HEA_features.csv --palette palette.json \
        --outdir rand_out --n-per-phase 1000
"""

from __future__ import annotations
import argparse
import json
import os
import numpy as np
import pandas as pd

try:
    import physics
    _VEC = physics.VEC
except Exception:
    _VEC = {"Al": 3, "Ti": 4, "V": 5, "Cr": 6, "Mn": 7, "Fe": 8, "Co": 9,
            "Ni": 10, "Cu": 11, "Zn": 12, "Zr": 4, "Nb": 5, "Mo": 6, "Hf": 4,
            "Ta": 5, "W": 6, "Si": 4, "C": 4, "Mg": 2}

PHASE_ORDER = ["FCC", "BCC", "FCC+BCC", "Im"]


def random_compositions(n, n_elem_pool, k_choices, alpha, rng):
    """n random k-element compositions over a palette of size n_elem_pool."""
    out = np.zeros((n, n_elem_pool))
    for i in range(n):
        k = int(rng.choice(k_choices))
        k = max(2, min(k, n_elem_pool))
        els = rng.choice(n_elem_pool, size=k, replace=False)
        out[i, els] = rng.dirichlet(np.full(k, alpha))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Random-composition baseline sampler.")
    ap.add_argument("--train", required=True)
    ap.add_argument("--palette", required=True)
    ap.add_argument("--outdir", default="rand_out")
    ap.add_argument("--n-per-phase", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=1.0,
                    help="Dirichlet concentration for fractions (1=uniform simplex)")
    ap.add_argument("--phases", nargs="*", default=PHASE_ORDER)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.RandomState(args.seed)

    pal = json.load(open(args.palette))
    palette, fc = pal["palette"], pal["frac_columns"]
    train = pd.read_csv(args.train)
    vec_vec = np.array([_VEC[e] for e in palette], dtype="float64")

    # element-count distribution from the data (so k is HEA-realistic)
    k_choices = train["n_elem_parsed"].dropna().astype(int).to_numpy()
    if len(k_choices) == 0:
        k_choices = np.arange(4, 7)

    print("=" * 62)
    print(f"RANDOM BASELINE  (n_per_phase={args.n_per_phase}, alpha={args.alpha}, "
          f"k~data: {int(k_choices.min())}-{int(k_choices.max())})")
    print("=" * 62)
    print("  (generation ignores phase -> VEC should NOT separate by phase)")

    rows = []
    for ph in args.phases:
        gen = random_compositions(args.n_per_phase, len(palette), k_choices, args.alpha, rng)
        vec_gen = gen @ vec_vec
        print(f"  {ph:<8}: generated={len(gen)}  mean_VEC={vec_gen.mean():5.2f}")
        for i in range(len(gen)):
            row = {"requested_phase": ph, "vec_recomputed": float(vec_gen[i])}
            row.update({f"frac_{e}": float(gen[i, j]) for j, e in enumerate(palette)})
            rows.append(row)

    out = pd.DataFrame(rows)
    path = os.path.join(args.outdir, "generated_random.csv")
    out.to_csv(path, index=False)
    fcc = out.loc[out.requested_phase == "FCC", "vec_recomputed"].mean()
    bcc = out.loc[out.requested_phase == "BCC", "vec_recomputed"].mean()
    print("-" * 62)
    print(f"  VEC gap FCC-BCC = {fcc - bcc:+.2f}  (expect ~0: no phase conditioning)")
    print(f"  wrote {len(out)} compositions -> {path}")
    print("  Feed to evaluate.py for the three-way comparison vs CVAE and convex-hull.")
    print("=" * 62)


if __name__ == "__main__":
    main()
