#!/usr/bin/env python3
"""
run_all.py
----------
One-command orchestration of the whole HEA generative pipeline, in the correct,
loop-free order:

    1. clean.py            raw xlsx/csv        -> clean CSV
    2. features.py         clean CSV           -> HEA_features.csv + palette.json
    3. physics.py          HEA_features.csv    -> HEA_features_physics.csv
                           (oracle-ready descriptors; single source of truth)
    4. oracle.py           physics features    -> trained oracle (+ CV, physics check)
    5. cvae.py             features + palette  -> generated_compositions.csv
    6. evaluate.py         CVAE output         -> results + figures (with oracle)
    7. convex_hull.py      baseline (fallback) -> + evaluate.py
    8. random_baseline.py  baseline (floor)    -> + evaluate.py

Steps 4 and 5 need xgboost and torch respectively. If they are not installed,
use --skip-oracle / --skip-cvae to run everything else (the baselines still run
and evaluate).

Usage
    python run_all.py --raw HEA_Phase_Dataset_v1d_raw.csv
    python run_all.py --raw ... --skip-oracle --skip-cvae     # baselines only
"""

from __future__ import annotations
import argparse
import os
import subprocess
import sys


def run(cmd: list[str], desc: str) -> None:
    print("\n" + "#" * 68)
    print(f"# {desc}")
    print("#   $ " + " ".join(cmd))
    print("#" * 68)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        print(f"\n!! stage failed: {desc} (exit {r.returncode}).")
        print("   Fix the error above and re-run. Nothing downstream has run.")
        sys.exit(r.returncode)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the whole HEA pipeline.")
    ap.add_argument("--raw", required=True, help="raw dataset CSV")
    ap.add_argument("--workdir", default=".", help="where inputs live / outputs go")
    ap.add_argument("--python", default=sys.executable, help="python interpreter")
    ap.add_argument("--skip-oracle", action="store_true", help="skip XGBoost oracle")
    ap.add_argument("--skip-cvae", action="store_true", help="skip PyTorch CVAE")
    ap.add_argument("--skip-baselines", action="store_true")
    args = ap.parse_args()

    py = args.python
    W = args.workdir
    p = lambda *xs: os.path.join(W, *xs)

    clean = p("HEA_clean.csv")
    feats = p("HEA_features.csv")
    palette = p("palette.json")
    phys = p("HEA_features_physics.csv")
    oracle_dir = p("oracle_out")
    oracle_model = p("oracle_out", "oracle_xgb.json")
    cvae_dir = p("cvae_out")
    gen_cvae = p("cvae_out", "generated_compositions.csv")

    # 1) clean
    run([py, "clean.py", "--input", args.raw, "--output", clean], "1/8  Clean raw dataset")
    # 2) features (CVAE view + palette)
    run([py, "features.py", "--input", clean, "--output", feats, "--palette-out", palette],
        "2/8  Feature engineering (fractions + palette)")
    # 3) physics -> oracle-ready descriptors
    run([py, "physics.py", "--emit-features", feats, "--palette", palette, "--out", phys],
        "3/8  Emit oracle-ready physics descriptors")

    # 4) oracle
    if not args.skip_oracle:
        run([py, "oracle.py", "--input", phys, "--outdir", oracle_dir],
            "4/8  Train + validate oracle (XGBoost)")
    else:
        print("\n-- skipping oracle (4/8) --")

    # 5) CVAE
    if not args.skip_cvae:
        run([py, "cvae.py", "--input", feats, "--palette", palette, "--outdir", cvae_dir],
            "5/8  Train CVAE + generate + diversity go/no-go")
    else:
        print("\n-- skipping CVAE (5/8) --")

    # 6) evaluate CVAE output
    if not args.skip_cvae:
        cmd = [py, "evaluate.py", "--generated", gen_cvae, "--train", feats,
               "--palette", palette, "--outdir", p("eval_cvae")]
        if not args.skip_oracle and os.path.exists(oracle_model):
            cmd += ["--oracle", oracle_model]
        run(cmd, "6/8  Evaluate CVAE (physics filter + validation + metrics)")
    else:
        print("\n-- skipping CVAE evaluation (6/8) --")

    # 7 + 8) baselines
    if not args.skip_baselines:
        run([py, "convex_hull.py", "--train", feats, "--palette", palette,
             "--outdir", p("ch_out")], "7/8  Convex-hull baseline (fallback)")
        cmd = [py, "evaluate.py", "--generated", p("ch_out", "generated_convexhull.csv"),
               "--train", feats, "--palette", palette, "--outdir", p("eval_ch")]
        if not args.skip_oracle and os.path.exists(oracle_model):
            cmd += ["--oracle", oracle_model]
        run(cmd, "7/8  Evaluate convex-hull baseline")

        run([py, "random_baseline.py", "--train", feats, "--palette", palette,
             "--outdir", p("rand_out")], "8/8  Random baseline (floor)")
        cmd = [py, "evaluate.py", "--generated", p("rand_out", "generated_random.csv"),
               "--train", feats, "--palette", palette, "--outdir", p("eval_rand")]
        if not args.skip_oracle and os.path.exists(oracle_model):
            cmd += ["--oracle", oracle_model]
        run(cmd, "8/8  Evaluate random baseline")

    print("\n" + "=" * 68)
    print("PIPELINE COMPLETE.")
    print("  Compare the three evaluation_report.json files:")
    print("    eval_rand/  (random floor)  <  eval_cvae/  (CVAE)  ?<  eval_ch/ (convex-hull)")
    print("  If cvae_out/ printed COLLAPSE-RISK for a class, regenerate it with:")
    print("    python convex_hull.py --phases <CLASS> ...   (contingency plan)")
    print("=" * 68)


if __name__ == "__main__":
    main()
