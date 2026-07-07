# HEA Phase-Conditioned Generative Design — Pipeline

A phase-conditioned Conditional VAE (CVAE) that designs high-entropy alloy (HEA)
compositions to order, with a gradient-boosted phase classifier ("oracle"), a
verified physics feasibility filter, and two baselines for honest comparison.

**Framing (read this first).** This is a *computational proof-of-concept* that
reproduces a published approach (VAE inverse design of single-phase HEAs, e.g.
arXiv:2409.06740) and adds a **model-free physical validation** (does the
generator obey the VEC rule and the intermetallic thermodynamic signature?).
On ~565 usable rows it is **not** a novel-alloy-discovery engine, and should not
be presented as one.

---

## 1. Requirements

```
python >= 3.10
pandas numpy scikit-learn matplotlib      # core (all stages)
xgboost                                    # oracle.py
torch                                      # cvae.py
shap                                       # optional, oracle physics check
openpyxl                                   # only if reading .xlsx directly
```
Install: `pip install pandas numpy scikit-learn matplotlib xgboost torch shap`

---

## 2. Files

| Script | Role |
|---|---|
| `clean.py` | Raw dataset → clean CSV (label unification, dedup, NaN handling) |
| `features.py` | Clean CSV → `HEA_features.csv` (19 `frac_*` columns) + `palette.json` |
| `physics.py` | **Single source of truth** for descriptors + Yang-Zhang feasibility. Emits oracle-ready features; verifies against the dataset |
| `oracle.py` | XGBoost phase classifier: family-held-out CV + physics check (SHAP) |
| `cvae.py` | The generator: phase-conditioned CVAE (softmax decoder, KL annealing, free bits) + diversity go/no-go |
| `evaluate.py` | Physics filter + model-free validation figures + novelty/diversity + oracle conditional-consistency |
| `convex_hull.py` | Baseline **and** fallback: blends of real alloys per phase |
| `random_baseline.py` | Baseline floor / negative control: phase-agnostic random compositions |
| `run_all.py` | Runs the whole pipeline in order |

---

## 3. Data flow

```
raw ─clean.py─► HEA_clean.csv ─features.py─► HEA_features.csv (+ palette.json)
                                                    │
                        ┌───────────────────────────┼─────────────────────────┐
                        ▼                            ▼                         ▼
             physics.py --emit-features      cvae.py (generator)      convex_hull.py / random_baseline.py
                        │                            │                         │
                        ▼                            ▼                         ▼
        HEA_features_physics.csv          generated_compositions.csv    generated_*.csv
                        │                            │                         │
                     oracle.py ──────────────► evaluate.py ◄────────────────────┘
                     (trained model)          (filter + validation + metrics + figures)
```

**Why `physics.py --emit-features` exists:** the dataset's `elect_diff` uses an
electronegativity scale we could not reproduce. To avoid train/serve skew, the
oracle is trained on descriptors recomputed by `physics.py` — the *same*
function used to score generated compositions. Always train the oracle on
`HEA_features_physics.csv`, **not** on the original `HEA_features.csv`.

---

## 4. Run it

### One command
```bash
python run_all.py --raw HEA_Phase_Dataset_v1d_raw.csv
# baselines only (no xgboost / torch installed yet):
python run_all.py --raw HEA_Phase_Dataset_v1d_raw.csv --skip-oracle --skip-cvae
```
Run it from the folder containing all the scripts (they import `physics.py`).

### Manual (same order)
```bash
python clean.py     --input HEA_Phase_Dataset_v1d_raw.csv --output HEA_clean.csv
python features.py  --input HEA_clean.csv --output HEA_features.csv --palette-out palette.json
python physics.py   --emit-features HEA_features.csv --palette palette.json --out HEA_features_physics.csv
python oracle.py    --input HEA_features_physics.csv --outdir oracle_out
python cvae.py      --input HEA_features.csv --palette palette.json --outdir cvae_out
python evaluate.py  --generated cvae_out/generated_compositions.csv --train HEA_features.csv \
                    --palette palette.json --oracle oracle_out/oracle_xgb.json --outdir eval_cvae
# baselines
python convex_hull.py     --train HEA_features.csv --palette palette.json --outdir ch_out
python evaluate.py        --generated ch_out/generated_convexhull.csv --train HEA_features.csv \
                          --palette palette.json --oracle oracle_out/oracle_xgb.json --outdir eval_ch
python random_baseline.py --train HEA_features.csv --palette palette.json --outdir rand_out
python evaluate.py        --generated rand_out/generated_random.csv --train HEA_features.csv \
                          --palette palette.json --oracle oracle_out/oracle_xgb.json --outdir eval_rand
```

### Verify the physics anytime
```bash
python physics.py --verify HEA_features.csv --palette palette.json
# expect: VEC 0.994, delta 0.87, dSmix 0.93, dHmix 0.967 (519/565 covered)
```

---

## 5. The one decision point: the CVAE diversity go/no-go

`cvae.py` prints a per-class verdict (`OK` / `COLLAPSE-RISK`) after generating.

* **All `OK`** → proceed; the CVAE is your primary generator.
* **A class flags `COLLAPSE-RISK`** (most likely `FCC+BCC`, only 59 rows) →
  regenerate *that class* with the convex-hull fallback and use it in place of
  the CVAE for that class:
  ```bash
  python convex_hull.py --phases "FCC+BCC" --train HEA_features.csv --palette palette.json --outdir ch_fill
  ```
* **Everything collapses** → use the convex-hull sampler for all classes and
  report honestly. The project still ships complete.

---

## 6. Reading the results — the three-way comparison

Compare the three `evaluation_report.json` files. Expected ordering:

```
random (floor)   <   CVAE   ?≤   convex-hull (interpolation)
```

* **VEC separation** is the headline. Random ≈ 0 gap (negative control); CVAE and
  convex-hull ≈ 2–3. This proves the separation is real signal, not a palette
  artefact.
* **Feasibility**: random ~15 %; convex-hull 65–99 %; CVAE should be high too.
* **Novelty must be read next to feasibility** — random scores ~100 % novelty
  and is garbage. Novelty alone means nothing.
* **The CVAE earns its place only if it beats the convex hull on something** —
  diversity, coverage, or reaching under-sampled regions. If it does not, say so;
  that is an honest result.

`Im` is expected to *fail* the solid-solution feasibility filter (it is
intermetallic) and to sit at more negative ΔH_mix / higher δ — that is the second
model-free validation, not a bug.

---

## 7. Verified accuracy (physics module vs dataset)

| Descriptor | corr | note |
|---|---|---|
| VEC | 0.994 | — |
| ΔH_mix | 0.967 | on 519/565 alloys the binary matrix covers |
| ΔS_mix | 0.93 | — |
| δ | 0.87 | different radii convention; fine for a coarse gate |
| elect_diff | — | dataset scale not reproducible → oracle uses physics.py's version consistently |

---

## 8. Honest caveats

* `oracle.py` and `cvae.py` were validated by logic/stand-ins, not executed in
  the authoring environment (no xgboost/torch offline). Expect a possible minor
  version tweak on first run; the SHAP block in `oracle.py` is failure-isolated.
* The real dataset is **574 unique rows** (846 exact duplicates collapsed), not
  ~1500. Usable single-phase-ish counts: BCC 208, Im 213, FCC 85, FCC+BCC 59.
* 46 alloys have NaN ΔH_mix (an element pair absent from the binary matrix);
  XGBoost handles NaN natively.
* Present as computational proof-of-concept + method-free physical validation,
  reproducing prior work — not novel alloy discovery.
```
