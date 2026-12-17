# CLAUDE.md — GRANITE / AirQ-RuleGrCEx Project

## Who I Am
- **Name**: Idriss Jairi
- **Role**: PhD researcher in AI / machine learning
- **Previous work**: Jairi et al. (2024) EAAI — "Explainable based approach for the air quality classification on the granular computing rule extraction technique" (Engineering Applications of Artificial Intelligence, Vol. 133, Article 108096). This is the direct predecessor to GRANITE.

---

## Project Overview

**GRANITE** = **GRAnule Network for Interpretable rule ExTracTion**

A novel Granular Computing algorithm for PM2.5 air quality classification. The goal is to extract interpretable classification rules from the Beijing PM2.5 dataset using a two-phase GrC approach, then benchmark it rigorously against 11 baseline classifiers.

The main notebook is **`GrC-AirQ.ipynb`**. Additional notebooks apply GRANITE to other datasets (Iris, Titanic, Mushroom, Car Evaluation, Nursery, Tic-Tac-Toe, Driving Fitness).

---

## Dataset

- **Source**: Beijing PM2.5 Data (Chen 2017), `Beijing PM2.5 Data.csv`
- **Raw**: 43,824 hourly records, Jan 2010–Dec 2014
- **After preprocessing**: ~43,000+ rows in `information_table` (after NaN drop, dedup, lag)
- **Features** (all discretised/binned):
  - `PM2.5_lagged_1_level` (3 levels)
  - `TEMP_level` (5 levels)
  - `PRES_level` (4 levels)
  - `DEWP_level` (7 levels)
  - `Iws_level` (8 levels)
  - `cbwd` (4 categories: CV, NW, NE, SE)
- **Target**: `PM2.5_level` — 3 classes: 0=Good [0–50], 1=Moderate (50–300], 2=Unhealthy (>300)

---

## GRANITE Algorithm

### Key Global Variables
```python
N_CLASSES   = 3
TARGET      = 'PM2.5_level'
FEATURES    = ['PM2.5_lagged_1_level', 'TEMP_level', 'PRES_level', 'DEWP_level', 'Iws_level', 'cbwd']
CLASS_NAMES = ['Good (0–50)', 'Moderate (51–300)', 'Unhealthy (>300)']
_MAX_ENT    = math.log10(3)   # ≈ 0.477
K           = 5               # folds in main CV (note: Iris uses K=10)
```

### Core Functions (all in `GrC-AirQ.ipynb`)
- `getFormulasGranules(columns, info_table)` — builds granule table: one row per (attr=val, extension) pair
- `getGenerality`, `getConfidence`, `getCoverage`, `getEntropy`, `getPurityScore` — populate granule metrics
- `_class_counts(granule_indices, info_table)` — helper for per-class counts
- `GranuleNetBuilding(info_table, path_conditions, qualify_fn, ...)` — recursive two-phase algorithm
- `predict(test_data, rules, sim_func)` — exact rule matching with nearest-rule fallback

### Two-Phase Algorithm
- **Phase 1**: Select qualified granules via `qualify_fn(B)`, recursively build rules for pure subsets
- **Phase 2**: Similarity loop assigns unqualified remaining objects to best-matching granule via `sim_fn`

### Qualification Variants
| Variant | Function | Key criterion |
|---------|----------|---------------|
| V1 | `qualify_v1` | entropy = 0 (pure granules only) |
| V2 | `qualify_v2` | entropy ≤ 0.5·_MAX_ENT AND confidence ≥ 0.9 |
| V3 | `qualify_v3` | purity_score ≤ 0.25·_MAX_ENT |
| V4 | `make_qualify_v4(train_data)` | WRAcc ≥ 75th percentile |
| V5 | `make_qualify_v5(train_data, min_lift=1.5)` | Lift ≥ 1.5 (**pending in notebook**) |
| V6 | `qualify_v6` | F1_rule ≥ 0.5 (**pending in notebook**) |
| V7 | `make_qualify_v7(train_data, min_conviction=1.5)` | Conviction ≥ 1.5 (**pending in notebook**) |

V4 is a factory: call `make_qualify_v4(td)` per fold. V5 and V7 are also factories. V6 takes `(B, min_f1=0.5)` with default.

### Similarity Functions (`SIM_FUNCTIONS` dict)
`sim_jaccard`, `sim_precision`, `sim_recall`, `sim_f1`, `sim_overlap`, `sim_cosine`, `sim_tversky`

### CV Loop Pattern (`QUALIFY_VARIANTS` dict)
```python
QUALIFY_VARIANTS = {
    'V1': lambda td: qualify_v1,
    'V2': lambda td: qualify_v2,
    'V3': lambda td: qualify_v3,
    'V4': lambda td: make_qualify_v4(td),
    # V5–V7 pending
}
```
Factory functions are called per fold as `qfn = make_qfn(tr)`.

### GrC Measures (Yao & Zhong 2002 formalism)
- **Generality**: g(φ) = |m(φ)| / |U|
- **Confidence / Absolute Support**: AS(ψ|φ) = a / (a+b)
- **Coverage / CV**: CV(φ→ψ) = |m(φ∩ψ)| / |m(ψ)| = Recall — confirmed by Ghiasi 2022 Eq.(7)
- **Mutual support**: ms(φ,ψ) = a/(a+b+c) = **Jaccard**
- **Independence**: ind(φ,ψ) = an/((a+b)(a+c)) = **Lift** (Yao & Zhong 2002 → theoretical grounding for V5)

---

## Notebook Structure (`GrC-AirQ.ipynb`)

| Section | Content |
|---------|---------|
| 1–9 | EDA, preprocessing, feature engineering, binning |
| 97 | GRANITE Configuration (globals) |
| 101 | GrC Functions markdown |
| 102 | `getFormulasGranules` + metric functions |
| 103 | GranuleNetBuilding markdown |
| 104 | `GranuleNetBuilding` |
| 105 | Qualify V1–V4 markdown |
| 106 | `qualify_v1/v2/v3`, `make_qualify_v4` |
| 107 | Similarity Functions markdown |
| 108 | 7 similarity functions + `SIM_FUNCTIONS` dict |
| 109 | Predict markdown |
| 110 | `_matches_rule`, `predict` |
| 111 | Run All Variants markdown |
| 112 | `_run_variant`, single 80/20 run |
| 113 | Similarity comparison markdown |
| 114 | Similarity comparison loop |
| 116 | 5-Fold CV markdown |
| 117 | K-fold CV loop (K=5, V1–V4 × 7 sim = 28 variants) |
| 119 | Statistical Comparison (Wilcoxon) |
| 122 | Baseline Classifiers (11 models) |
| 126 | Friedman + CD Diagram |
| 130 | Rule Tree Visualisation |
| 132 | Extracted Rules printout |
| 134–135 | Section 15: Iris cell (appended — remove if unneeded) |

---

## Baseline Classifiers

11 models in `BASELINES` dict:
- DT (CART), C4.5 (`C45TreeClassifier(max_leaf_nodes=50)`), FIGS (`FIGSClassifier(max_rules=30)`)
- Random Forest, Grad. Boosting, XGBoost
- LDA, MLP (64,32), SVM (RBF), k-NN (k=5), Naive Bayes (`CategoricalNB`, uses `OrdinalEncoder` output directly — no +1 needed)

---

## Pending Tasks

- [ ] Implement V5 (`make_qualify_v5`), V6 (`qualify_v6`), V7 (`make_qualify_v7`) in `GrC-AirQ.ipynb`
- [ ] Update qualify markdown cell (cell 105) from "V1–V4" to "V1–V7"
- [ ] Update "Run All Variants" cell (cell 111/112) to include V5–V7
- [ ] Update `QUALIFY_VARIANTS` dict in CV cell (cell 117) to include V5, V6, V7

### V5/V6/V7 Designs (ready to implement)
```python
def make_qualify_v5(train_data, min_lift=1.5):
    class_freq = train_data[TARGET].value_counts(normalize=True)
    def qualify_v5(B):
        B = B.copy()
        B['class_freq'] = B['max_class'].map(class_freq).fillna(1e-9)
        B['lift'] = B['max_confidence'] / B['class_freq'].replace(0, 1e-9)
        q = B[B['lift'] >= min_lift].copy()
        if len(q) == 0:
            q = B[B['lift'] >= B['lift'].quantile(0.75)].copy()
        return q.sort_values(['lift','entropy'], ascending=[False,True])
    return qualify_v5

def qualify_v6(B, min_f1=0.5):
    B = B.copy()
    B['max_coverage'] = B.apply(lambda r: r[f'coverage_{int(r["max_class"])}'], axis=1)
    denom = B['max_confidence'] + B['max_coverage']
    B['f1_rule'] = 2 * B['max_confidence'] * B['max_coverage'] / denom.replace(0, 1e-9)
    q = B[B['f1_rule'] >= min_f1].copy()
    if len(q) == 0:
        q = B[B['f1_rule'] >= B['f1_rule'].quantile(0.75)].copy()
    return q.sort_values(['f1_rule','entropy'], ascending=[False,True])

def make_qualify_v7(train_data, min_conviction=1.5):
    class_freq = train_data[TARGET].value_counts(normalize=True)
    def qualify_v7(B):
        B = B.copy()
        B['class_freq'] = B['max_class'].map(class_freq).fillna(0)
        denom = (1 - B['max_confidence']).replace(0, 1e-9)
        B['conviction'] = (1 - B['class_freq']) / denom
        cap = B.loc[B['conviction'] < 1e9, 'conviction'].max(skipna=True)
        if pd.isna(cap): cap = min_conviction
        B['conviction'] = B['conviction'].clip(upper=cap + 1)
        q = B[B['conviction'] >= min_conviction].copy()
        if len(q) == 0:
            q = B[B['conviction'] >= B['conviction'].quantile(0.75)].copy()
        return q.sort_values(['conviction','entropy'], ascending=[False,True])
    return qualify_v7
```

---

## Other Notebooks

| File | Dataset | Notes |
|------|---------|-------|
| `GrC-Iris.ipynb` | Iris (150×4, numerical) | Threshold granules for numeric features; `_eval_cond` handles `<=`/`>`/`=` |
| `GrC-CarEvaluation.ipynb` | Car Evaluation | Categorical |
| `GrC-Titanic.ipynb` | Titanic | Mixed |
| `GrC-Mushroom.ipynb` | Mushroom | Categorical |
| `GrC-Nursery.ipynb` | Nursery | Categorical |
| `GrC-TicTacToe.ipynb` | Tic-Tac-Toe | Categorical |
| `GrC-DrivingFitness.ipynb` | Driving Fitness | — |
| `GrC-Benchmark.ipynb` | Multi-dataset benchmark | — |

---

## Related Works (for LaTeX paper)

Papers analyzed and added to comparison table:

1. **khamespanah2012granular** — GrC + Dempster-Shafer for seismic vulnerability (reference row)
2. **ghiasi2022uncertainty** — GrC-ANN hybrid for pollutant dispersion (Scientific Reports 2022). **Issue**: continuous output, implicit discretisation, H∈[3,18] uninterpretable for continuous ψ, ANN breaks interpretability.
3. **ghiasi2025** — GrC for dam inflow regression (Hydrology Research 2025). **Same issue**: regression via classification rules without disclosing discretisation step.
4. **lin2002datamining** — Lin, Yao & Zadeh (2002) book "Data Mining, Rough Sets and Granular Computing". Key: Yao & Zhong define mutual support ms=Jaccard and independence ind=Lift, giving first-principles GrC grounding to GRANITE's similarity functions and V5.
5. **jairi2024explainable** — User's own 2024 EAAI paper (predecessor). 1,801 instances (~4% of corpus), 79% test acc, 73.6% mean 5-fold CV, single qualification (H=0), Jaccard only. GRANITE extends with V1–V7, 7 sim functions, full dataset, 10-fold CV, 11 baselines.

---

## Coding Preferences / Style

- Keep code cells self-contained and clean — no unnecessary comments
- Use `reset_index(drop=True)` when slicing train/test DataFrames
- Factory functions for qualify variants that need training data statistics (V4, V5, V7)
- `QUALIFY_VARIANTS` dict uses `lambda td:` pattern so factory is called per fold
- For new datasets: save/restore `FEATURES, TARGET, N_CLASSES` globals when redirecting GRANITE to another dataset in the same notebook
- Use `GaussianNB` (not `CategoricalNB`) for continuous-feature datasets
- `C45TreeClassifier(max_leaf_nodes=50)` — not `max_rules`
- `mean_test_size = len(df) / K` needed for infer µs/s calculation

## Communication Preferences

- Be direct and concise — no preamble, no "Let me..." narration
- When asked to edit the notebook, **edit the actual notebook file** — do not just show code in chat
- When asked for code "as we did for X", produce a complete working implementation, not a template
- Do not over-explain; trust that the user understands the domain

---

## Git

- **Branch**: `claude/epic-davinci-lZxKy`
- **Remote**: `jairiidriss/AirQ-RuleGrCEx-air-quality-granular-computing-classifier`
- Always push to `claude/epic-davinci-lZxKy`, never to main
