# How measurement drift silently breaks clinical prediction models

Models are validated on a fixed extract and then run for years against a laboratory or
record system whose conventions are not fixed.

> **Status.** Manuscript in preparation. This work has not yet been peer reviewed. The repository is published so that the claims can be checked and the analysis re-run before submission.

## Result

Uniform rescaling of every continuous feature, restricted to the five datasets whose
features are all continuous, where the linear model's invariance is exact:

| Model | Loss in AUC | Loss in accuracy at 0.5 |
|---|---|---|
| Logistic regression | **+0.0000** | **+0.239** |
| RBF kernel logistic regression | +0.276 | +0.186 |
| Gaussian naive Bayes | +0.366 | +0.155 |
| Decision tree | +0.360 | +0.287 |
| Random forest | +0.417 | +0.303 |

For a linear model with fixed standardisation, a uniform rescaling is an increasing
affine transform of the decision score, so the ranking - and therefore the AUC - is
preserved exactly. The probability scale is not, and at a fixed threshold the
classifier returns a constant.

## Reproduce

```bash
pip install -r requirements.txt
python experiment.py      # 10,650 runs, about five minutes, single core
python analyse.py         # tables and figures
```

NumPy only. The classifiers are implemented directly so that the preprocessing applied
to each condition is explicit in the source.

## Layout

```
core.py        dataset loaders, five classifiers, standardisation
experiment.py  drift operators, six label-free monitors, null calibration, driver
analyse.py     tables and figures
charts.py      a small Pillow chart helper
data/          the nine datasets exactly as downloaded
results/       the per-run table and the aggregates
manuscript/    the manuscript
```

## What the monitors catch, and what they miss

Input KS and PSI detect rescaling at 86-100% but also fire on about half of the changes
that do no harm. The range check is blind by construction to in-range recoding: that
failure was harmful in 82% of runs and was flagged by a range check in none of them.
No single monitor dominates.

## Limitations

Small, old, tabular datasets; synthetic drift operators modelled on real events; alarm
rates calibrated within one site and therefore optimistic.

## Citation and license

See `CITATION.cff`. Each dataset retains its original terms; please cite the UCI
repository entries as well. Code is MIT.
