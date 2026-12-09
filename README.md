# How Measurement Drift Silently Breaks Clinical Prediction Models, and Why AUC Monitoring Cannot See It

**Author:** Junbo Qi (College of Art and Information Engineering, Dalian Polytechnic University)

## About this Repository
This repository hosts the manuscript for a controlled study on how measurement drift (e.g., unit conversions, code reassignments) silently destroys deployed clinical prediction models, and demonstrates the blind spot of standard AUC monitoring.

* **Manuscript (PDF):** [Manuscript_MeasurementDrift.pdf](./Manuscript_MeasurementDrift.pdf)

## Abstract
**Background.** Clinical prediction models are validated on a fixed data file and then deployed into a laboratory or record system whose measurement conventions are not fixed. When a unit changes, a code is reassigned or a column is reordered, the model keeps producing numbers in [0, 1] and nothing raises an error.

**Results.** Across 10,650 runs, drifting the feature the model relies on cost 0.190 AUC against 0.144 for a randomly chosen feature. The central finding concerns uniform unit conversion of every continuous feature: for logistic regression the AUC changed by +0.0000 across the five datasets whose features are all continuous, while accuracy at 0.5 fell by 0.239. In-range relabelling of a categorical field was harmful in 82% of runs yet was detected by a range check in 0% of them.

**Conclusions.** AUC is not a monitoring statistic for deployed classifiers. It is insensitive by construction to the most common real drift, and it cannot distinguish a model that still ranks correctly from one that returns a constant. Monitoring has to be two-sided: input checks catch rescaling, rank-agreement checks catch semantic recoding, and neither substitutes for the other.

**Keywords:** measurement drift; clinical prediction models; silent failure; model monitoring; AUC; dataset shift; calibration
