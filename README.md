<a href="https://www.mathexlab.com/software/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="EWPS, a MathEXLab package" height="72">
  </picture>
</a>

# EWPS: Event-Wise Predictability Score ($S_e$)
![Paper](https://img.shields.io/badge/paper-in%20preparation-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/YuxuanYang0129/ewps/blob/main/LICENSE)
[![Tests](https://img.shields.io/github/actions/workflow/status/YuxuanYang0129/ewps/regression.yml?branch=main&label=tests)](https://github.com/YuxuanYang0129/ewps/actions/workflows/regression.yml)

*A Python library that estimates how far ahead each single extreme event can be predicted, from the error of ensemble forecasts that start earlier and earlier before it.*

---

Python code supports the manuscript "Persistent hierarchies of extreme-event predictability," which introduces the event-wise predictability score (EWPS) and the predictability limit $T_e^\ast$ of single extreme events.

This repository contains the part of the manuscript on European heatwaves. The other two systems of the manuscript are not included yet.

Citation to the paper:
```
@unpublished{yang2026persistent,
  title={Persistent hierarchies of extreme-event predictability},
  author={Yang, Yuxuan and Dong, Chenyu and Mengaldo, Gianmarco},
  year={2026},
  note={Manuscript in preparation}
}
```

## Introduction

The predictability of a system is often summarized by one horizon or by the average skill of its forecasts. These averages can hide large differences from one extreme event to the next. The event-wise predictability score measures the predictability of each event on its own. An event $e$ is forecast by ensembles that start at increasing lead times $T$ before it, and the fair continuous ranked probability score (CRPS) of these ensembles is compared with a reference:

```math
S_e(T) = 1 - \frac{\sum_i w_i \, \mathrm{CRPS}_{\mathrm{fair}}(F_{e,i,T}, \, y_{e,i})}{\sum_i w_i \, \mathrm{CRPS}(F_i^{\mathrm{clim}}, \, q_i)}
```

Here $F_{e,i,T}$ is the ensemble forecast and $y_{e,i}$ the observed value at point $i$ of the event, $w_i$ is the weight of the point, $F_i^{\mathrm{clim}}$ is the climatological distribution, and $q_i$ is the threshold of an extreme. The reference is thus the error of climatology for an event that only just reaches the threshold. It does not depend on how strong the event turned out to be. An event that is described by one number has a single point.

A perfect forecast has $S_e = 1$. At $S_e \leq 0$ the forecast is no better than the reference. The predictability limit $T_e^\ast$ is the last lead time before the first $S_e(T) \leq 0$.

For the 74 European heatwaves of 2019-2025, the limits in FourCastNet 3 (FCN3) range from 4 days to at least 14 days, with a median of 8 days:

<img src="figures/fig2_heatwave_scores.png" width="700">

Event-wise predictability of the heatwaves in FCN3 (Figure 2 of the manuscript). (A) Score of every event (rows) against the start of the forecast; black ticks mark the limit, triangles limits of at least 14 days. (B) Fraction of events still predictable in each region. (C) Score of single grid points for one event. (D) Median limit of single grid points. BI, British Isles; CE, Central Europe; IP, Iberian Peninsula; MED, Mediterranean; SCA, Scandinavia.

## Content

### Scripts

Functions for computing the event-wise predictability score ($S_e$) and the predictability limit ($T_e^\ast$). They do not depend on the system.
* [event_score.py](scripts/event_score.py)

Statistics of the limits: ensemble size, Kaplan-Meier curves, log-rank test and rank correlations.
* [event_statistics.py](scripts/event_statistics.py)

Regions, footprints and ensembles of the heatwaves.
* [heatwave.py](scripts/heatwave.py)

Functions for postprocessing and visualization.
* [postprocessing.py](scripts/postprocessing.py)

### Example

Install the requirements first: `pip install -r tests/requirements.txt`. The two driver files take about one minute on one CPU core. Results are saved in `data/datasets/results_heatwave`.

Driver file for computing the scores, the limits and all heatwave numbers of the manuscript.
* [driver_sh.sh](example/driver_sh.sh)

Driver file for reproducing Figure 2 and Figure 3 E and F in the main text of the manuscript, and Figures S1 and S4 in the SI Appendix.
* [driver_sh_plotting.sh](example/driver_sh_plotting.sh)

<img src="figures/fig3ef_heatwave_systems.png" width="500">

Limits of the same heatwaves in three forecasting systems (Figure 3 E and F of the manuscript).

To score other events, pass the ensemble and the observed values to the library. The data here are random numbers:
```python
import sys
import numpy as np
sys.path.append("scripts")
import event_score as es

rng = np.random.default_rng(0)
obs = rng.normal(2, 0.3, 5)                                  # observed values of 5 events
error = np.linspace(0.2, 3, 10)[:, None, None]               # forecast error, growing over 10 leads
ens = obs + error * (rng.normal(size=(10, 50, 5)) + rng.normal(size=(10, 1, 5)))  # (lead, member, event)
ref = np.full(5, 0.9)                                        # reference score of each event

S = es.compute_score(es.compute_crps(ens, obs), ref)         # (event, lead)
T, at_least = es.compute_limit(S)                            # limits; True where S stays positive at all leads
```

### Data

All forecast values that enter the heatwave results are in folder [datasets/heatwave](data/datasets/heatwave): the members of the FCN3, IFS-ENS and GenCast ensembles at the grid points of each heatwave, and the ERA5 values, thresholds and reference scores. The Python scripts that produced them from public archives and models are in folder [heatwave_code](data/heatwave_code). See [DATA_README.md](data/DATA_README.md) for the content of the files and the sources.

The MIT license covers the code. The data keep the terms of their sources. In particular, the IFS-ENS forecasts of 2019-2022 come from the TIGGE archive and are for research and education only.
