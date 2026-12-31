<a href="https://www.mathexlab.com/software/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="EWPS, a MathEXLab package" height="72">
  </picture>
</a>

# EWPS: Event-Wise Predictability Score ($S_e$)
![Paper](https://img.shields.io/badge/paper-in%20preparation-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/YuxuanYang0129/EWPS/blob/main/LICENSE)
[![Tests](https://img.shields.io/github/actions/workflow/status/YuxuanYang0129/EWPS/regression.yml?branch=main&label=tests)](https://github.com/YuxuanYang0129/EWPS/actions/workflows/regression.yml)

*A Python library that estimates how far ahead each single extreme event can be predicted, from the error of ensemble forecasts that start earlier and earlier before it.*

---

Python code supports the manuscript "Persistent hierarchies of extreme-event predictability," which introduces the event-wise predictability score (EWPS) and the predictability limit $T_e^\ast$ of single extreme events.

The repository contains the code and data for the three systems of the manuscript: a network of FitzHugh-Nagumo (FHN) oscillators, the two-dimensional Kolmogorov flow, and European heatwaves.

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

The limits differ widely among the events of one system. In the two idealized systems, the FHN network and the Kolmogorov flow, the events are extremes of one observable of the whole system:

<img src="figures/fig1_event_scores.png" width="700">

Event-wise predictability in the FHN network (A, B) and the Kolmogorov flow (C, D) (Figure 1 of the manuscript). (A, C) One event in each system. (B, D) Score of every event (rows) against the start of the forecast; black marks show the limit.

For the 74 European heatwaves of 2019-2025, the limits in FourCastNet 3 (FCN3) range from 4 days to at least 14 days, with a median of 8 days:

<img src="figures/fig2_heatwave_scores.png" width="700">

Event-wise predictability of the heatwaves in FCN3 (Figure 2 of the manuscript). (A) Score of every event (rows) against the start of the forecast; black ticks mark the limit, triangles limits of at least 14 days. (B) Fraction of events still predictable in each region. (C) Score of single grid points for one event. (D) Median limit of single grid points. BI, British Isles; CE, Central Europe; IP, Iberian Peninsula; MED, Mediterranean; SCA, Scandinavia.

## Content

### Scripts

Functions for computing the event-wise predictability score ($S_e$) and the predictability limit ($T_e^\ast$). They do not depend on the system.
* [event_score.py](scripts/event_score.py)

Statistics of the limits: ensemble size, Kaplan-Meier curves, log-rank test, rank correlations, and comparison of the events with the lowest and highest limits.
* [event_statistics.py](scripts/event_statistics.py)

Events, ensembles and limits of each system. The file of the Kolmogorov flow also has the spectral filter and the refilling of the removed scales.
* [fhn.py](scripts/fhn.py)
* [kolmogorov.py](scripts/kolmogorov.py)
* [heatwave.py](scripts/heatwave.py)

Functions for postprocessing and visualization, for the heatwaves and for the two idealized systems.
* [postprocessing.py](scripts/postprocessing.py)
* [postprocessing_idealized.py](scripts/postprocessing_idealized.py)

### Example

Install the requirements first: `pip install -r tests/requirements.txt`. The two driver files take about two minutes on a CPU. Results are saved in `data/datasets/results_<system>`, and every system also has its own Python drivers, for example [driver_fhn.py](example/driver_fhn.py).

Driver file for computing the scores, the limits and the statistics of all three systems.
* [driver_sh.sh](example/driver_sh.sh)

Driver file for reproducing Figures 1-4 in the main text of the manuscript and Figures S1-S6 in the SI Appendix.
* [driver_sh_plotting.sh](example/driver_sh_plotting.sh)

| Manuscript | Driver in `example` | Output in `data/datasets` |
|---|---|---|
| Fig. 1, Fig. 3 A-D, Fig. 4 | `driver_fhn_kolmogorov_plotting.py` | `results_fhn_kolmogorov/figures` |
| Fig. 2, Fig. 3 E and F, Figs. S1 and S4 | `driver_heatwave_plotting.py` | `results_heatwave/figures` |
| Fig. S2 | `driver_fhn_plotting.py` | `results_fhn/figures` |
| Figs. S3, S5 and S6 | `driver_kolmogorov_plotting.py` | `results_kolmogorov/figures` |
| FHN numbers, Tables S2 and S4 | `driver_fhn_statistics.py` | `results_fhn` |
| Kolmogorov numbers, Table S5 | `driver_kolmogorov_statistics.py` | `results_kolmogorov` |
| Heatwave numbers | `driver_heatwave_statistics.py`, `driver_heatwave_split_half.py` | `results_heatwave` |

<img src="figures/fig3abcd_ensembles_models.png" width="500">

Limits of the same events in three ensembles of the FHN network (A, B) and in three diffusion models of the Kolmogorov flow (C, D) (Figure 3 A-D of the manuscript).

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

All data that enter the results are in folder [datasets](data/datasets), and the Python scripts that produced them are in folder [data](data). See [DATA_README.md](data/DATA_README.md) for the content of the files, the cost of the scripts and the sources.

| System | Data | Scripts that produced them |
|---|---|---|
| FHN network | [datasets/fhn](data/datasets/fhn): record of the observable, events, scores of all ensembles, states before each event | [fhn_code](data/fhn_code): integration of the network, ensembles, Lyapunov time |
| Kolmogorov flow | [datasets/kolmogorov](data/datasets/kolmogorov): record of the enstrophy, events, forecast members, initial states, weights of the three diffusion models | [kolmogorov_code](data/kolmogorov_code): direct numerical simulation, training and forecasts of the diffusion models |
| European heatwaves | [datasets/heatwave](data/datasets/heatwave): FCN3, IFS-ENS and GenCast members at the grid points of each heatwave, ERA5 values, thresholds, reference scores | [heatwave_code](data/heatwave_code): download of the public archives, runs of the released models |

The velocity fields of the full Kolmogorov simulation (49 GB) and of the training simulation are not included. The states needed to repeat the forecasts of the manuscript are.

The MIT license covers the code and the data of the FHN network and the Kolmogorov flow, which were generated for the manuscript. The file [diffusion.py](data/kolmogorov_code/diffusion.py) is adapted from [autoreg-pde-diffusion](https://github.com/tum-pbs/autoreg-pde-diffusion) (MIT license, [LICENSE-ACDM](data/kolmogorov_code/LICENSE-ACDM)), and the simulations use [KolSol](https://github.com/MagriLab/KolSol). The heatwave data keep the terms of their sources. In particular, the IFS-ENS forecasts of 2019-2022 come from the TIGGE archive and are for research and education only.
