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

Python code and data support the manuscript "Persistent hierarchies of extreme-event predictability," which introduces the event-wise predictability score (EWPS) and the predictability limit $T_e^\ast$ of single extreme events. The repository covers its three systems: a network of FitzHugh-Nagumo (FHN) oscillators, the two-dimensional Kolmogorov flow, and European heatwaves.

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

The same score is applied to three systems:

| | FHN network | Kolmogorov flow | European heatwaves |
|---|---|---|---|
| Observed quantity | mean activator of the 101 units | domain-mean enstrophy | 2-m temperature at the grid points of the heatwave |
| Extreme event | excursion above 0.6 | peak above the 99th percentile | onset of a heatwave in one of five regions |
| Events | 112 | 134 | 74 |
| Main forecasts | perturbed initial states, perfect model | diffusion model Conv | FourCastNet 3 (FCN3) |
| Compared with | bred vectors, imperfect model, other amplitudes | diffusion models ConvAtt and ResAtt, filtered initial states | IFS-ENS, GenCast |
| Unit of the lead time | time unit (t.u.) | time unit (t.u.) | day |

In each of them the limits differ widely from event to event:

<img src="figures/fig1.png" width="700">

Event-wise predictability in the FHN network (A, B) and the Kolmogorov flow (C, D) (Figure 1 of the manuscript). (A, C) One event in each system. (B, D) Score of every event (rows) against the start of the forecast; black marks show the limit.

<img src="figures/fig2.png" width="700">

Event-wise predictability of the heatwaves in FCN3 (Figure 2 of the manuscript). (A) Score of every event (rows) against the start of the forecast; black ticks mark the limit, triangles limits of at least 14 days. (B) Fraction of events still predictable in each region. (C) Score of single grid points for one event. (D) Median limit of single grid points. BI, British Isles; CE, Central Europe; IP, Iberian Peninsula; MED, Mediterranean; SCA, Scandinavia.

Other ensembles and forecast models change the limits, but they keep part of the order of the events:

<img src="figures/fig3.png" width="420">

Limits of the same events in different ensembles of the FHN network (A, B), diffusion models of the Kolmogorov flow (C, D) and forecasting systems for the heatwaves (E, F) (Figure 3 of the manuscript).

## Content

### Scripts

Functions for computing the event-wise predictability score ($S_e$) and the predictability limit ($T_e^\ast$), and statistics of the limits: rank correlations, groups of events, ensemble size, Kaplan-Meier curves and log-rank test. They do not depend on the system.
* [event_score.py](scripts/event_score.py)
* [event_statistics.py](scripts/event_statistics.py)

The three systems. Each file defines a class `Events` with the interface in `event_data.py`: a catalog of events, and the scores and limits of every set of forecasts.
* [event_data.py](scripts/event_data.py)
* [fhn.py](scripts/fhn.py)
* [kolmogorov.py](scripts/kolmogorov.py)
* [heatwave.py](scripts/heatwave.py)

Functions for postprocessing and visualization: what the figures share, the figures of each system, and those that put the systems together.
* [postprocessing.py](scripts/postprocessing.py)
* [figures_fhn.py](scripts/figures_fhn.py)
* [figures_kolmogorov.py](scripts/figures_kolmogorov.py)
* [figures_heatwave.py](scripts/figures_heatwave.py)
* [figures_combined.py](scripts/figures_combined.py)

### Example

Install the requirements first: `pip install -r tests/requirements.txt`. The two driver files take about two minutes on a CPU. Results are saved in `data/datasets/results_<system>` and `data/datasets/results_figures`.

Driver file for computing the scores, the limits and all numbers of the manuscript.
* [driver_sh.sh](example/driver_sh.sh)

Driver file for reproducing Figures 1-4 in the main text of the manuscript and Figures S1-S6 in the SI Appendix.
* [driver_sh_plotting.sh](example/driver_sh_plotting.sh)

They run the following Python drivers, which can also be run one by one, in any order:

| Driver | FHN network | Kolmogorov flow | European heatwaves |
|---|---|---|---|
| `driver_scores.py` | scores and limits | scores and limits | scores and limits |
| `driver_<system>_statistics.py` | numbers, Tables S2 and S4 | numbers, Table S5 | numbers |
| `driver_heatwave_split_half.py` | | | split-half reproducibility |
| `driver_<system>_plotting.py` | Figs. 3 A-B, S2 | Figs. 3 C-D, S3, S5, S6 | Figs. 2, 3 E-F, S1, S4 |
| `driver_combined_plotting.py` | Figs. 1, 3, 4 | Figs. 1, 3, 4 | Fig. 3 |

The scores and limits of any set of forecasts are also available in Python:
```python
import sys
sys.path.append("scripts")
import fhn, kolmogorov, heatwave

fhn.Events("data/datasets").limits("bred", 0.05, 1)                   # bred ensemble, amplitude 5%, realization 1
kolmogorov.Events("data/datasets").limits("Conv", cutoff="0.30")      # filtered initial states
heatwave.Events("data/datasets").score("gencast")                     # score of every event and lead
```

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
| FHN network | [datasets/fhn](data/datasets/fhn) | [fhn_code](data/fhn_code): integration of the network, ensembles, Lyapunov time |
| Kolmogorov flow | [datasets/kolmogorov](data/datasets/kolmogorov) | [kolmogorov_code](data/kolmogorov_code): direct numerical simulation, training and forecasts of the diffusion models |
| European heatwaves | [datasets/heatwave](data/datasets/heatwave) | [heatwave_code](data/heatwave_code): download of public archives, runs of released weather models |

### Tests

The tests compare the output of the drivers with the results of the manuscript, check the functions against their definitions, and repeat short pieces of the simulations and forecasts. See [TEST_README.md](tests/TEST_README.md).

## License

The MIT license covers the code, and the data of the FHN network and the Kolmogorov flow, which were generated for the manuscript. The file [diffusion.py](data/kolmogorov_code/diffusion.py) is adapted from [autoreg-pde-diffusion](https://github.com/tum-pbs/autoreg-pde-diffusion) (MIT license, [LICENSE-ACDM](data/kolmogorov_code/LICENSE-ACDM)).

The heatwave data keep the terms of their sources. In particular, the IFS-ENS forecasts of 2019-2022 come from the TIGGE archive and are for research and education only.
