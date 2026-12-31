# EWPS Regression Test

This directory contains pytest-based tests for the EWPS (Event-Wise Predictability Score) repository.

## Installation

First, install the required dependencies:

```bash
pip install -r tests/requirements.txt
```

SciPy must be version 1.15 or later. Older versions compute the Wilcoxon test of tied values in another way, which changes some p-values of the paper in the second digit.

Matplotlib must be older than version 3.11. On a Mac, version 3.11 cannot draw the text of the heatwave figures in Helvetica and stops with the error `FT_Load_Glyph`. The numbers of the paper do not depend on it.

## Running the Tests

### Option 1: All tests, from the EWPS root directory
```bash
python -m pytest tests -v
```

### Option 2: Using the shell script
```bash
./tests/run_test.sh
```

### Option 3: One file or one test
```bash
python -m pytest tests/test_scores.py -v
python -m pytest tests/test_regression.py::test_limits -v
```

All tests take a few minutes on a CPU.

The tests of the codes in `data/kolmogorov_code` need KolSol and PyTorch (`pip install -r data/kolmogorov_code/requirements.txt`). They are skipped where these packages are not installed.

## Test Details

`test_regression.py` runs the drivers in `example/` on the data of the three systems, in a temporary folder, and compares their output with the results of the paper in `fixtures/`:

- the limit of every event in every run (`<system>_limits.csv`);
- all numbers of the paper (`<system>_paper_numbers.txt`, `heatwave_split_half.txt`), where each number may differ by one unit in its last digit;
- the tables of the SI Appendix as printed (`table_S2.csv`, `table_S4.csv`, `table_S5.csv`);
- the mean CRPS and score of the heatwaves in every system and lead, and the map of the median limits of single grid points (`heatwave_checks.json`);
- the figures, which must be drawn. Their content is not compared, because it depends on the fonts of the computer.

`test_scores.py` checks the functions in `scripts/event_score.py` and `scripts/event_statistics.py` on small random data, against the definitions written out one event, lead and member at a time, and against SciPy.

`test_systems.py` checks that the three systems have the same interface (`scripts/event_data.py`), and the functions of their own: footprints and ensembles of the heatwaves, initial states and spectral filter of the Kolmogorov flow.

`test_data_codes.py` runs short pieces of the codes in `data/fhn_code` and `data/kolmogorov_code`. They must detect the same events, repeat the start of the FHN record, stored FHN forecasts and a growth rate, recognize an FHN record that is not the one of the paper, and lead the Kolmogorov simulation to the stored extreme event. One step of each diffusion model must stay close to the simulation. The codes in `data/heatwave_code` need large downloads and are not tested.

`test_postprocessing.py` checks the helper functions of the figures.

## On GitHub

`.github/workflows/regression.yml` runs all tests on Linux, on every push to `main` and on every pull request. `regression-mac.yml` runs the same tests on a Mac, on every push to `main`. GitHub sometimes has no Mac free: it then cancels these jobs after about 20 minutes, although no test has failed. "Re-run failed jobs" on the page of the run starts them again.
