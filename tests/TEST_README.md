# EWPS Regression Test

This directory contains pytest-based tests for the EWPS (Event-Wise Predictability Score) repository.

## Installation

First, install the required dependencies:

```bash
pip install -r tests/requirements.txt
```

SciPy must be version 1.15 or later. Older versions compute the Wilcoxon test of tied values in another way, which changes some p-values of the paper in the second digit.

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

`test_regression.py` runs the drivers in `example/` on the heatwave data, in a temporary folder, and compares their output with the results of the paper in `fixtures/`:

- the mean CRPS and the mean score of every system and lead (`heatwave_checks.json`);
- the limit of every event in every system (`heatwave_limits.csv`);
- the map of the median limits of single grid points (`heatwave_checks.json`);
- all heatwave numbers of the paper (`heatwave_paper_numbers.txt`, `heatwave_split_half.txt`), where each number may differ by one unit in its last digit;
- the figures, which must be drawn. Their content is not compared, because it depends on the fonts of the computer.

`test_idealized_regression.py` does the same for the FHN network and the Kolmogorov flow:

- the limit of every event in every run (`fhn_limits.csv`, `kolmogorov_limits.csv`);
- the numbers and tables of the paper (`idealized_paper_values.json`), after rounding to the printed digits. The bounds of bootstrap intervals may differ by one unit in their last digit, because they depend on the random resamples;
- the figures, which must be drawn.

`test_idealized_codes.py` checks the functions of the two systems, and runs short pieces of the simulation and forecast codes in `data/fhn_code` and `data/kolmogorov_code`. They must detect the same events, repeat stored FHN forecasts and a growth rate, and lead the Kolmogorov simulation to the stored extreme event. One step of each diffusion model must stay close to the simulation.

`test_scores.py` checks the functions in `scripts/event_score.py` and `scripts/event_statistics.py` on small random data, against the definitions written out one event, lead and member at a time, and against SciPy.

`test_postprocessing.py` checks the footprints, the ensembles and the helper functions of the figures.

## On GitHub

`.github/workflows/regression.yml` runs all tests on Linux, on every push to `main` and on every pull request. `regression-mac.yml` runs the same tests on a Mac, on every push to `main`. GitHub sometimes has no Mac free: it then cancels these jobs after about 20 minutes, although no test has failed. "Re-run failed jobs" on the page of the run starts them again.
