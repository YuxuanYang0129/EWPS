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

All tests take about one minute on one CPU core.

## Test Details

`test_regression.py` runs the drivers in `example/` on the heatwave data, in a temporary folder, and compares their output with the results of the paper in `fixtures/`:

- the mean CRPS and the mean score of every system and lead (`heatwave_checks.json`);
- the limit of every event in every system (`heatwave_limits.csv`);
- the map of the median limits of single grid points (`heatwave_checks.json`);
- all heatwave numbers of the paper (`heatwave_paper_numbers.txt`, `heatwave_split_half.txt`), where each number may differ by one unit in its last digit;
- the figures, which must be drawn. Their content is not compared, because it depends on the fonts of the computer.

`test_scores.py` checks the functions in `scripts/event_score.py` and `scripts/event_statistics.py` on small random data, against the definitions written out one event, lead and member at a time, and against SciPy.

`test_postprocessing.py` checks the footprints, the ensembles and the helper functions of the figures.

## On GitHub

`.github/workflows/regression.yml` runs all tests on Linux, on every push to `main` and on every pull request. `regression-mac.yml` runs the same tests on a Mac, on every push to `main`. GitHub sometimes has no Mac free: it then cancels these jobs after about 20 minutes, although no test has failed. "Re-run failed jobs" on the page of the run starts them again.
