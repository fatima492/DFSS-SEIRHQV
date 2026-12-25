# DFSS-SEIRHQV: dynamic fuzzy soft set based dengue model

Data, code and results for the article

> F. Razaq, M. Saeed, M. S. Habib, M. Ullah. *Dynamic fuzzy soft set based SEIRHQV epidemic model with time-dependent uncertainty.* Submitted to Systems and Soft Computing (SASC-D-26-00448, revision 1).

The code solves a delay differential model with susceptible, exposed, infected, recovered, hospitalized, quarantined and vaccinated classes, estimates phase-specific fuzzy transmission rates from dengue surveillance in San Juan, Puerto Rico, tests forecasts and risk classes on four later seasons, and simulates vaccination and quarantine in a hypothetical city.

## Run it

Get the files from https://github.com/fatima492/DFSS-SEIRHQV (*Code > Download ZIP*, then unpack) or from the `Reproducibility.zip` of the submission. You need 64-bit Python 3.11 or newer. A full run takes one to two minutes.

**Windows, VS Code**
1. Install Python from python.org and the *Python* extension of VS Code (for the notebook also the *Jupyter* extension).
2. Choose *File > Open Folder* and open this folder, the one that contains `run_all.py`.
3. Choose *Terminal > New Terminal* and enter these lines one by one:

```
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run_all.py
```

**Linux, macOS**

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_all.py
```

The run ends with `done: 130 numbers in the paper, 0 differ`.

To use the *Run* button of VS Code, first press Ctrl+Shift+P, choose *Python: Select Interpreter* and pick the one in `.venv`. The files in `src` can then also be run one at a time; each uses the output of the earlier ones, which is already in `results`.

**Notebook.** Open `Reproduce_Results.ipynb` in VS Code, click *Select Kernel* at the top right, choose *Python Environments* and pick `.venv`, then choose *Run All*. The saved output shows the main tables and all figures, also without a run.

## Content

| File | Content |
|---|---|
| ANALYSIS_PLAN.md, .sha256 | Plan written before any case count was read, and its hash |
| DEVIATIONS.md | What was changed afterwards and why |
| Reproduce_Results.ipynb | The same run as a notebook for VS Code, with tables and figures |
| run_all.py | Runs everything and compares the result with the numbers in the paper |
| expected_numbers.json | The numbers printed in the paper |
| src/model.py | Model, Euler / RK4 / NSFD schemes, fuzzy numbers, parameter sets A and B |
| src/s1_synthetic.py | Sensitivity, scheme comparison, defuzzification, delays, tests of the theorems |
| src/s2_sanjuan.py | Estimation, forecasts and risk classes with San Juan surveillance |
| src/s3_interventions.py | Scenarios in the hypothetical city |
| src/s4_figures.py, src/s5_numbers.py | All figures; the numbers and table bodies of the paper |
| data/ | CDC/NOAA Dengue Forecasting Project, unmodified |
| results/, figures/, tex/ | Output |

| Paper | Produced from |
|---|---|
| Table 6, Fig. 3 | results/sensitivity.csv |
| Table 7, Fig. 6 | results/schemes.csv |
| Table 8, Fig. 7 | results/defuzz.csv, alpha_B.csv |
| Table 9, Fig. 8 | results/delays.csv |
| Table 10 | results/sj_scores.csv |
| Table 12, Fig. 9 | results/sj_tfn.csv |
| Table 13, Fig. 10 | results/sj_accuracy.csv, sj_differences.csv, sj_by_season.csv |
| Table 14, Fig. 11 | results/sj_risk.csv, sj_scores.csv |
| Table 16, Fig. 12 | results/strategies.csv, grid.csv, triggered_timeline.csv |

The numbers in the names of the files in `figures` are not the figure numbers of the paper.

## Data and license

The files in `data` come from the [Dengue Forecasting Project](https://github.com/cdcepi/dengue-forecasting-project-2015) (commit 6ab36c9; Puerto Rico Department of Health and Centers for Disease Control and Prevention) and are licensed under CC BY 4.0.
