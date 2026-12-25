# Analysis plan - SASC-D-26-00448, revision 1
Written before any script read a case count. Only the file headers, row counts and metadata of the CDC/NOAA files had been read.

## Data
San Juan-Carolina-Caguas MSA, Puerto Rico, weekly laboratory-positive dengue cases (CDC/NOAA Dengue Forecasting Project, commit 6ab36c9, CC BY 4.0).
Training: `san_juan_training_data.csv`, seasons 1990/91-2008/09. Test: seasons 2009/10-2012/13 of `san_juan_testing_data.csv` (the project's own split).
Test seasons are used once, after every tuning choice is fixed on training seasons.

## A. Estimating the time-indexed fuzzy transmission parameter
1. Weekly cases (floor 0.5), 3-week centred mean truncated at the last available week, linear to daily onsets J(t).
2. Model inversion in reported-case units: E = J/sigma_p; I from dI = J - K_I I; inflow F = dE + sigma_p E = b s(t-tau1) I(t-tau1); s is the remaining susceptible share, reset to 1 each season, depleted by F/(p N).
   Fixed: 1/sigma_p = 5.9 d, tau1 = 10 d, K_I = 1/4.5 per day; no vaccination or quarantine (neither was in use), so nu and kappa are inactive.
3. Six phases by season week: 1-9, 10-18, 19-27, 28-36, 37-44, 45-52. b(season, phase) = sum F(t+tau1) / sum s I.
4. Phase TFN = (10th, 50th, 90th percentile) across training seasons. Static comparator: one TFN pooled over all phases.
## B. Forecasts
From origin week w only data up to w are used. b(t) = centroid(phase TFN) * (recent b / phase centroid over the recent window)^phi, recent window = last 4 estimable weeks. Envelope: l and n in place of the centroid.
Tuned by leave-one-season-out on training, minimising log-MAE at 4 weeks: p in {.005,.01,.02,.05,.1,1}, phi in {0,.25,.5,.75,1}; separately for the static comparator.
Comparators: static FSS, last observed value (persistence), training median of the target season week.
Metrics at 1, 2, 4, 8 weeks: MAE of log(1+cases) (primary, 4 weeks), MAE of cases, envelope coverage. 95% intervals: moving-block bootstrap, 13-week blocks, 2000 draws.
H1: dynamic < static at 4 weeks. H2: dynamic < persistence at 4 weeks.
## C. Risk classifier
Target: mean weekly cases of the next 4 weeks, classed by training quantiles .50/.75/.90 (Low, Moderate, High, Critical).
Score = weighted mean, over active indicators (equal weights), of critical memberships in [0,1]:
 e1 recent transmission: 0 at R=1, 1 at training 95th percentile; inactive when the last 4 weeks have < 20 cases.
 e2 current burden, log(1+mean of last 4 weeks): 0 at training median, 1 at training 95th percentile.
 e3 anticipated transmission: phase centroid 4 weeks ahead, 0 at lowest phase, 1 at highest.
Thresholds: the submitted (.20,.45,.70), and a grid calibrated on training (step .05, maximising quadratic weighted kappa).
Comparators: persistence class (class of last-4-week mean), seasonal class (training median of target weeks).
Metrics: quadratic weighted kappa (primary), accuracy, macro-F1, sensitivity/specificity for High or Critical. H3: calibrated classifier > both comparators.
## D. Synthetic experiments (no outcome data)
Benchmark set A (submitted values) and dengue set B (literature). Schemes Euler, RK4, NSFD; h in {.1,.5,1,1.5,2,5,10}; reference RK4 at h=.001. Defuzzifiers: centroid, mean of maxima, bisector, mean alpha-cut, and full alpha-cut propagation (11 levels, vertices). Delay sweeps tau1 in {0,5,8,10,12,15}, tau2 in {0,14,28,42}. Intervention grid: nu, kappa; static against risk-triggered.
All results are reported whatever their direction. Deviations go to DEVIATIONS.md.
