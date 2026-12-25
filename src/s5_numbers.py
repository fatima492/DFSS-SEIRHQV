"""Writes every number and table body used in the manuscript and the response: tex/numbers.tex, tex/tab_*.tex, results/numbers.json."""
import json, os, numpy as np, pandas as pd
from model import *
os.makedirs("tex", exist_ok=True); r = lambda f: pd.read_csv("results/" + f)
sy, sj, iv = (json.load(open(f"results/{f}.json")) for f in ("synthetic", "sanjuan", "interventions")); n = {}
def T(name, rows): open(f"tex/tab_{name}.tex", "w").write(" \\\\\n".join(" & ".join(map(str, x)) for x in rows) + " \\\\\n")
k_ = lambda v: f"{v:,.0f}".replace(",", "{,}"); pc = lambda v, d=0: f"{100*v:.{d}f}"
sg = lambda v, d=3: f"${v:+.{d}f}$"
# theory
KA = vec(A)[1] + vec(A)[2] + vec(A)[4] + cA[1] + cA[3]
n.update(RzeroA=f"{sy['R0_A']:.4f}", RzeroAmax=f"{sy['R0_A_max_over_supports']:.3f}", RzeroB=f"{sy['R0_B']:.2f}", ordNSFD=f"{sy['order_NSFD']:.2f}", ordRK=f"{sy['order_RK4']:.2f}", ordE=f"{sy['order_Euler']:.2f}",
         nRand=k_(sy['random_tests']['n']), nRandSub=k_(sy['random_tests']['n_R0_below_0_95']), nViol=str(sum(sy['random_tests'][q] for q in ('pos', 'bound', 'gas'))), KIA=f"{KA:.2f}", hEuler=f"{2/KA:.2f}", hRK=f"{2.785/KA:.2f}")
s = r("sensitivity.csv").set_index("parameter")
dsc = dict(beta=(r"$\widehat{\beta}$", "Transmission rate"), mu=(r"$\mu$", "Natural mortality and birth"), sigma_p=(r"$\sigma_p$", "Progression rate"), Lambda=(r"$\Lambda$", r"Recruitment (with $N=\Lambda/\mu$)"), tau1=(r"$\tau_1$", "First delay"), gamma=(r"$\widehat{\gamma}$", "Recovery rate"), eta=(r"$\widehat{\eta}$", "Hospitalization rate"), kappa=(r"$\widehat{\kappa}$", "Quarantine rate"), nu=(r"$\widehat{\nu}$", "Vaccination rate"))
fz = lambda v: "$0$" if abs(v) < 1e-9 else (sg(v) if abs(v) >= 5e-4 else f"${v*1e4:+.1f}\\times10^{{-4}}$")
fm = dict(beta="$1$", mu=r"$1-\frac{\mu}{\widehat{\nu}+\mu}-\frac{\mu}{\sigma_p+\mu}-\frac{\mu}{K_I}-\mu\tau_1$", sigma_p=r"$\mu/(\sigma_p+\mu)$", Lambda="$0$", tau1=r"$-\mu\tau_1$", gamma=r"$-\widehat{\gamma}/K_I$", eta=r"$-\widehat{\eta}/K_I$", kappa=r"$-\widehat{\kappa}/K_I$", nu=r"$-\widehat{\nu}/(\widehat{\nu}+\mu)$")
T("sens", [(*dsc[k], fm[k], fz(s.A[k]), fz(s.B[k])) for k in dsc] + [(r"$\widehat{\kappa}+\widehat{\nu}$", "Combined", "sum", sg(s.A.kappa + s.A.nu), sg(s.B.kappa + s.B.nu))])
n.update(sensNuA=sg(s.A.nu), sensKaA=sg(s.A.kappa), sensEtaA=sg(s.A.eta), sensGaB=sg(s.B.gamma), sensNuB=sg(s.B.nu), sensKaB=sg(s.B.kappa), sensMuA=sg(s.A.mu))
# schemes
d = r("schemes.csv"); rows = []
def cell(z):
    if not z.bounded: return "D"
    e = 100 * z.max_rel_err_I; return ("C" if z.nonnegative else "N") + f" ({e:.1f})" if e >= .05 else ("C" if z.nonnegative else "N") + " ($<$0.1)"
g_ = lambda st, sc, h: d[(d.set == st) & (d.scheme == sc) & (d.h == h)].iloc[0]
for h in (.1, .5, 1, 1.5, 2, 5, 10): rows.append([f"{h:g}"] + [cell(g_(st, sc, h)) for st in ("A", "B", "B, kappa=1") for sc in ("Euler", "RK4", "NSFD")])
T("schemes", rows)
n.update(errNSFDone=pc(g_("B", "NSFD", 1).max_rel_err_I), errRKone=f"{100*g_('B','RK4',1).max_rel_err_I:.2f}", errEone=pc(g_("B", "Euler", 1).max_rel_err_I, 1), errNSFDtenth=pc(g_("B", "NSFD", .1).max_rel_err_I, 1), errNSFDten=pc(g_("B", "NSFD", 10).max_rel_err_I), errNSFDfive=pc(g_("B", "NSFD", 5).max_rel_err_I))
# defuzzification
z = r("defuzz.csv"); nm = {"Centroid": r"Centroid $(l+m+n)/3$", "Mean of maxima": "Mean of maxima, $m$", "Bisector": "Bisector", "Mean alpha-cut": r"Mean $\alpha$-cut $(l+2m+n)/4$"}
rows = []
for m in list(nm) + ["alpha-cut propagation, defuzzified output"]:
    a, b = z[(z.set == "A") & (z.method == m)].iloc[0], z[(z.set == "B") & (z.method == m)].iloc[0]; p = m not in nm
    rows.append([nm.get(m, r"$\alpha$-cut propagation, then defuzzified"), f"{a.R0:.4f}", f"{a.Hmax:.1f}", f"{b.R0 + 1e-9:.2f}", k_(b.Hmax), "--" if p else f"{b.t_Hmax:.0f}", f"{100*b.attack:.0f}"])
T("defuzz", rows); al = r("alpha_B.csv"); bb = z[z.set == "B"].set_index("method").Hmax; aa = z[z.set == "A"].set_index("method").Hmax; ip = "alpha-cut propagation, defuzzified output"
n.update(HcenB=k_(bb["Centroid"]), HmomB=k_(bb["Mean of maxima"]), HpropB=k_(bb[ip]), Hratio=f"{bb[ip]/bb['Centroid']:.1f}", HspreadB=pc(1 - bb["Mean of maxima"] / bb["Centroid"]), HratioA=f"{aa[ip]/aa['Centroid']:.2f}", HsupHi=k_(al.H_hi[0]), HhalfLo=k_(al.H_lo[5]), HhalfHi=k_(al.H_hi[5]), RsupLo=f"{al.R0_lo[0]:.2f}", RsupHi=f"{al.R0_hi[0]:.2f}", RhalfLo=f"{al.R0_lo[5] + 1e-9:.2f}", RhalfHi=f"{al.R0_hi[5] + 1e-9:.2f}")
fa = sy["fuzzy_inputs_alternatives"]; ib = fa["independent beta"]; n.update(HaltInd=k_(ib["H"]), HaltIndRatio=f"{ib['H']/bb['Centroid']:.1f}", RaltLo=f"{ib['R0_support'][0]:.2f}", RaltHi=f"{ib['R0_support'][1]:.2f}", HaltR=k_(fa["R0 only"]["H"]), HaltRRatio=f"{fa['R0 only']['H']/bb['Centroid']:.1f}",
         errNSFDaligned=f"{100*sy['err_h1.5_tau10.5_NSFD']:.1f}", errRKaligned=f"{100*sy['err_h1.5_tau10.5_RK4']:.1f}", nInterior=str(sy["interior_check"]["n"] + iv["interior_check"]["n"]), nOutside=str(sy["interior_check"]["outside"] + iv["interior_check"]["outside"]))
# delays
q = r("delays.csv"); rows = []
for _, w in q.iterrows(): rows.append([r"$\tau_1$" if w.delay == "tau1" else r"$\tau_2$ ($\widehat{\nu}=0.002$)", f"{w.days:.0f}", f"{w.R0:.3f}", k_(w.Imax), f"{w.t_Imax:.0f}", k_(w.Hmax), k_(w.V) if w.delay != "tau1" else "--"])
T("delays", rows); q1 = q[q.delay == "tau1"].set_index("days")
n.update(tauPeakRed=pc(1 - q1.Imax[10] / q1.Imax[0]), tauPeakShift=f"{q1.t_Imax[10]-q1.t_Imax[0]:.0f}", tauRlo=f"{q1.R0[15]:.3f}", tauRhi=f"{q1.R0[0]:.3f}")
# San Juan
t = r("sj_tfn.csv"); wk = ["1--9", "10--18", "19--27", "28--36", "37--44", "45--52"]
T("phase", [[f"$t_{i+1}$", wk[i], f"({w.l:.3f}, {w.m:.3f}, {w.n:.3f})", f"{w.centroid:.3f}", f"{w.R_centroid:.2f}", f"[{w.R_l:.2f}, {w.R_n:.2f}]"] for i, w in t.iterrows()])
st = sj["static_tfn"]; tu = sj["tuning"]
a = r("sj_accuracy.csv"); mn = dict(dyn="DFSS, phase-indexed", stat="Static fuzzy soft set", persist="Last observed value", seasonal="Seasonal median"); rows = []
for m in mn:
    u = a[a.method == m].set_index("h"); rows.append([mn[m]] + [f"{u.logMAE[h]:.3f} [{u.lo[h]:.2f}, {u.hi[h]:.2f}]" for h in (1, 2, 4, 8)] + [f"{u.MAE[4]:.1f}", "--" if np.isnan(u.coverage[4]) else pc(u.coverage[4])])
T("acc", rows); D = r("sj_differences.csv").set_index(["h", "contrast"]); ci = lambda w: f"${w['diff']:+.3f}$ (95\\% CI ${w.lo:+.3f}$ to ${w.hi:+.3f}$)"
ac = a.set_index(["h", "method"])
n.update(difPersist=ci(D.loc[(4, "dyn-persist")]), difStatic=ci(D.loc[(4, "dyn-stat")]), difPersistEight=ci(D.loc[(8, "dyn-persist")]), impFour=pc(1 - ac.logMAE[4, "dyn"] / ac.logMAE[4, "persist"]), impEight=pc(1 - ac.logMAE[8, "dyn"] / ac.logMAE[8, "persist"]), covDyn=pc(ac.coverage[4, "dyn"]), covStat=pc(ac.coverage[4, "stat"]),
         losoDyn=f"{tu['dynamic']['loso_logMAE']:.3f}", losoStat=f"{tu['static']['loso_logMAE']:.3f}", pDyn=f"{tu['dynamic']['p']:g}", phiDyn=f"{tu['dynamic']['phi']:g}", pStat=f"{tu['static']['p']:g}", phiStat=f"{tu['static']['phi']:g}", nTrain=str(sj["n_train"]), nTest=str(sj["n_test"]),
         staticTFN=f"({st[0]:.3f}, {st[1]:.3f}, {st[2]:.3f})", RphLo=f"{t.R_centroid.min():.2f}", RphHi=f"{t.R_centroid.max():.2f}")
# risk
k = r("sj_risk.csv"); lab = {"DFSS, submitted thresholds": "Equal weights, judgment-based thresholds", "DFSS, calibrated thresholds": "Equal weights, calibrated thresholds", "Persistence class": "Current class (persistence)", "Seasonal class": "Seasonal class", "Exploratory: calibrated weights and thresholds": "Calibrated weights and thresholds$^{*}$", "Exploratory: class of the DFSS forecast": "Class of the DFSS forecast$^{*}$"}
kt, kr = k[k.part == "test"].set_index("classifier"), k[k.part == "training"].set_index("classifier")
T("risk", [[lab[c], f"{kr.QWK[c]:.3f}", f"{kt.QWK[c]:.3f} [{kt.lo[c]:.2f}, {kt.hi[c]:.2f}]", pc(kt.accuracy[c]), f"{kt.macroF1[c]:.2f}", pc(kt.sens_high[c]), pc(kt.spec_high[c])] for c in lab])
ew, et, qs = sj["exploratory_weights"], sj["exploratory_thresholds"], sj["case_quantiles"]; dd = sj["risk_diff_vs"]["exploratory forecast class minus persistence"]
cw = [str(x) for x in ew]
n.update(wOne=cw[0], wTwo=cw[1], wThree=cw[2], thOne=f"{et[0]:.2f}", thTwo=f"{et[1]:.2f}", thThree=f"{et[2]:.2f}", calThr="(" + ", ".join(f"{x:.2f}" for x in sj["thresholds"]) + ")", qFifty=f"{qs[0]:.0f}", qSev=f"{qs[1]:.0f}", qNin=f"{qs[2]:.0f}", qNf=f"{qs[3]:.0f}", rNf=f"{sj['r95']:.2f}",
         kSub=f"{kt.QWK['DFSS, submitted thresholds']:.2f}", kCal=f"{kt.QWK['DFSS, calibrated thresholds']:.2f}", kPers=f"{kt.QWK['Persistence class']:.2f}", kWt=f"{kt.QWK['Exploratory: calibrated weights and thresholds']:.2f}", kFc=f"{kt.QWK['Exploratory: class of the DFSS forecast']:.2f}", accFc=pc(kt.accuracy["Exploratory: class of the DFSS forecast"]), accPers=pc(kt.accuracy["Persistence class"]), accWt=pc(kt.accuracy["Exploratory: calibrated weights and thresholds"]),
         kFcTr=f"{kr.QWK['Exploratory: class of the DFSS forecast']:.2f}", kPersTr=f"{kr.QWK['Persistence class']:.2f}", sensFc=pc(kt.sens_high["Exploratory: class of the DFSS forecast"]), specFc=pc(kt.spec_high["Exploratory: class of the DFSS forecast"]), kFcDif=f"${dd[0]:+.3f}$ (95\\% CI ${dd[1]:+.3f}$ to ${dd[2]:+.3f}$)", nRiskTest=str(int(kt.n.iloc[0])))
w = r("sj_scores.csv"); w = w[(w.week >= "2010-04-30") & (w.week < "2011-04-29")].reset_index(drop=True); rows = []; CL = ["Low", "Moderate", "High", "Critical"]; ph = ["Pre-outbreak", "Early growth", "Peak outbreak", "Declining", "Post-peak", "Controlled"]
for i, j in enumerate((4, 13, 22, 31, 40, 48)):
    u = w.iloc[j]; ac1 = not np.isnan(u.e1); v = np.array([ew[0] * ac1, ew[1], ew[2]]); S = np.nansum(v * np.nan_to_num([u.e1, u.e2, u.e3])) / v.sum(); c = int(np.searchsorted(et, S, side="left"))
    rows.append([f"$t_{i+1}$", str(j + 1), f"{u.cases:.0f}", f"{u.e1:.2f}" if ac1 else "inactive", f"{u.e2:.2f}", f"{u.e3:.2f}", f"{S:.2f}", CL[c], CL[int(u.true)]])
T("example", rows)
# scenario
x = r("strategies.csv").set_index("strategy"); rows = []; sl = {"No intervention": "No intervention", "Baseline vaccination only (Low)": "Constant Low", "Constant Moderate": "Constant Moderate", "Constant High": "Constant High", "Vaccination only, .0025/day": r"$\widehat{\nu}=0.0025$ only", "Isolation only, .10/day": r"$\widehat{\kappa}=0.10$ only", "Triggered by Algorithm 1": "Triggered by Algorithm 1", "Triggered, 4-week delay": "Triggered, four weeks late"}
kk = lambda v: f"{v/1000:.1f}"
for m in sl: u = x.loc[m]; rows.append([sl[m], k_(u.Hmax), f"[{k_(u.Hmax_lo)}, {k_(u.Hmax_hi)}]", f"{u.t_Hmax:.0f}", kk(u.bed_days), pc(u.attack, 1), kk(u.doses), kk(u.isolation_days)])
T("strat", rows); y_ = r("dynamic_vs_constant.csv"); g = r("grid.csv").set_index(["nu", "kappa"])
R_ = lambda m: pc(x.Hmax_reduction[m])
n.update(HmaxDyn=k_(y_.Hmax[0]), tDyn=f"{y_.t_Hmax[0]:.0f}", HmaxCon=k_(y_.Hmax[1]), tCon=f"{y_.t_Hmax[1]:.0f}", HdynMore=pc(y_.Hmax[0] / y_.Hmax[1] - 1), tEarlier=f"{y_.t_Hmax[1]-y_.t_Hmax[0]:.0f}", HsLo=k_(x.Hmax_lo["No intervention"]), HsHi=k_(x.Hmax_hi["No intervention"]), bedNo=kk(x.bed_days["No intervention"]), attNo=pc(x.attack["No intervention"]),
         redVac=R_("Vaccination only, .0025/day"), redIso=R_("Isolation only, .10/day"), redHigh=R_("Constant High"), redTrig=R_("Triggered by Algorithm 1"), redTrigLate=R_("Triggered, 4-week delay"), infTrig=pc(x.infections_averted["Triggered by Algorithm 1"]), infTrigLate=pc(x.infections_averted["Triggered, 4-week delay"]), HTrig=k_(x.Hmax["Triggered by Algorithm 1"]), HTrigLate=k_(x.Hmax["Triggered, 4-week delay"]),
         doseSave=pc(1 - x.doses["Triggered by Algorithm 1"] / x.doses["Constant High"]), isoMore=f"{x.isolation_days['Triggered by Algorithm 1']/x.isolation_days['Constant High']:.1f}", HTrigHi=k_(x.Hmax_hi["Triggered by Algorithm 1"]), HTrigLo=k_(x.Hmax_lo["Triggered by Algorithm 1"]), HighH=k_(x.Hmax["Constant High"]),
         gVacHalf=k_(g.Hmax[.005, 0]), gVacTenth=k_(g.Hmax[.001, 0]), gIsoTwo=k_(g.Hmax[0, .2]), gIsoHalf=k_(g.Hmax[0, .05]), gComb=k_(g.Hmax[.001, .05]), redComb=R_("Constant Moderate"), wkClass=", ".join(map(str, iv["weeks_by_class"])), mLo=f"{min(iv['mult']):.2f}", mHi=f"{max(iv['mult']):.2f}", sha=open("ANALYSIS_PLAN.sha256").read()[:12])
open("tex/numbers.tex", "w").write("% generated by src/s5_numbers.py; do not edit\n" + "".join(f"\\newcommand{{\\x{k}}}{{{v}}}\n" for k, v in n.items()))
json.dump(n, open("results/numbers.json", "w"), indent=1)
