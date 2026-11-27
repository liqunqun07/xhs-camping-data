"""
Step 21: Study 3, fuzzy-set QCA on the complete-case sample (output/results/analysis_sample.csv).

Conditions (primary, 5, the Study 2 focal cues): PHOTO (photo count) and POS (sentiment) are
calibrated directly inside year (5/50/95 percentiles, 2022-2026); STAGE (photo guide), VICIN
(nearby places) and IMMED (immediacy) are crisp. Directional expectations follow Study 2
(IMMED -> saves per like, no IMMED expectation in the approval stage). Outcomes:
LIKES = calibrated log1p(likes); SAVE = calibrated
log((saves+1)/(likes+1)); both inside year; ~LIKES and ~SAVE are their negations.
Main analysis: n_cut = 20, consistency >= .80, PRI >= .65 (32-row truth table). Seed 20261101.
The former 4-condition solution survives as the drop_IMMED robustness spec.

Outputs (output/results/qca_*.csv|json): anchors, necessity, truth tables, solutions (with
bootstrap intervals and core/peripheral conditions), single-condition lift, permutation placebo,
specifications, content-type solutions, calibrated data (input of the R cross-check, step 22).
"""
import json
import os
import numpy as np
import pandas as pd
import qcalib as Q

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "output", "results")
rng = np.random.default_rng(20261101)

S = pd.read_csv(f"{RES}/analysis_sample.csv")
assert len(S) == 10357
# Primary condition set (5, the Study 2 focal cues); the former 4-condition solution
# survives as the drop_IMMED robustness spec.
NAMES = ["PHOTO", "POS", "STAGE", "VICIN", "IMMED"]
RAWCOL = {"PHOTO": "pic_num", "POS": "sentiment", "STAGE": "photo_guide", "VICIN": "el_nearby", "IMMED": "immediacy"}
CRISP = ["STAGE", "VICIN", "IMMED"]
DE_ALL = {"LIKES": dict(PHOTO=1, POS=1), "SAVE": dict(STAGE=0, VICIN=1, IMMED=1),
          "~LIKES": dict(PHOTO=0, POS=0), "~SAVE": dict(STAGE=1, VICIN=0, IMMED=0)}
OUTS = ["LIKES", "SAVE", "~LIKES", "~SAVE"]
PRIM = dict(n_cut=20, incl=0.80, pri_cut=0.65)
B_PERM, B_SINGLE, B_BOOT = 200, 1000, 1000


def de_list(o, names):
    return [DE_ALL[o].get(n) for n in names]


def make_data(s, anchors=(5, 50, 95), group="year"):
    s = s.reset_index(drop=True)
    g = s[group]
    M = pd.DataFrame(index=s.index)
    M["PHOTO"] = Q.calibrate_grouped(s.pic_num, g, anchors)
    M["POS"] = Q.calibrate_grouped(s.sentiment, g, anchors)
    for c in CRISP:
        M[c] = s[RAWCOL[c]].astype(float).values
    Y = {"LIKES": Q.calibrate_grouped(np.log1p(s["like"]), g, anchors),
         "SAVE": Q.calibrate_grouped(np.log((s["star"] + 1) / (s["like"] + 1)), g, anchors)}
    Y["~LIKES"] = 1 - Y["LIKES"]
    Y["~SAVE"] = 1 - Y["SAVE"]
    return s, M, Y


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    n = len(p)
    r = np.empty(n)
    r[o] = np.minimum.accumulate((p[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    return np.minimum(r, 1)


def lit(term, names, sep="*"):
    return Q.term_label(term, names, sep)


def spec_run(label, s_in, names=NAMES, anchors=(5, 50, 95), n_cut=None, incl=.80, pri_cut=.65,
             outs=("LIKES", "SAVE")):
    s2, M2, Y2 = make_data(s_in, anchors)
    nc = n_cut if n_cut is not None else max(5, int(round(0.002 * len(s2))))
    rows = []
    for k in outs:
        r = Q.solve(M2[names], Y2[k], names, nc, incl, pri_cut, de_list(k, names))
        im = r["intermediate"]
        terms = im["fit"]["terms"] if im else []
        rows.append(dict(spec=label, N=len(s2), n_cut=nc, incl=incl, pri_cut=pri_cut, outcome=k,
                         n_sufficient_rows=len(r["on_idx"]), n_paths=len(terms),
                         solution_cons=im["fit"]["sol_cons"] if im else np.nan,
                         solution_cov=im["fit"]["sol_cov"] if im else np.nan,
                         paths=" + ".join(t["label"] for t in terms),
                         vicin_in_all_paths=bool(terms) and all("VICIN" in t["label"].split(" * ") for t in terms)))
    return rows


# ---------------- calibration ----------------
S, M, Y = make_data(S)
anch = []
for v, lab, f in [("pic_num", "PHOTO", lambda x: x), ("sentiment", "POS", lambda x: x),
                  ("like", "LIKES", np.log1p), ("ratio", "SAVE", None)]:
    x = (np.log((S["star"] + 1) / (S["like"] + 1)) if v == "ratio" else f(S[v]))
    for k in sorted(S.year.unique()):
        a = np.nanpercentile(x[S.year == k], [5, 50, 95])
        anch.append(dict(variable=lab, year=k, n=int((S.year == k).sum()),
                         non_membership=a[0], crossover=a[1], full_membership=a[2]))
pd.DataFrame(anch).to_csv(f"{RES}/qca_anchors.csv", index=False)
cal = S[["note_id", "batch", "year"]].copy()
for n in NAMES:
    cal[n] = M[n].values
cal["LIKES"], cal["SAVE"] = Y["LIKES"], Y["SAVE"]
cal.to_csv(f"{RES}/qca_calibrated_data.csv", index=False)

# ---------------- necessity ----------------
nec = []
for k in OUTS:
    t = Q.necessity(M, Y[k], NAMES)
    t.insert(0, "outcome", k)
    nec.append(t)
nec = pd.concat(nec)
nec.to_csv(f"{RES}/qca_necessity.csv", index=False)
print("max necessity consistency (SAVE, LIKES):",
      nec[nec.outcome.isin(["SAVE", "LIKES"])].consistency.max().round(3), flush=True)

# ---------------- main solutions ----------------
main = {k: Q.solve(M[NAMES], Y[k], NAMES, PRIM["n_cut"], PRIM["incl"], PRIM["pri_cut"], de_list(k, NAMES))
        for k in OUTS}
for k in ["LIKES", "SAVE"]:
    tt = main[k]["tt"].copy()
    tt["configuration"] = tt.bits.apply(lambda b: "".join(map(str, b)))
    for j, n in enumerate(NAMES):
        tt[n] = tt.bits.apply(lambda b, j=j: b[j])
    tt["sufficient"] = ((tt.n >= PRIM["n_cut"]) & (tt.incl >= PRIM["incl"]) & (tt.PRI >= PRIM["pri_cut"])).astype(int)
    tt["remainder"] = (tt.n < PRIM["n_cut"]).astype(int)
    tt.drop(columns="bits").to_csv(f"{RES}/qca_truth_table_{k.lower()}.csv", index=False)


def boot_ci(fit, y, Mx, names):
    T = [Q.term_membership(t["term"], Mx, names) for t in fit["terms"]]
    cs, cv = np.empty((B_BOOT, len(T))), np.empty((B_BOOT, len(T)))
    sc, sv = np.empty(B_BOOT), np.empty(B_BOOT)
    for b in range(B_BOOT):
        idx = rng.integers(0, len(y), len(y))
        yb = y[idx]
        Tb = [t[idx] for t in T]
        for i, t in enumerate(Tb):
            cs[b, i], cv[b, i] = Q.cons(t, yb), Q.cov(t, yb)
        U = np.maximum.reduce(Tb)
        sc[b], sv[b] = Q.cons(U, yb), Q.cov(U, yb)
    return (np.percentile(cs, [2.5, 97.5], 0), np.percentile(cv, [2.5, 97.5], 0),
            np.percentile(sc, [2.5, 97.5]), np.percentile(sv, [2.5, 97.5]))


def solution_rows(outcome, r, spec, Mx, Yx, names, with_boot=True):
    rows = []
    for typ in ["complex", "parsimonious", "intermediate"]:
        sol = r[typ]
        if not sol:
            rows.append(dict(spec=spec, outcome=outcome, solution_type=typ, path="(none)"))
            continue
        f = sol["fit"]
        ci = boot_ci(f, Yx, Mx, names) if (with_boot and typ == "intermediate") else None
        for i, t in enumerate(f["terms"]):
            row = dict(spec=spec, outcome=outcome, solution_type=typ, path=t["label"], cons=t["cons"],
                       PRI=t["PRI"], raw_coverage=t["raw_cov"], unique_coverage=t["uniq_cov"],
                       solution_cons=f["sol_cons"], solution_cov=f["sol_cov"], solution_pri=f["sol_pri"],
                       n_models=f["n_models"])
            if ci:
                row.update(cons_ci_lo=ci[0][0, i], cons_ci_hi=ci[0][1, i], cov_ci_lo=ci[1][0, i], cov_ci_hi=ci[1][1, i])
            if typ == "intermediate":
                core = Q.core_peripheral(t["term"], [p for p in r["parsimonious"]["terms"]] if r["parsimonious"] else [])
                row["core"] = " ".join(("" if t["term"][j] == 1 else "~") + names[j] for j in sorted(core))
                row["peripheral"] = " ".join(("" if t["term"][j] == 1 else "~") + names[j]
                                             for j in range(len(names)) if t["term"][j] != "-" and j not in core)
            rows.append(row)
        if ci:
            rows.append(dict(spec=spec, outcome=outcome, solution_type=typ, path="SOLUTION",
                             solution_cons=f["sol_cons"], solution_cov=f["sol_cov"], solution_pri=f["sol_pri"],
                             cons_ci_lo=ci[2][0], cons_ci_hi=ci[2][1], cov_ci_lo=ci[3][0], cov_ci_hi=ci[3][1]))
    return rows


sol_rows = []
for k in OUTS:
    sol_rows += solution_rows(k, main[k], "primary", M, Y[k], NAMES)
    r = main[k]
    print(k, "sufficient rows", len(r["on_idx"]),
          "intermediate paths", len(r["intermediate"]["terms"]) if r["intermediate"] else 0, flush=True)
# exploratory solution for approval with PRI relaxed to .50
for k in ["LIKES", "SAVE"]:
    r50 = Q.solve(M[NAMES], Y[k], NAMES, PRIM["n_cut"], PRIM["incl"], 0.50, de_list(k, NAMES))
    sol_rows += solution_rows(k, r50, "exploratory_PRI_0.50", M, Y[k], NAMES)
sol = pd.DataFrame(sol_rows)
sol.to_csv(f"{RES}/qca_solutions.csv", index=False)

# ---------------- single-condition sufficiency vs within-year permutation ----------------
g_arr = S.year.values
groups_idx = [np.where(g_arr == g)[0] for g in np.unique(g_arr)]


def shuffled(y):
    out = y.copy()
    for i in groups_idx:
        out[i] = rng.permutation(y[i])
    return out


lits = [(n, 1) for n in NAMES] + [(n, 0) for n in NAMES]
rows = []
for k in ["LIKES", "SAVE"]:
    y = Y[k]
    Xs = [M[n].values if p == 1 else 1 - M[n].values for n, p in lits]
    nulls = np.empty((B_SINGLE, len(lits)))
    for b in range(B_SINGLE):
        ys = shuffled(y)
        for i, X in enumerate(Xs):
            nulls[b, i] = np.minimum(X, ys).sum() / X.sum()
    for i, (n, p) in enumerate(lits):
        obs = np.minimum(Xs[i], y).sum() / Xs[i].sum()
        nl = nulls[:, i]
        pg, pl = (1 + (nl >= obs).sum()) / (B_SINGLE + 1), (1 + (nl <= obs).sum()) / (B_SINGLE + 1)
        rows.append(dict(outcome=k, condition=n if p else "~" + n, consistency=obs, null_mean=nl.mean(),
                         lift=obs - nl.mean(), null_lo=np.percentile(nl, 2.5), null_hi=np.percentile(nl, 97.5),
                         p_greater=pg, p_less=pl, p_two=min(1, 2 * min(pg, pl))))
st = pd.DataFrame(rows)
st["q_two_bh"] = np.nan
for k in ["LIKES", "SAVE"]:
    ix = st.outcome == k
    st.loc[ix, "q_two_bh"] = bh(st.loc[ix, "p_two"].values)
st.to_csv(f"{RES}/qca_single_condition_lift.csv", index=False)

# ---------------- whole-pipeline permutation placebo ----------------
K = len(NAMES)
A = M[NAMES].values.astype(np.float32)
R = np.ones((len(S), 2 ** K), dtype=np.float32)
for idx in range(2 ** K):
    for j in range(K):
        b = (idx >> (K - 1 - j)) & 1
        R[:, idx] = np.minimum(R[:, idx], A[:, j] if b else 1 - A[:, j])
msum = R.sum(0)
ok0 = (R > 0.5).sum(0) >= PRIM["n_cut"]


def fast_rows(y):
    y = y.astype(np.float32)
    mn = np.minimum(R, y[:, None]).sum(0)
    both = np.minimum(np.minimum(R, y[:, None]), (1 - y)[:, None]).sum(0)
    return mn / np.maximum(msum, 1e-9), (mn - both) / np.maximum(msum - both, 1e-9)


def pipeline_stats(k, y):
    inc, pr = fast_rows(y)
    on = (inc >= PRIM["incl"]) & (pr >= PRIM["pri_cut"]) & ok0
    d = dict(n_sufficient_rows=int(on.sum()), max_row_consistency=float(np.max(np.where(ok0, inc, 0))),
             solution_cov=0.0, n_paths=0)
    if on.sum() > 0:
        r = Q.solve(M[NAMES], y, NAMES, PRIM["n_cut"], PRIM["incl"], PRIM["pri_cut"], de_list(k, NAMES))
        if r["intermediate"]:
            d["solution_cov"] = r["intermediate"]["fit"]["sol_cov"]
            d["n_paths"] = len(r["intermediate"]["terms"])
    return d


perm_rows, perm_sum = [], {}
for k in ["LIKES", "SAVE"]:
    obs = pipeline_stats(k, Y[k])
    perm_rows.append(dict(outcome=k, perm=0, **obs))
    nul = []
    for b in range(1, B_PERM + 1):
        d = pipeline_stats(k, shuffled(Y[k]))
        perm_rows.append(dict(outcome=k, perm=b, **d))
        nul.append(d)
    nd = pd.DataFrame(nul)
    perm_sum[k] = dict(observed=obs, null_mean_sufficient_rows=float(nd.n_sufficient_rows.mean()),
                       null_share_with_any_sufficient_row=float((nd.n_sufficient_rows > 0).mean()),
                       p_sufficient_rows=float(((nd.n_sufficient_rows >= obs["n_sufficient_rows"]).sum() + 1) / (B_PERM + 1)),
                       p_solution_cov=float(((nd.solution_cov >= obs["solution_cov"]).sum() + 1) / (B_PERM + 1)),
                       p_max_row_consistency=float(((nd.max_row_consistency >= obs["max_row_consistency"]).sum() + 1) / (B_PERM + 1)))
    print("PERM", k, perm_sum[k], flush=True)
pd.DataFrame(perm_rows).to_csv(f"{RES}/qca_permutation.csv", index=False)
json.dump(perm_sum, open(f"{RES}/qca_permutation_summary.json", "w"), indent=2)

# ---------------- alternative specifications ----------------
specs = []
specs += spec_run("primary", S, n_cut=20)
specs += spec_run("anchors_10_50_90", S, anchors=(10, 50, 90), n_cut=20)
for nc in [10, 30, 50]:
    specs += spec_run(f"n_cut_{nc}", S, n_cut=nc)
for ic in [.75, .85]:
    specs += spec_run(f"consistency_{ic}", S, incl=ic, n_cut=20)
for pc in [.50, .75]:
    specs += spec_run(f"PRI_{pc}", S, pri_cut=pc, n_cut=20)
for n in NAMES:
    specs += spec_run(f"drop_{n}", S, names=[x for x in NAMES if x != n], n_cut=20)
pd.DataFrame(specs).to_csv(f"{RES}/qca_specs.csv", index=False)

# ---------------- subsample solutions: content types ----------------
rep = []
strata = [("content_guide", S[S.ctype_en == "guide"]), ("content_experience", S[S.ctype_en == "experience"])]
for lab, ss in strata:
    rep += spec_run(lab, ss)
    s2, M2, Y2 = make_data(ss)
    for k in ["LIKES", "SAVE"]:
        im = main[k]["intermediate"]
        if not im:
            continue
        for t in im["fit"]["terms"]:
            mem = Q.term_membership(t["term"], M, NAMES)
            ix = S.note_id.isin(ss.note_id).values
            rep.append(dict(spec=lab, outcome=k, kind="pooled_path_in_stratum", paths=t["label"],
                            N=int(ix.sum()), solution_cons=Q.cons(mem[ix], Y[k][ix]),
                            solution_cov=Q.cov(mem[ix], Y[k][ix]), n_sufficient_rows=int((mem[ix] > .5).sum())))
pd.DataFrame(rep).to_csv(f"{RES}/qca_content_type_solutions.csv", index=False)

# ---------------- summary json ----------------
summ = {"N": len(S), "seed": 20261101, "primary": PRIM,
        "save_intermediate": [dict(path=t["label"], cons=t["cons"], raw_cov=t["raw_cov"])
                              for t in (main["SAVE"]["intermediate"]["fit"]["terms"] if main["SAVE"]["intermediate"] else [])],
        "save_solution_cons": main["SAVE"]["intermediate"]["fit"]["sol_cons"] if main["SAVE"]["intermediate"] else None,
        "save_solution_cov": main["SAVE"]["intermediate"]["fit"]["sol_cov"] if main["SAVE"]["intermediate"] else None,
        "likes_sufficient_rows": len(main["LIKES"]["on_idx"])}
json.dump(summ, open(f"{RES}/qca_summary.json", "w"), indent=2)
print(json.dumps(summ, indent=1), flush=True)
print("DONE", flush=True)
