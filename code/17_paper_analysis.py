"""
Step 17: Study 2 analyses for the "Approval Is Not Commitment" manuscript.

Design decisions (documented in README):
- Primary sample: all cleaned notes with complete model variables (topic-model noise
  documents are KEPT). Content is controlled with the BERTopic assignment dummies
  (36 topics, noise documents as their own level), aligned by note_id.
- Estimator: Poisson QMLE with author-clustered sandwich SE (iut_estlib.nb), year fixed
  effects (2022-2026), log exposure days, log text length, video flag, content type.
  Stage 1 = likes; Stage 2 = saves with offset log(1 + likes) ("star | like").
  Crawl batches (b1/b2/b3, relabelled; internal crawl-source names are not used) are no longer
  modelled as fixed effects in the primary spec; a check that adds them on top of the year FE
  is reported in paper_robustness_checks.csv.
- Focal cues: photo count, standardised sentiment, photo-guide staging, nearby places,
  immediacy. The location, hours, ticket, reservation and transport elements enter as controls.
- Also writes output/results/analysis_sample.csv (the complete-case sample, no text), which
  is the only input of Study 3 (step 21).

Outputs (output/results/paper_*.csv|json, analysis_sample.csv).
"""
import _tf_guard  # noqa: F401
import iut_estlib as est
est.watchdog(2400)
import json
import numpy as np
import pandas as pd

HERE = est.os.path.dirname(est.os.path.abspath(__file__))
ROOT = est.os.path.dirname(HERE)
RES = est.os.path.join(ROOT, "output", "results")
RAW = est.os.path.join(ROOT, "data", "raw", "totalDATA_camping_augmented_dedup.csv")

# Raw-data column names are Chinese; map them to English identifiers once.
ELEM_RAW = {"\u5730\u70b9": "el_location", "\u65f6\u95f4": "el_hours",
            "\u95e8\u7968\u4e0e\u4f18\u60e0\u653f\u7b56": "el_ticket",
            "\u9884\u7ea6": "el_reservation", "\u4ea4\u901a": "el_transport",
            "\u5468\u8fb9": "el_nearby"}
ELEMS = list(ELEM_RAW.values())
LOGI = [e for e in ELEMS if e != "el_nearby"]  # logistics elements used as controls
CTYPE_EN = {"\u653b\u7565": "guide", "\u60c5\u611f": "experience", "\u5176\u4ed6": "other"}

# ---------------- data ----------------
d = pd.read_csv(f"{RES}/iut_measures.csv")
corpus = pd.read_csv(f"{RES}/clean_corpus.csv", usecols=["note_id", "content"])
raw = pd.read_csv(RAW, usecols=["note_id"] + list(ELEM_RAW), low_memory=False)
raw = raw.rename(columns=ELEM_RAW).drop_duplicates("note_id")
for c in ELEMS:
    raw[c] = pd.to_numeric(raw[c], errors="coerce")
dt = pd.read_csv(f"{RES}/doc_topics.csv")
probs = np.load(f"{RES}/topic_probs.npy")
assert probs.shape[0] == len(dt), "topic_probs rows must match doc_topics rows"
P = pd.DataFrame(probs, columns=[f"tp{i}" for i in range(probs.shape[1])])
P["note_id"] = dt["note_id"].values  # row order of topic_probs == doc_topics (written together in step 02)

m = (d.merge(corpus, on="note_id", how="left")
      .merge(raw, on="note_id", how="left")
      .merge(dt[["note_id", "topic"]], on="note_id", how="left")
      .merge(P, on="note_id", how="left"))
assert len(m) == len(d) == 11018
m["ctype_en"] = m["ctype"].map(lambda v: CTYPE_EN.get(v, v if v in ("guide", "experience", "other") else "other"))
m["is_noise"] = (m["topic"] == -1).astype(int)

N_RAW = 15371
N_CLEAN = len(m)
# The complete-case sample is defined by the variables below. The columns of the retired
# luxury and logistics-index measures (luxury, high_price, ai_index, hard_ai) have no missing
# values, so dropping them from this filter leaves the sample unchanged (asserted below).
MV = ["like", "star", "pic_num", "sentiment", "photo_guide", "immediacy",
      "log_exposure", "text_len", "is_video", "ctype_en", "author_id"] + ELEMS
cc = m.dropna(subset=MV).reset_index(drop=True).copy()
assert len(cc) == 10357 and cc.groupby("batch").size().to_dict() == {"b1": 3579, "b2": 4688, "b3": 2090}
cc["log_like1"] = np.log(cc["like"].clip(lower=0) + 1)
cc["ltext"] = np.log1p(cc["text_len"])
cc["sentiment_z"] = (cc["sentiment"] - cc["sentiment"].mean()) / cc["sentiment"].std()
cc["tcat"] = np.where(cc["topic"] >= 0, "t" + cc["topic"].astype(int).astype(str), "noise")
print(f"clean {N_CLEAN} -> complete cases {len(cc)} (noise docs kept: {int(cc.is_noise.sum())})", flush=True)

LOGI_T = " + ".join(LOGI)
CTRL = "log_exposure + ltext + is_video + C(ctype_en) + C(year) + " + LOGI_T
CTRL_T = CTRL + " + C(tcat)"  # content controls: BERTopic assignment dummies (36 topics + noise)
FOCAL = ["pic_num", "sentiment_z", "photo_guide", "el_nearby", "immediacy"]
STAGES = [("approval_likes", "like", False), ("commitment_star_given_like", "star", True)]


def fit(dv, rhs, data, conv):
    return est.nb(f"{dv} ~ {rhs}", data, off="log_like1" if conv else None, quiet=True)


def rows_for(r, terms, **tag):
    out = []
    for t in terms:
        hit = est.term_ci(r, t)
        hit = [h for h in hit if h["term"] == t] or hit[:1]
        out.append({**tag, **hit[0]})
    return out


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        k = n - rank
        prev = min(prev, p[i] * n / k)
        adj[i] = prev
    return adj


manifest = {}

# ---------------- analysis sample for Study 3 (no text) ----------------
SAMPLE_COLS = ["note_id", "batch", "year", "ctype_en", "author_id", "like", "star",
               "comment", "pic_num", "sentiment", "photo_guide", "el_nearby", "immediacy",
               "el_hours", "el_location", "el_ticket", "el_reservation", "el_transport"]
cc[SAMPLE_COLS].to_csv(f"{RES}/analysis_sample.csv", index=False)

# ---------------- Table 1: years ----------------
t1 = pd.DataFrame({"year": sorted(m["year"].unique())})
t1["screened"] = t1["year"].map(m["year"].value_counts()).astype(int)
t1["complete_cases"] = (t1["year"].map(cc["year"].value_counts()).fillna(0).astype(int))
t1.loc[len(t1)] = {"year": "Total", "screened": int(t1["screened"].sum()),
                   "complete_cases": int(t1["complete_cases"].sum())}
t1.to_csv(f"{RES}/paper_t1_year.csv", index=False)

# ---------------- sample flow ----------------
flow = {"raw": N_RAW, "clean": N_CLEAN, "complete_cases": len(cc),
        "complete_cases_non_noise": int((cc.is_noise == 0).sum()),
        "noise_share_clean_pct": round(float(m.is_noise.mean() * 100), 2)}
json.dump(flow, open(f"{RES}/paper_sample_flow.json", "w"), indent=2)
manifest.update({f"flow_{k}": v for k, v in flow.items()})

# ---------------- Table 2: descriptives ----------------
DESC = ["like", "star", "pic_num", "sentiment", "photo_guide", "el_nearby", "immediacy"] + LOGI
desc = []
for fr, s in [("pooled", cc)] + [(str(y), cc[cc.year == y]) for y in sorted(cc.year.unique())]:
    for v in DESC:
        desc.append({"sample": fr, "variable": v, "n": len(s), "mean": round(s[v].mean(), 4),
                     "sd": round(s[v].std(), 4), "min": s[v].min(), "max": s[v].max()})
pd.DataFrame(desc).to_csv(f"{RES}/paper_t2_descriptives.csv", index=False)

# ---------------- correlations (Spearman) ----------------
CORR = ["like", "star", "pic_num", "sentiment", "photo_guide", "el_nearby", "immediacy"]
cc[CORR].corr(method="spearman").round(3).to_csv(f"{RES}/paper_correlations.csv")

# ---------------- Table 3: two-stage main models ----------------
rhs = " + ".join(FOCAL) + " + " + CTRL_T
t3 = []
for stage, dv, conv in STAGES:
    t3 += rows_for(fit(dv, rhs, cc, conv), FOCAL, spec="primary", stage=stage)
    t3 += rows_for(fit(dv, " + ".join(FOCAL) + " + " + CTRL, cc, conv), FOCAL, spec="no_topic_controls", stage=stage)
    t3 += rows_for(fit(dv, rhs, cc[cc.is_noise == 0], conv), FOCAL, spec="non_noise_only", stage=stage)
    print(f"  table3 {stage} done", flush=True)
t3 = pd.DataFrame(t3)
prim = t3.spec == "primary"
t3.loc[prim, "p_bh"] = bh(t3.loc[prim, "p"].values)
t3.to_csv(f"{RES}/paper_t3_two_stage.csv", index=False)

# ---------------- noise reassignment sensitivity ----------------
# Assign every noise document to its highest-probability topic and re-estimate the focal
# effects on the full complete-case sample with hard-topic fixed effects.
cc["topic_reassigned"] = np.where(cc["topic"] == -1,
                                  cc[[f"tp{i}" for i in range(probs.shape[1])]].values.argmax(axis=1),
                                  cc["topic"])
rr_rhs = " + ".join(FOCAL) + f" + {CTRL} + C(topic_reassigned)"
nr = []
for stage, dv, conv in STAGES:
    nr += rows_for(fit(dv, rr_rhs, cc, conv), FOCAL, spec="noise_reassigned_topic_FE", stage=stage)
pd.DataFrame(nr).to_csv(f"{RES}/paper_noise_reassignment.csv", index=False)

# ---------------- DV-form robustness for commitment effects ----------------
# Poisson offset (primary) vs fractional logit on saves/(saves+likes) vs OLS on
# log(1+saves) - log(1+likes); posts with zero likes and zero saves are undefined for the
# share and are dropped in the two alternative forms.
sub = cc[(cc["like"] + cc["star"]) > 0].copy()
sub["save_share"] = sub["star"] / (sub["star"] + sub["like"])
sub["log_ratio"] = np.log1p(sub["star"]) - np.log1p(sub["like"])
rhs_dv = " + ".join(FOCAL) + " + " + CTRL
dvf = []
for form in ["poisson_offset", "fractional_logit", "log_ratio_ols"]:
    if form == "poisson_offset":
        dvf += rows_for(fit("star", rhs_dv, cc, True), FOCAL, form=form)
    elif form == "fractional_logit":
        r = est.frac_logit(f"save_share ~ {rhs_dv}", sub, quiet=True)
        dvf += [{**est.term_ci(r, k, irr=False)[0], "form": form} for k in FOCAL]
    else:
        r = est.ols_cluster(f"log_ratio ~ {rhs_dv}", sub, quiet=True)
        dvf += [{**est.term_ci(r, k, irr=False)[0], "form": form} for k in FOCAL]
pd.DataFrame(dvf).to_csv(f"{RES}/paper_dv_form_robustness.csv", index=False)

# ---------------- Additional robustness checks ----------------
rv = []
# (1) free elasticity: log(1 + likes) as a regressor instead of a fixed offset
r = fit("star", "log_like1 + " + rhs, cc, False)
rv += rows_for(r, ["log_like1"] + FOCAL, check="free_elasticity", stage="commitment_star_given_like")
# (2) photo count in bands (18 is the usual platform maximum)
cc["pic_band"] = pd.cut(cc["pic_num"], [-1, 3, 6, 9, 17, 99], labels=["b0_3", "b4_6", "b7_9", "b10_17", "b18plus"])
r = fit("like", rhs.replace("pic_num", "C(pic_band, Treatment('b0_3'))"), cc, False)
rv += [{**h, "check": "photo_bands", "stage": "approval_likes"} for h in est.term_ci(r, "C(pic_band")]
# (3) author influence proxies: log number of notes by the author in the corpus and the
#     leave-one-out mean log(1 + likes) of the author's other notes (0 plus flag if none)
n_a = cc.groupby("author_id")["like"].transform("size")
sum_a = cc.groupby("author_id")["log_like1"].transform("sum")
cc["log_author_notes"] = np.log(n_a)
cc["author_single"] = (n_a == 1).astype(int)
cc["author_loo_ll"] = np.where(n_a > 1, (sum_a - cc["log_like1"]) / (n_a - 1).clip(lower=1), 0.0)
ra = rhs + " + log_author_notes + author_single + author_loo_ll"
for stage, dv, conv in STAGES:
    rv += rows_for(fit(dv, ra, cc, conv), FOCAL, check="author_proxies", stage=stage)
# (4) notes that mention camping explicitly
CAMP = "\u9732\u8425"
cc["mentions_camping"] = cc["content"].astype(str).str.contains(CAMP).astype(int)
sc = cc[cc["mentions_camping"] == 1]
for stage, dv, conv in STAGES:
    rv += rows_for(fit(dv, rhs, sc, conv), FOCAL, check="camping_mention_subset", stage=stage)
# (5) lexicon detectors instead of the annotated fields (convergent check)
NEAR_RE = "|".join(["\u5468\u8fb9", "\u9644\u8fd1", "\u987a\u8def", "\u65c1\u8fb9", "\u9694\u58c1", "\u4e00\u8def"])
STAGE_RE = "|".join(["\u62cd\u7167", "\u673a\u4f4d", "\u7a7f\u642d", "\u51fa\u7247", "\u600e\u4e48\u62cd", "\u59ff\u52bf"])
cc["lex_nearby"] = cc["content"].astype(str).str.contains(NEAR_RE).astype(int)
cc["lex_staging"] = cc["content"].astype(str).str.contains(STAGE_RE).astype(int)
r = fit("star", rhs.replace("el_nearby", "lex_nearby").replace("photo_guide", "lex_staging"), cc, True)
rv += rows_for(r, ["lex_nearby", "lex_staging"], check="lexicon_detectors", stage="commitment_star_given_like")
agree = {}
for a, b in [("el_nearby", "lex_nearby"), ("photo_guide", "lex_staging")]:
    po = float((cc[a] == cc[b]).mean())
    pa, pb = cc[a].mean(), cc[b].mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    agree[f"{a}_vs_{b}"] = {"agreement": round(po, 4), "kappa": round((po - pe) / (1 - pe), 4),
                            "share_annotated": round(float(pa), 4), "share_lexicon": round(float(pb), 4)}
manifest["lexicon_agreement"] = agree
# (6) crawl-batch fixed effects added on top of the primary year FE: shows the focal cues
# are not crawl-batch artifacts even though batches and years almost coincide by design
rb = rhs + " + C(batch)"
for stage, dv, conv in STAGES:
    rv += rows_for(fit(dv, rb, cc, conv), FOCAL, check="batch_fe", stage=stage)
manifest["camping_mention_share_by_year"] = cc.groupby("year")["mentions_camping"].mean().round(4).to_dict()
manifest["n_authors_complete_cases"] = int(cc["author_id"].nunique())
manifest["share_saves_exceed_likes"] = round(float((cc["star"] > cc["like"]).mean()), 4)
manifest["share_saves_exceed_likes_by_year"] = cc.assign(x=cc["star"] > cc["like"]).groupby("year")["x"].mean().round(4).to_dict()
manifest["content_type_counts"] = cc["ctype_en"].value_counts().to_dict()
manifest["n_zero_photo_notes"] = int((cc["pic_num"] == 0).sum())
pd.DataFrame(rv).to_csv(f"{RES}/paper_robustness_checks.csv", index=False)

# full coefficient table of the primary models (topic dummies summarised, not listed)
full = []
for stage, dv, conv in STAGES:
    r = fit(dv, rhs, cc, conv)
    for nm in r.params.index:
        if nm.startswith("C(tcat)"):
            continue
        b, se, pv = r.params[nm], r.bse[nm], r.pvalues[nm]
        full.append({"stage": stage, "term": nm, "coef": round(float(b), 4), "se": round(float(se), 4),
                     "irr": round(float(np.exp(b)), 4), "p": float(pv), "n": int(r.nobs)})
pd.DataFrame(full).to_csv(f"{RES}/paper_full_coefficients.csv", index=False)

json.dump(manifest, open(f"{RES}/paper_misc.json", "w"), indent=2, ensure_ascii=True)
print("DONE", flush=True)
