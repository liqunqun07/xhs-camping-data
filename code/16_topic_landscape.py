"""
Step 16: topic landscape descriptives (feeds Section 4.1 and Figures 4-5).

Describes the frozen BERTopic layer (36 experience topics + noise) over time and provides
the coordinates for the topic-map and 36-to-8-family dendrogram figures: year x family
shares, chi-square tests of family composition across years, top user hashtags per year,
UMAP 2-D coordinates, per-topic centroids and the average-linkage clustering of the
embedding-space topic centroids.

Inputs (read-only):
- output/results/clean_corpus.csv    (note_id, content) - 11,018 notes; row order of embeddings.npy
- output/results/embeddings.npy      (11,018 x 384, bge-small-zh-v1.5)
- output/results/doc_topics.csv      (note_id, topic)   - frozen BERTopic assignments
- output/results/family_map.csv      (topic, family, family_en)
- output/results/topic_names.csv     (topic, name_en, ...)
- output/results/analysis_sample.csv (note_id, year, ...) - the 10,357-note analytic sample
- data/raw/totalDATA_camping_augmented_dedup.csv (note_id, keywords)

Outputs (output/results/):
- paper_topic_year_share.csv    : year x family_en shares (%) of assigned-topic notes in the
                                  analytic sample + n
- paper_topic_year_tests.csv    : chi-square tests of family composition (overall family x year
                                  and each year vs the rest)
- paper_topic_year_keywords.csv : top 10 user hashtags per year (year, keyword, n, share)
- paper_topic_umap.csv          : UMAP 2-D coordinates for all 11,018 notes
                                  (note_id, x, y, topic, family_en, in_analytic_sample)
- paper_topic_centroids.csv     : per-topic centroids in UMAP space
                                  (topic, name_en, family_en, x, y, n_notes)
- paper_topic_linkage.csv       : average-linkage clustering (cosine) of the L2-normalised
                                  embedding-space topic centroids - scipy linkage matrix
                                  (c1, c2, dist, size), then a second block with the leaf
                                  order (topic, name_en, family_en, leaf_order)

Deterministic: the only stochastic step (UMAP) is seeded (random_state=42, which pins UMAP
to one thread), so repeated runs produce identical files.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import _tf_guard  # noqa: F401
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist
from scipy.stats import chi2_contingency
from umap import UMAP

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "output", "results")
RAW = os.path.join(ROOT, "data", "raw", "totalDATA_camping_augmented_dedup.csv")
KEYWORD_SPLIT_RE = r"[,，、 ]"

corpus = pd.read_csv(f"{RES}/clean_corpus.csv", dtype={"note_id": str}, usecols=["note_id"])
emb = np.load(f"{RES}/embeddings.npy")
dt = pd.read_csv(f"{RES}/doc_topics.csv", dtype={"note_id": str}, usecols=["note_id", "topic"])
fam = pd.read_csv(f"{RES}/family_map.csv", usecols=["topic", "family_en"])
tnames = pd.read_csv(f"{RES}/topic_names.csv", usecols=["topic", "name_en", "family_en"])
sample = pd.read_csv(f"{RES}/analysis_sample.csv", dtype={"note_id": str}, usecols=["note_id", "year"])
assert len(corpus) == emb.shape[0] == len(dt) == 11018, "corpus, embeddings and doc_topics must cover the 11,018 cleaned notes"

# docs preserves the corpus row order, so the embedding matrix aligns by position.
docs = corpus.merge(dt, on="note_id", how="left")
assert docs["note_id"].tolist() == corpus["note_id"].tolist()
assert docs["topic"].notna().all()
in_sample = set(sample["note_id"])
docs["in_analytic_sample"] = docs["note_id"].isin(in_sample).astype(int)
docs["family_en"] = docs["topic"].map(lambda t: fam.loc[fam.topic == t, "family_en"].iloc[0] if t >= 0 else "noise")

# ---------------- 1) year x family shares (analytic sample, assigned topics only) ----------------
ana = sample[["note_id", "year"]].merge(docs[["note_id", "topic", "family_en"]], on="note_id")
ana = ana[ana["topic"] >= 0]
fams = sorted(ana["family_en"].unique())
ct = pd.crosstab(ana["year"], ana["family_en"])[fams]
share = ct.copy()
share["n"] = ct.sum(axis=1)
for f in fams:
    share[f] = (ct[f] / share["n"] * 100).round(1)
share = share.reset_index().rename(columns={"year": "year"})
share = share[["year", "n"] + fams]
share.to_csv(f"{RES}/paper_topic_year_share.csv", index=False)

# ---------------- 2) chi-square tests of family composition ----------------
tests = []
chi2, p, dof, _ = chi2_contingency(ct.values)
tests.append({"test": "family_x_year_overall", "chi2": round(float(chi2), 2), "dof": int(dof),
              "p": float(p), "n": int(ct.values.sum())})
for y in sorted(ct.index):
    rest = ct.drop(index=y).sum(axis=0).values
    tab = np.vstack([ct.loc[y].values, rest])
    chi2, p, dof, _ = chi2_contingency(tab)
    tests.append({"test": f"year_{y}_vs_rest", "chi2": round(float(chi2), 2), "dof": int(dof),
                  "p": float(p), "n": int(tab.sum())})
pd.DataFrame(tests).to_csv(f"{RES}/paper_topic_year_tests.csv", index=False)

# ---------------- 3) top user hashtags per year (analytic sample) ----------------
raw = pd.read_csv(RAW, dtype=str, usecols=["note_id", "keywords"])
raw = raw[raw["note_id"].isin(in_sample)].copy()
raw["year"] = raw["note_id"].map(sample.set_index("note_id")["year"])
raw["kw"] = raw["keywords"].fillna("").str.split(KEYWORD_SPLIT_RE).map(
    lambda toks: [t.strip() for t in toks if t.strip()])
raw["has_kw"] = raw["kw"].map(len) > 0
denom = raw[raw["has_kw"]].groupby("year").size()
exploded = raw[raw["has_kw"]].explode("kw")
counts = exploded.groupby(["year", "kw"]).size().reset_index(name="n")
counts = counts.sort_values(["year", "n", "kw"], ascending=[True, False, True])
counts = counts.groupby("year", group_keys=False).head(10)
counts["share"] = counts.apply(lambda r: round(r["n"] / denom[r["year"]] * 100, 1), axis=1)
kw_out = counts.rename(columns={"kw": "keyword"})[["year", "keyword", "n", "share"]]
kw_out.to_csv(f"{RES}/paper_topic_year_keywords.csv", index=False)

# ---------------- 4) UMAP 2-D coordinates for all notes ----------------
u2 = UMAP(n_neighbors=15, n_components=2, min_dist=0.1, metric="cosine",
          random_state=42).fit_transform(emb)
umap_df = pd.DataFrame({"note_id": docs["note_id"],
                        "x": u2[:, 0].round(6), "y": u2[:, 1].round(6),
                        "topic": docs["topic"].astype(int), "family_en": docs["family_en"],
                        "in_analytic_sample": docs["in_analytic_sample"]})
umap_df.to_csv(f"{RES}/paper_topic_umap.csv", index=False)

# ---------------- 5) topic centroids in UMAP space ----------------
asg = docs[docs["topic"] >= 0]
cx = asg.assign(x=u2[asg.index, 0], y=u2[asg.index, 1]).groupby("topic").agg(x=("x", "mean"), y=("y", "mean"), n_notes=("note_id", "size"))
cent = cx.reset_index().merge(tnames, on="topic")
cent = cent[["topic", "name_en", "family_en", "x", "y", "n_notes"]].sort_values("topic")
cent["x"], cent["y"] = cent["x"].round(6), cent["y"].round(6)
cent.to_csv(f"{RES}/paper_topic_centroids.csv", index=False)

# ---------------- 6) dendrogram of topics in embedding space ----------------
# centroid = mean of the raw 384-d embeddings of the topic's notes, L2-normalised; cosine
# distance, average linkage.
idx = asg.index.to_numpy()
tp = asg["topic"].to_numpy()
K = 36
cvec = np.zeros((K, emb.shape[1]), dtype=np.float64)
assert sorted(set(tp.tolist())) == list(range(K))
for t in range(K):
    cvec[t] = emb[idx[tp == t]].mean(axis=0)
cvec /= np.linalg.norm(cvec, axis=1, keepdims=True)
Z = linkage(pdist(cvec, metric="cosine"), method="average")
lm = pd.DataFrame({"c1": Z[:, 0].astype(int), "c2": Z[:, 1].astype(int),
                   "dist": Z[:, 2].round(6), "size": Z[:, 3].astype(int)})
leaf = leaves_list(Z)  # positions in cvec == topic ids (rows are topic-sorted)
leaf_df = cent[["topic", "name_en", "family_en"]].iloc[leaf].copy()
leaf_df["leaf_order"] = np.arange(len(leaf_df))
out_path = f"{RES}/paper_topic_linkage.csv"
lm.to_csv(out_path, index=False)
with open(out_path, "a", encoding="utf-8") as f:
    f.write("\n")
    leaf_df.to_csv(f, index=False)

print(f"topic landscape: {len(share)} years x {len(fams)} families "
      f"({int(share['n'].sum())} assigned-topic notes in the analytic sample)")
print(f"overall family x year chi2={tests[0]['chi2']}, dof={tests[0]['dof']}, p={tests[0]['p']:.3g}")
print(f"keywords: {len(kw_out)} rows (top 10 per year); "
      f"umap: {len(umap_df)} notes ({int(umap_df.in_analytic_sample.sum())} in the analytic sample)")
print(f"centroids: {len(cent)} topics; linkage: {len(lm)} merges + {len(leaf_df)} leaves")
print("DONE", flush=True)
