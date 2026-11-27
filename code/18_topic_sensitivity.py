"""
Step 18: topic-model sensitivity and alternative content controls.

1. Re-cluster the cached sentence embeddings with UMAP(n_neighbors in {15, 30, 50}) x
   HDBSCAN(min_cluster_size in {25, 35, 50}); report number of topics and noise share.
   The frozen primary model (36 topics, 38.94% noise; data/frozen) stays the primary content
   layer: current library versions do not recover it bit-for-bit, which this table shows.
2. NMF and LDA (K = 36) on a jieba bag-of-words as alternative content representations.
3. For every content-control set, re-estimate the five focal cues (photo count, sentiment,
   photo-guide staging, nearby places, immediacy) in both stages (likes; saves | likes) with the
   project estimator; logistics elements are controls.
Outputs: output/results/paper_topic_sensitivity.csv
"""
import _tf_guard  # noqa: F401
import iut_estlib as est
est.watchdog(3600)
import re
import time
import numpy as np
import pandas as pd
import jieba
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import NMF, LatentDirichletAllocation

HERE = est.os.path.dirname(est.os.path.abspath(__file__))
ROOT = est.os.path.dirname(HERE)
RES = est.os.path.join(ROOT, "output", "results")
RAW = est.os.path.join(ROOT, "data", "raw", "totalDATA_camping_augmented_dedup.csv")
jieba.setLogLevel(60)

ELEM_RAW = {"\u5730\u70b9": "el_location", "\u65f6\u95f4": "el_hours",
            "\u95e8\u7968\u4e0e\u4f18\u60e0\u653f\u7b56": "el_ticket",
            "\u9884\u7ea6": "el_reservation", "\u4ea4\u901a": "el_transport",
            "\u5468\u8fb9": "el_nearby"}
ELEMS = list(ELEM_RAW.values())
CTYPE_EN = {"\u653b\u7565": "guide", "\u60c5\u611f": "experience", "\u5176\u4ed6": "other"}

corpus = pd.read_csv(f"{RES}/clean_corpus.csv", usecols=["note_id", "content"])
emb = np.load(f"{RES}/embeddings.npy")
assert len(corpus) == emb.shape[0]
d = pd.read_csv(f"{RES}/iut_measures.csv")
raw = pd.read_csv(RAW, usecols=["note_id"] + list(ELEM_RAW), low_memory=False)
raw = raw.rename(columns=ELEM_RAW).drop_duplicates("note_id")
for c in ELEMS:
    raw[c] = pd.to_numeric(raw[c], errors="coerce")
dt = pd.read_csv(f"{RES}/doc_topics.csv")

base = corpus.merge(d, on="note_id", how="left").merge(raw, on="note_id", how="left") \
             .merge(dt[["note_id", "topic"]], on="note_id", how="left")
assert len(base) == len(corpus)
base["ctype_en"] = base["ctype"].map(lambda v: CTYPE_EN.get(v, v if v in ("guide", "experience", "other") else "other"))
base["log_like1"] = np.log(base["like"].clip(lower=0) + 1)
base["ltext"] = np.log1p(base["text_len"])
base["sentiment_z"] = (base["sentiment"] - base["sentiment"].mean()) / base["sentiment"].std()
MV = ["like", "star", "pic_num", "sentiment", "photo_guide", "immediacy", "log_exposure",
      "text_len", "is_video", "ctype_en", "author_id"] + ELEMS
FOCAL = ["pic_num", "sentiment_z", "photo_guide", "el_nearby", "immediacy"]
LOGI = [e for e in ELEMS if e != "el_nearby"]
ok = base[MV].notna().all(axis=1).values

CTRL = "log_exposure + ltext + is_video + C(ctype_en) + C(year) + " + " + ".join(LOGI)
RHS = " + ".join(FOCAL) + " + " + CTRL


def key_effects(content_rhs, data):
    """IRRs of the five focal cues in both stages under one content-control set."""
    out = {}
    for stage, dv, off in [("appr", "like", None), ("conv", "star", "log_like1")]:
        r = est.nb(f"{dv} ~ {RHS} + {content_rhs}", data, off=off, quiet=True)
        for k in FOCAL:
            h = est.term_ci(r, k)[0]
            out[f"{stage}_{k}_irr"], out[f"{stage}_{k}_p"] = h["irr"], h["p"]
    return out


rows = []
# frozen primary content layer: hard topics (noise as its own level)
s = base[ok].copy()
s["tc"] = s["topic"].astype(str)
rows.append({"setting": "frozen primary BERTopic (36 topics)", "n_topics": 36,
             "noise_pct": round(float((base["topic"] == -1).mean() * 100), 2),
             **key_effects("C(tc)", s)})
rows.append({"setting": "no content controls", **key_effects("1", base[ok].copy())})
print("frozen + none done", flush=True)

for nn in [15, 30, 50]:
    t0 = time.time()
    u = UMAP(n_neighbors=nn, n_components=5, min_dist=0.0, metric="cosine",
             random_state=42, low_memory=True).fit_transform(emb)
    for mcs in [25, 35, 50]:
        lab = HDBSCAN(min_cluster_size=mcs, min_samples=5, metric="euclidean",
                      cluster_selection_method="eom").fit_predict(u)
        k = int(len(set(lab)) - (1 if -1 in lab else 0))
        s = base.copy()
        s["tc"] = lab.astype(str)
        s = s[ok]
        rows.append({"setting": f"BERTopic refit UMAP n={nn}, HDBSCAN mcs={mcs}", "n_topics": k,
                     "noise_pct": round(float((lab == -1).mean() * 100), 2), **key_effects("C(tc)", s)})
        print(f"  refit n={nn} mcs={mcs}: K={k} noise={rows[-1]['noise_pct']}% ({time.time()-t0:.0f}s)", flush=True)

# bag-of-words alternatives
docs = corpus["content"].astype(str).str.slice(0, 800).tolist()


def tok(text):
    return [w for w in jieba.cut(text) if len(w) > 1 and not re.match(r"^[\d\W_a-zA-Z]+$", w)]


for name in ["NMF", "LDA"]:
    if name == "NMF":
        X = TfidfVectorizer(tokenizer=tok, token_pattern=None, lowercase=False, min_df=5, max_df=0.5).fit_transform(docs)
        W = NMF(n_components=36, init="nndsvd", random_state=42, max_iter=400).fit_transform(X)
    else:
        X = CountVectorizer(tokenizer=tok, token_pattern=None, lowercase=False, min_df=5, max_df=0.5).fit_transform(docs)
        W = LatentDirichletAllocation(n_components=36, random_state=42, learning_method="batch",
                                      max_iter=30).fit_transform(X)
    s = base.copy()
    s["tc"] = W.argmax(axis=1).astype(str)  # dominant topic as the assignment control
    s = s[ok]
    rows.append({"setting": f"{name} (K=36) dominant-topic dummies", "n_topics": 36, "noise_pct": 0.0,
                 **key_effects("C(tc)", s)})
    print(f"  {name} done", flush=True)

out = pd.DataFrame(rows)
out.to_csv(f"{RES}/paper_topic_sensitivity.csv", index=False)
print(out.to_string(index=False), flush=True)
print("DONE", flush=True)
