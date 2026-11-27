# -*- coding: utf-8 -*-
"""Step 2: Formal BERTopic training (HDBSCAN primary solution, KMeans reference; probabilities retained)."""
import _tf_guard
import os, re, json, sys, shutil, warnings
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

import jieba
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.cluster import KMeans
from bertopic.vectorizers import ClassTfidfTransformer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "output", "results")
MODELS = os.path.join(ROOT, "output", "models")
os.makedirs(RES, exist_ok=True)

# Frozen paper topic layer: embeddings are bit-for-bit stable, but library updates
# after 2026-09-17 alter UMAP/HDBSCAN numeric trajectories (refitting yields 41 topics and
# 49.2% noise, triggering KMeans fallback), which does not recover the 36-topic structure.
# Hence, we default to deploying the frozen paper topic layer (data/frozen/topic_model_frozen/)
# to keep the full chain exactly stable; pass --refit only to re-train from scratch.
FROZEN = os.path.join(ROOT, "data", "frozen", "topic_model_frozen")
FROZEN_FILES = ("topic_probs.npy", "doc_topics.csv", "topic_words_top15.csv",
                "representative_docs.csv", "model_selection.json")
if "--refit" not in sys.argv:
    for fn in FROZEN_FILES:
        shutil.copy2(os.path.join(FROZEN, fn), os.path.join(RES, fn))
    sel = json.load(open(os.path.join(RES, "model_selection.json")))
    print(f"[Frozen mode] Deployed paper topic layer: {sel['hdbscan']['n_topics']} topics, "
          f"noise rate {sel['hdbscan']['noise']*100:.2f}% (use --refit to re-train). DONE")
    sys.exit(0)

df = pd.read_csv(f"{RES}/clean_corpus.csv")
emb = np.load(f"{RES}/embeddings.npy")
docs = df["content"].str.slice(0, 800).tolist()
years = df["year"].values
print(f"Corpus: {len(df)} documents, embeddings: {emb.shape}")

# Stop words for Chinese jieba tokenizer (unicode-escaped to maintain ASCII source code)
STOP = set((
    "\\u7684 \\u4e86 \\u5728 \\u662f \\u6211 \\u6709 \\u548c \\u5c31 \\u4e0d \\u4eba \\u90fd \\u4e00 "
    "\\u4e2a \\u4e0a \\u4e5f \\u5f88 \\u5230 \\u8bf4 \\u8981 \\u53bb \\u4f60 \\u4f1a \\u7740 \\u6ca1\\u6709 "
    "\\u770b \\u597d \\u81ea\\u5df1 \\u8fd9 \\u90a3 \\u4ed6 \\u5979 \\u5b83 \\u6211\\u4eec \\u4f60\\u4eec "
    "\\u4ed6\\u4eec \\u8fd9\\u4e2a \\u90a3\\u4e2a \\u4ec0\\u4e48 \\u600e\\u4e48 \\u56e0\\u4e3a \\u6240\\u4ee5 "
    "\\u4f46\\u662f \\u800c\\u4e14 \\u7136\\u540e \\u8fd8\\u662f \\u5c31\\u662f \\u5df2\\u7ecf \\u53ef\\u4ee5 "
    "\\u89c9\\u5f97 \\u73b0\\u5728 \\u65f6\\u95f4 \\u5730\\u65b9 \\u65f6\\u5019 \\u77e5\\u9053 \\u5927\\u5bb6 "
    "\\u4e00\\u4e0b \\u6709\\u4e9b \\u4e00\\u4e9b \\u771f\\u7684 \\u76f4\\u63a5 \\u7279\\u522b \\u975e\\u5e38 "
    "\\u6bd4\\u8f83 \\u611f\\u89c9 \\u51fa\\u6765 \\u8d77\\u6765 \\u4ee5\\u53ca \\u901a\\u8fc7 \\u5bf9\\u4e8e "
    "\\u5173\\u4e8e \\u968f\\u7740 \\u5982\\u679c \\u867d\\u7136 \\u4e0d\\u8fc7 \\u5e76\\u4e14 \\u6216\\u8005 "
    "\\u5176\\u4ed6 \\u4e4b\\u540e \\u4e4b\\u524d \\u91cc\\u9762 \\u5916\\u9762 \\u4e0a\\u9762 \\u4e0b\\u9762 "
    "\\u524d\\u9762 \\u540e\\u9762 \\u5de6\\u8fb9 \\u53f3\\u8fb9 \\u4eca\\u5929 \\u660e\\u5929 \\u6628\\u5929 "
    "\\u4e0a\\u5348 \\u4e0b\\u5348 \\u665a\\u4e0a \\u4e00\\u76f4 \\u4e00\\u5b9a \\u4e00\\u6837 \\u4e0d\\u4e00\\u6837 "
    "\\u6709\\u70b9 \\u6bcf\\u6b21 \\u9996\\u5148 \\u5176\\u6b21 \\u6700\\u540e \\u53e6\\u5916 \\u76ee\\u524d "
    "\\u6bd4\\u5982 \\u6b64\\u5916 \\u540c\\u65f6 \\u53ef\\u80fd \\u5e94\\u8be5 \\u9700\\u8981 \\u80fd\\u591f "
    "\\u8ba9 \\u7ed9 \\u8ddf \\u4e0e \\u53ca \\u7b49 \\u7b49\\u7b49 \\u554a \\u5462 \\u5427 \\u5440 "
    "\\u54e6 \\u55ef \\u54c8 \\u561b \\u5566 \\u5457 \\u54af \\u54df \\u563f \\u5c0f\\u7ea2\\u4e66 "
    "\\u7b14\\u8bb0 \\u94fe\\u63a5 \\u89c6\\u9891 \\u56fe\\u7247 \\u7167\\u7247 \\u652f\\u6301 \\u6536\\u85cf "
    "\\u70b9\\u8d5e \\u5173\\u6ce8 \\u8bc4\\u8bba \\u5206\\u4eab \\u5b98\\u65b9 \\u5e73\\u53f0 \\u8d26\\u53f7 "
    "\\u535a\\u4e3b \\u8bdd\\u9898 \\u70b9\\u51fb \\u5730\\u5740 \\u4e3b\\u9875 \\u79c1\\u4fe1 \\u8f6c\\u53d1 "
    "\\u7f6e\\u9876 \\u540c\\u6b3e \\u8bc4\\u8bba\\u533a \\u4e00\\u8d77 \\u8fd9\\u91cc \\u8fd8\\u6709 \\u6709\\u70b9 "
    "\\u51e0\\u4e2a \\u7b2c\\u4e00 \\u4e00\\u6b21 \\u4e24\\u5929 \\u5468\\u672b \\u5047\\u671f \\u51fa\\u53d1 "
    "\\u51fa\\u884c \\u6e38\\u73a9 \\u73a9\\u800d \\u51b2 \\u51b2\\u51b2 \\u6253\\u5361 \\u79cd\\u8349 "
    "\\u907f\\u96f7 \\u653b\\u7565 \\u5e72\\u8d27 \\u5408\\u96c6 \\u5b89\\u5229 \\u5f3a\\u63a8 \\u62d4\\u8349 "
    "\\u63a2\\u5e97 \\u4e94\\u4e00 \\u5341\\u4e00 \\u5143\\u65e6 \\u6625\\u8282 \\u5468\\u516d \\u5468\\u65e5"
).encode("utf-8").decode("unicode_escape").split())

def tok(text):
    return [w for w in jieba.cut(text)
            if w not in STOP and len(w) > 1 and not re.match(r"^[\d\W_a-zA-Z]+$", w)]

vectorizer = CountVectorizer(tokenizer=tok, token_pattern=None, lowercase=False, min_df=5)

umap_model = UMAP(n_neighbors=30, n_components=5, min_dist=0.0, metric="cosine",
                  random_state=42, low_memory=True)
hdb = HDBSCAN(min_cluster_size=35, min_samples=5, metric="euclidean",
              cluster_selection_method="eom", prediction_data=True)

def topic_diversity(model, n=10):
    words = set()
    total = 0
    for t in set(model.topics_) - {-1}:
        ws = [w for w, _ in model.get_topic(t)[:n]]
        words.update(ws)
        total += len(ws)
    return len(words) / total if total else 0

results = {}
tm = BERTopic(embedding_model=None, language=None, umap_model=umap_model, hdbscan_model=hdb,
              vectorizer_model=vectorizer, ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=True),
              calculate_probabilities=True, verbose=False)
topics, probs = tm.fit_transform(docs, emb)
n_topics = len(set(topics) - {-1})
noise = float((np.array(topics) == -1).mean())
print(f"HDBSCAN: n_topics={n_topics}, noise={noise*100:.1f}%, diversity={topic_diversity(tm):.2f}")
results["hdbscan"] = {"n_topics": n_topics, "noise": noise, "diversity": topic_diversity(tm)}

use_fallback = (n_topics < 15) or (noise > 0.4)
main_name = "hdbscan"
if use_fallback:
    main_name = "kmeans"
    print("HDBSCAN degraded, activating KMeans primary fallback")
    km = KMeans(n_clusters=30, n_init=10, random_state=42)
    km_umap = UMAP(n_neighbors=30, n_components=5, min_dist=0.0, metric="cosine",
                   random_state=42, low_memory=True)
    tm = BERTopic(embedding_model=None, language=None, umap_model=km_umap, hdbscan_model=km,
                  vectorizer_model=vectorizer, ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=True),
                  calculate_probabilities=False, verbose=False)
    topics, _ = tm.fit_transform(docs, emb)
    umap_emb = tm.umap_model.embedding_
    km.fit(umap_emb)
    d = ((umap_emb[:, None, :] - km.cluster_centers_[None, :, :]) ** 2).sum(-1)
    tau = 0.5
    p = np.exp(-d / (tau * d.mean(axis=1, keepdims=True)))
    probs = p / p.sum(axis=1, keepdims=True)
    n_topics = 30
    noise = 0.0
    print(f"KMeans: n_topics=30, softmax probabilities, diversity={topic_diversity(tm):.2f}")
    results["kmeans"] = {"n_topics": 30, "noise": 0.0, "diversity": topic_diversity(tm)}

# Stability: ARI of two-seed KMeans(k=30) on UMAP coordinates
from sklearn.metrics import adjusted_rand_score
u = tm.umap_model.embedding_
k1 = KMeans(n_clusters=30, n_init=10, random_state=42).fit_predict(u)
k2 = KMeans(n_clusters=30, n_init=10, random_state=43).fit_predict(u)
ari = adjusted_rand_score(k1, k2)
print(f"KMeans dual-seed ARI = {ari:.3f}")
results["stability_ari"] = ari
results["main"] = main_name

# Save
os.makedirs(f"{MODELS}", exist_ok=True)
tm.save(f"{MODELS}/bertopic_model", serialization="safetensors", save_embedding_model=False)
np.save(f"{RES}/topic_probs.npy", probs.astype(np.float32))

rep = {}
for t in sorted(set(topics)):
    if t == -1:
        continue
    rep[t] = tm.get_representative_docs(t)[:5]
rows = []
for t in sorted(set(topics)):
    if t == -1:
        continue
    ws = [w for w, _ in tm.get_topic(t)[:15]]
    rows.append({"topic": t, "count": int((np.array(topics) == t).sum()),
                 "share_%": round((np.array(topics) == t).mean() * 100, 2),
                 "top15": " / ".join(ws)})
info = pd.DataFrame(rows)
info.to_csv(f"{RES}/topic_words_top15.csv", index=False)

ndocs = []
for t, dlist in rep.items():
    for i, d in enumerate(dlist):
        src = df[df["content"].str.slice(0, 800) == d]
        ndocs.append({"topic": t, "rank": i + 1, "note_id": src["note_id"].iloc[0] if len(src) else "",
                      "excerpt": d[:180]})
pd.DataFrame(ndocs).to_csv(f"{RES}/representative_docs.csv", index=False)

doc_out = pd.DataFrame({"note_id": df["note_id"], "year": df["year"], "topic": topics})
doc_out.to_csv(f"{RES}/doc_topics.csv", index=False)

with open(f"{RES}/model_selection.json", "w") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("Saved topic tables and representative documents. DONE")
