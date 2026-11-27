# -*- coding: utf-8 -*-
"""Step 1: Full corpus cleaning + bge-small-zh embeddings (all years 2022-2026)."""
import _tf_guard
import os, warnings
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "output", "results")
MODELS = os.path.join(ROOT, "output", "models")
os.makedirs(RES, exist_ok=True)

DATA = os.path.join(ROOT, "data", "raw", "totalDATA_camping_augmented_dedup.csv")

df = pd.read_csv(DATA)
n0 = len(df)
df = df[df["note_id_year"].between(2022, 2026)].copy()
n1 = len(df)
# Raw columns: is_ad (\u662f\u5426\u65c5\u6e38\u5e7f\u544a\u5185\u5bb9), is_travel (\u662f\u5426\u65c5\u6e38\u5185\u5bb9)
col_ad = "\u662f\u5426\u65c5\u6e38\u5e7f\u544a\u5185\u5bb9"
col_trv = "\u662f\u5426\u65c5\u6e38\u5185\u5bb9"
df[col_ad] = pd.to_numeric(df[col_ad], errors="coerce")
df[col_trv] = pd.to_numeric(df[col_trv], errors="coerce")
df = df[(df[col_ad] == 0) & (df[col_trv] == 1)]
n2 = len(df)
df["content"] = df["content"].astype(str)
df["text_len"] = df["content"].str.len()
df = df[df["text_len"] >= 15].reset_index(drop=True)
n3 = len(df)
for c in ["like", "comment", "star"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
# Raw column: sentiment_positive (\u60c5\u611f\u79ef\u6781\u5ea6)
col_sent = "\u60c5\u611f\u79ef\u6781\u5ea6"
df[col_sent] = pd.to_numeric(df[col_sent], errors="coerce")
df["year"] = df["note_id_year"].astype(int)

print(f"Cleaning funnel: raw {n0} -> year filter {n1} -> drop ad/non-travel {n2} -> drop short texts {n3}")
print(df.groupby("year").size())

docs = df["content"].str.slice(0, 800).tolist()
FROZEN_EMB = os.path.join(ROOT, "data", "frozen", "embeddings_bge-small-zh-v1.5.npy")
if os.path.exists(FROZEN_EMB) and np.load(FROZEN_EMB, mmap_mode="r").shape[0] == len(docs):
    # The embeddings of the paper are shipped with the frozen topic layer so that downstream steps are bit-stable;
    # delete the file to recompute them (results of the embedding-dependent steps then change slightly).
    emb = np.load(FROZEN_EMB)
    print("Loaded frozen embeddings:", emb.shape)
else:
    model = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu")
    emb = model.encode(docs, batch_size=128, show_progress_bar=False, normalize_embeddings=True)
    print("Embeddings computed:", emb.shape)

np.save(f"{RES}/embeddings.npy", emb)
# Raw columns: destination (\u76ee\u7684\u5730), content_cat (\u5185\u5bb9\u5206\u7c7b), content_type (\u5185\u5bb9\u7c7b\u578b)
col_dest = "\u76ee\u7684\u5730"
col_ccat = "\u5185\u5bb9\u5206\u7c7b"
col_ctype = "\u5185\u5bb9\u7c7b\u578b"
keep_cols = ["note_id", "year", "content", "text_len", col_dest, col_ccat, col_ctype,
             col_sent, "like", "comment", "star", "pic_num", "date"]
df[keep_cols].to_csv(f"{RES}/clean_corpus.csv", index=False)
print("Saved clean_corpus.csv and embeddings.npy. DONE")
