# -*- coding: utf-8 -*-
"""Step 10: IUT dimensional measurement (M1-M5) + M1 validity + batch x year baseline table."""
import _tf_guard
import os, json, hashlib, warnings

# BLAS single thread convention: SemAxis projection emb@axis multi-threading can introduce
# 1e-9 reduction order noise affecting exact bit-level stability of iut_measures.csv.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "output", "results")
RAW = os.path.join(ROOT, "data", "raw", "totalDATA_camping_augmented_dedup.csv")
os.makedirs(RES, exist_ok=True)
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


# Raw Chinese column names mapped via unicode escapes
# \u5730\u70b9: location, \u65f6\u95f4: hours, \u95e8\u7968\u4e0e\u4f18\u60e0\u653f\u7b56: ticket, \u9884\u7ea6: reservation, \u4ea4\u901a: transport, \u5468\u8fb9: nearby
# \u62cd\u7167\u653b\u7565\u6216\u7740\u88c5\u5efa\u8bae: photo_guide, \u6d3b\u52a8\u798f\u5229: event_benefit, \u60c5\u611f\u79ef\u6781\u5ea6: sentiment_positive
# \u76ee\u7684\u5730: destination, \u5185\u5bb9\u5206\u7c7b: content_category, \u5185\u5bb9\u7c7b\u578b: content_type
c_loc = "\u5730\u70b9"
c_time = "\u65f6\u95f4"
c_ticket = "\u95e8\u7968\u4e0e\u4f18\u60e0\u653f\u7b56"
c_res = "\u9884\u7ea6"
c_trans = "\u4ea4\u901a"
c_near = "\u5468\u8fb9"
c_photo = "\u62cd\u7167\u653b\u7565\u6216\u7740\u88c5\u5efa\u8bae"
c_benefit = "\u6d3b\u52a8\u798f\u5229"
c_sent = "\u60c5\u611f\u79ef\u6781\u5ea6"
c_dest = "\u76ee\u7684\u5730"
c_ccat = "\u5185\u5bb9\u5206\u7c7b"
c_ctype = "\u5185\u5bb9\u7c7b\u578b"

USECOLS = ["note_id", "source", "note_id_year", "note_id_date", "content", "user_name",
           c_loc, c_time, c_ticket, c_res, c_trans, c_near,
           c_photo, c_benefit, c_sent, "pic_num", "type", "videotime"]
raw = pd.read_csv(RAW, usecols=USECOLS, low_memory=False)
corpus = pd.read_csv(f"{RES}/clean_corpus.csv",
                     usecols=["note_id", "year", "text_len", "like", "comment", "star",
                              c_dest, c_ccat, c_ctype])
df = raw.merge(corpus, on="note_id", how="inner")
assert len(df) == len(corpus) == 11018, f"Alignment failed: {len(df)}"
# Crawl batches are relabelled b1/b2/b3, ordered by first posting year then size; the
# internal crawl-source names are not written to any output.
_first = df.groupby("source")["year"].min()
_size = df.groupby("source").size()
_order = sorted(_first.index, key=lambda s: (int(_first[s]), -int(_size[s])))
df["batch"] = df["source"].map({s: f"b{i + 1}" for i, s in enumerate(_order)})
print(f"Aligned {len(df)} notes; batch distribution: {df['batch'].value_counts().to_dict()}")

# ---- Exposure duration: max post date within batch - post date ----
d = pd.to_datetime(df["note_id_date"], format="mixed", errors="coerce")
nat_rate = d.groupby(df["batch"]).apply(lambda x: x.isna().mean())
assert (nat_rate == 0).all(), f"note_id_date parsing error: {nat_rate.to_dict()}"
crawl = d.groupby(df["batch"]).transform("max")
df["exposure_days"] = (crawl - d).dt.days.clip(lower=0)
df["log_exposure"] = np.log1p(df["exposure_days"])
df["ym"] = d.dt.strftime("%Y-%m")
df["author_id"] = df["user_name"].fillna("").map(
    lambda u: hashlib.sha1(str(u).encode()).hexdigest()[:10])

# Destination mapping to English
CITY_EN = {
    "\u676d\u5dde\u5e02": "Hangzhou", "\u6210\u90fd\u5e02": "Chengdu", "\u4e1c\u839e\u5e02": "Dongguan",
    "\u5b81\u6ce2\u5e02": "Ningbo", "\u957f\u6c99\u5e02": "Changsha", "\u6b66\u6c49\u5e02": "Wuhan",
    "\u91cd\u5e86\u5e02": "Chongqing", "\u5357\u4eac\u5e02": "Nanjing", "\u5e7f\u5dde\u5e02": "Guangzhou",
    "\u6df1\u5733\u5e02": "Shenzhen", "\u82cf\u5dde\u5e02": "Suzhou", "\u4e0a\u6d77\u5e02": "Shanghai",
    "\u90d1\u5dde\u5e02": "Zhengzhou", "\u897f\u5b89\u5e02": "Xian", "\u6606\u660e\u5e02": "Kunming",
    "\u6e56\u5dde\u5e02": "Huzhou", "\u5317\u4eac\u5e02": "Beijing", "\u5929\u6d25\u5e02": "Tianjin",
    "\u9752\u5c9b\u5e02": "Qingdao", "\u6c88\u9633\u5e02": "Shenyang", "\u60e0\u5dde\u5e02": "Huizhou",
    "\u6e05\u8fdc\u5e02": "Qingyuan",
}
top_dest = df[c_dest].value_counts()
dest_valid = top_dest[top_dest >= 30].index
df["dest_top"] = df[c_dest].map(lambda x: CITY_EN.get(x, "Other") if x in dest_valid else "Other")

# Content type mapping: \u653b\u7565 -> guide, \u60c5\u611f -> experience, others -> other
CTYPE_MAP = {
    "\u653b\u7565": "guide",
    "\u60c5\u611f": "experience",
}
clean_ctype = df[c_ctype].astype(str).str.replace("\u7c7b", "", regex=False)
df["ctype"] = clean_ctype.map(lambda x: CTYPE_MAP.get(x, "other"))
print(f"Exposure days: median {df['exposure_days'].median():.0f}, mean {df['exposure_days'].mean():.1f}")

# ---- M1 Actionability ----
FELDS = [c_loc, c_time, c_ticket, c_res, c_trans, c_near]
FELDS_EN = {c_loc: "location", c_time: "hours", c_ticket: "ticket",
            c_res: "reservation", c_trans: "transport", c_near: "nearby"}

for c in FELDS:
    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
df["ai_raw"] = sum(df[c] for c in FELDS).astype(int)

# Rule detection regexes (unicode-escaped Chinese patterns)
RULES = {
    c_loc: r"\u4f4d\u7f6e|\u5730\u5740|\u4f4d\u4e8e|\u5bfc\u822a|\u5b9a\u4f4d|\u5750\u6807|\u505c\u8f66\u573a",
    c_time: r"\u8425\u4e1a|\u5f00\u653e\u65f6\u95f4|\u51e0\u70b9|\u65f6\u957f|\u5c0f\u65f6|\u4e0a\u5348|\u4e0b\u5348|\u95ed\u56ed",
    c_ticket: r"\u95e8\u7968|\u4ef7\u683c|\u6536\u8d39|\u514d\u8d39|\u5143|\u4f18\u60e0|\u534a\u4ef7|\u4eba\u5747",
    c_res: r"\u9884\u7ea6|\u8ba2\u7968|\u9884\u8ba2|\u516c\u4f17\u53f7|\u5c0f\u7a0b\u5e8f|\u6392\u961f|\u53d6\u53f7",
    c_trans: r"\u5730\u94c1|\u516c\u4ea4|\u81ea\u9a7e|\u5bfc\u822a|\u505c\u8f66|\u8f66\u7a0b|\u9ad8\u901f|\u51fa\u53e3|\u9ad8\u94c1",
    c_near: r"\u5468\u8fb9|\u9644\u8fd1|\u987a\u8def|\u65c1\u8fb9|\u9694\u58c1|\u4e00\u8def",
}
content = df["content"].fillna("").astype(str)
text_hits = []
for f, pat in RULES.items():
    col_r = f"rule_{FELDS_EN[f]}"
    df[col_r] = content.str.contains(pat, regex=True).astype(int)
    text_hits.append(df[col_r])
df["ai_text"] = sum(text_hits)

# Primary index = count of annotated fields (0-6)
df["ai_index"] = df["ai_raw"].astype(int)

# Hard actionability sub-index: ticket, reservation, transport (kappa >= 0.6)
HARD = [c_ticket, c_res, c_trans]
HARD_EN = [FELDS_EN[c] for c in HARD]
df["hard_ai"] = sum(df[c] for c in HARD).astype(int)

kappa_rows = {}
for f in FELDS:
    fen = FELDS_EN[f]
    lab = df[f]
    col_r = f"rule_{fen}"
    kappa_rows[fen] = {
        "kappa": round(float(cohen_kappa_score(lab, df[col_r])), 4),
        "label_pos": int(lab.sum()), "rule_pos": int(df[col_r].sum()),
        "in_hard_index": f in HARD,
    }
kappa_mean = float(np.mean([v["kappa"] for v in kappa_rows.values()]))

# ---- M2 Feasibility ----
df["amt_mentioned"] = content.str.contains(r"(\d+(\.\d+)?)\s*\u5143|\u4eba\u5747\s*\d+|\u00a5\s*\d+").astype(int)
df["high_price"] = content.str.contains(r"\u7cbe\u81f4|\u8c6a\u534e|\u5962|\u8f7b\u5962|\u9ad8\u7aef|\u5e10\u7bf7\u9152\u5e97|\u4e94\u661f").astype(int)

# ---- M3 Immediacy ----
df["immediacy"] = content.str.contains(r"\u5468\u8fb9|\u8fd1\u90ca|\u5c0f\u65f6\u8f66\u7a0b|\u4e00\u5c0f\u65f6|\u534a\u5929|\u5468\u672b|\u5e02\u533a|\u8bf4\u8d70\u5c31\u8d70|\u5730\u94c1\u76f4\u8fbe").astype(int)

# ---- M4 Affective Utility ----
df["sentiment"] = pd.to_numeric(df[c_sent], errors="coerce")
df["photo_guide"] = pd.to_numeric(df[c_photo], errors="coerce").fillna(0).astype(int)
df["pic_num"] = pd.to_numeric(df["pic_num"], errors="coerce").fillna(0)
df["is_video"] = (df["type"] == "video").astype(int)

# ---- M5 Semantic Axis (SemAxis: seed word embedding projection) ----
LUX = [
    "\u7cbe\u81f4", "\u8c6a\u534e", "\u8f7b\u5962", "\u5962\u534e", "\u91ce\u5962",
    "\u9ad8\u7aef", "\u51fa\u7247", "\u6c1b\u56f4", "\u4eea\u5f0f\u611f", "\u5e10\u7bf7\u9152\u5e97",
    "\u4e0b\u5348\u8336", "\u5e03\u7f6e", "\u6d6a\u6f2b", "\u7cbe\u7f8e", "\u683c\u8c03"
]
EVE = [
    "\u514d\u8d39", "\u5e73\u4ef7", "\u4fbf\u5b9c", "\u905b\u5a03", "\u4eb2\u5b50",
    "\u5f92\u6b65", "\u9a91\u884c", "\u9493\u9c7c", "\u91c7\u6458", "\u516c\u56ed",
    "\u519c\u5bb6\u4e50", "\u81ea\u9a7e", "\u88c5\u5907", "\u5b9e\u7528", "\u6027\u4ef7\u6bd4"
]
from sentence_transformers import SentenceTransformer
os.environ.setdefault("HF_HUB_OFFLINE", "1")
enc = SentenceTransformer("BAAI/bge-small-zh-v1.5", device="cpu")
sw = enc.encode(LUX + EVE, normalize_embeddings=True)
v_lux, v_eve = sw[:len(LUX)].mean(0), sw[len(LUX):].mean(0)
axis = v_lux - v_eve
axis /= np.linalg.norm(axis)
emb = np.load(f"{RES}/embeddings.npy")
assert emb.shape[0] == len(df)
df["semaxis"] = emb @ axis

out_cols = ["note_id", "batch", "year", "ym", "author_id", "dest_top", "ctype",
            "exposure_days", "log_exposure", "ai_raw", "ai_text", "hard_ai",
            "ai_index", "amt_mentioned", "high_price", "immediacy", "sentiment", "photo_guide",
            "pic_num", "is_video", "semaxis", "like", "comment", "star", "text_len"]
df[out_cols].to_csv(f"{RES}/iut_measures.csv", index=False)

from scipy.stats import spearmanr as _spr
validity = {
    "M1_field_kappa": kappa_rows, "M1_kappa_mean": round(kappa_mean, 4),
    "M1_main_index_def": "ai_index = count of annotated fields (location, hours, ticket, reservation, transport, nearby); rule-based text index ai_text is supplementary",
    "M1_hard_index_fields": HARD_EN,
    "M1_hard_ai_mean": round(float(df["hard_ai"].mean()), 3),
    "M1_spearman_main_vs_text": round(float(_spr(df["ai_index"], df["ai_text"]).statistic), 4),
    "M1_spearman_main_vs_hard": round(float(_spr(df["ai_index"], df["hard_ai"]).statistic), 4),
    "M1_spearman_hard_vs_text": round(float(_spr(df["hard_ai"], df["ai_text"]).statistic), 4),
    "M1_ai_raw_mean": round(float(df["ai_raw"].mean()), 3),
    "M1_ai_text_mean": round(float(df["ai_text"].mean()), 3),
    "M2_amt_rate": round(float(df["amt_mentioned"].mean()), 4),
    "M2_high_price_rate": round(float(df["high_price"].mean()), 4),
    "M3_immediacy_rate": round(float(df["immediacy"].mean()), 4),
    "M4_photo_guide_rate": round(float(df["photo_guide"].mean()), 4),
    "M5_axis_model": "bge-small-zh-v1.5 SemAxis", "M5_n_seed_lux": len(LUX), "M5_n_seed_eve": len(EVE),
    "M5_semaxis_mean": round(float(df["semaxis"].mean()), 4),
    "exposure_days_median": float(df["exposure_days"].median()),
}
with open(f"{RES}/iut_validity.json", "w") as f:
    json.dump(validity, f, ensure_ascii=False, indent=2)

print(f"M1 validity kappa mean = {kappa_mean:.3f}")
print("IUT measurement table and validity JSON saved. DONE")
