"""Step 7: manuscript figures 1-5 (conceptual figures 1-3, results figures 4-5), English only."""
import os
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "savefig.dpi": 300,
                     "axes.linewidth": 0.8, "axes.edgecolor": "#222222"})
# neutral journal palette: ink and greys, one muted brick accent (relative saving / supported effects)
INK, BLUE, BLUE_D, FILL_B, FILL_P, GRAY, FILL_G = ("#1A1A1A", "#8B2E1F", "#2B2B2B", "#EFE7E2",
                                                   "#FFFFFF", "#6E6E6E", "#EEEEEE")
LIKE_C = "#4D4D4D"
FIG_IN = 6.6  # conceptual figures are drawn at the printed width so that text sizes are the printed sizes
BK = "#000000"


def bbox(ax, x, y, w, h, lines, bold=0, dashed=False, fc="white", fs=10, lw=1.3, italic=False, ha="center"):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=BK, lw=lw, ls=(0, (4, 3)) if dashed else "-"))
    n = len(lines)
    step = fs * 1.55 / 72
    yy = y + h / 2 + step * (n - 1) / 2
    for i, ln in enumerate(lines):
        ax.text(x + w / 2 if ha == "center" else x + 0.1, yy, ln, ha=ha, va="center", fontsize=fs if i < bold or not bold else fs - 1.2,
                fontweight="bold" if i < bold else "normal", style="italic" if italic else "normal", color=BK)
        yy -= step
    return (x, y, w, h)


def barrow(ax, p0, p1, label=None, dashed=False, lw=1.3, fs=9.5, lpos=0.5, loff=(0, 0), both=False):
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="<|-|>" if both else "-|>", color=BK, lw=lw,
                                                      ls=(0, (3, 2)) if dashed else "-", shrinkA=0, shrinkB=0, mutation_scale=11))
    if label:
        ax.text(p0[0] + (p1[0] - p0[0]) * lpos + loff[0], p0[1] + (p1[1] - p0[1]) * lpos + loff[1], label, ha="center", va="center",
                fontsize=fs, color=BK, bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, out, name, dpi=360):
    for ext in ("png", "pdf"):
        metadata = {"CreationDate": datetime(2000, 1, 1, tzinfo=timezone.utc), "ModDate": datetime(2000, 1, 1, tzinfo=timezone.utc)} if ext == "pdf" else None
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", facecolor="white", dpi=dpi, metadata=metadata)
    plt.close(fig)


def fig_framework(out):
    W, H = FIG_IN, 4.35
    fig, ax = canvas(W, H)
    for y, t in [(2.62, "Display cues and display value"), (0.88, "Information-utility cues and information utility")]:
        ax.add_patch(Rectangle((0.05, y), W - 0.1, 1.62, fc="white", ec=BK, lw=1.0, ls=(0, (4, 3))))
        ax.text(0.15, y + 1.47, t, fontsize=10, style="italic", va="center")
    # display lane
    a1 = bbox(ax, 0.2, 2.8, 1.75, 1.0, ["Display cues", "Photo count", "Positive affect"], bold=1)
    a2 = bbox(ax, 2.5, 2.8, 1.75, 1.0, ["Display value", "(immediate appeal)"], bold=1)
    a3 = bbox(ax, 4.8, 2.8, 1.65, 1.0, ["Likes", "(approval)"], bold=1)
    # utility lane
    c1 = bbox(ax, 0.2, 1.06, 1.75, 1.0, ["Utility cues", "Staging (−)", "Nearby places (+)", "Immediacy (+)"], bold=1, fs=9.5)
    c2 = bbox(ax, 2.5, 1.06, 1.75, 1.0, ["Information utility", "(diagnosticity,", "efficacy, immediacy)"], bold=1, fs=9.5)
    c3 = bbox(ax, 4.8, 1.06, 1.65, 1.0, ["Saves per like", "(future-visit interest)"], bold=1, fs=9)
    for l, r in [(a1, a2), (a2, a3), (c1, c2), (c2, c3)]:
        y = l[1] + l[3] / 2
        barrow(ax, (l[0] + l[2], y), (r[0], y))
    bbox(ax, 0.05, 0.05, W - 0.1, 0.62, ["Combinations of the five cues (Study 3)"], dashed=True, fs=9.1, italic=True)
    save(fig, out, "fig1_theoretical_framework", dpi=480)


def fig_model(out):
    W, H = FIG_IN, 6.3
    fig, ax = canvas(W, H)
    # Study 1 contextual baseline bar (per JORT rule: no caption title printed on figure)
    bbox(ax, 0.05, 5.50, W - 0.1, 0.68,
         ["Study 1 (RQ1): topic composition of camping notes and its change, 2022–2026"],
         dashed=True, fc="#FAFAFA", fs=8.8, italic=True)
    ax.add_patch(Rectangle((0.05, 3.65), 2.45, 1.68, fc="#FAFAFA", ec="#777777", lw=0.9, ls=(0, (4, 3))))
    ax.text(0.15, 5.18, "Display cues (Study 2, RQ2)", fontsize=9.5, style="italic", va="center")
    ax.add_patch(Rectangle((0.05, 0.80), 2.45, 2.70, fc="#FAFAFA", ec="#777777", lw=0.9, ls=(0, (4, 3))))
    ax.text(0.15, 3.35, "Utility cues (Study 2, RQ2)", fontsize=9.5, style="italic", va="center")
    cx, cw, ch = 0.16, 2.34, 0.48
    cues = {"photo": (4.45, "Photo count"), "pos": (3.78, "Positive affect"), "vic": (2.58, "Nearby-place information"),
            "stage": (1.76, "Staging cue"), "imm": (0.94, "Immediacy cue")}
    B = {k: bbox(ax, cx, y, cw, ch, [t], fs=9.4) for k, (y, t) in cues.items()}
    L = bbox(ax, 4.75, 3.92, 1.75, 0.9, ["Likes", "(approval)"], bold=1)
    S = bbox(ax, 4.75, 1.38, 1.75, 0.9, ["Saves per like", "(future-visit interest)"], bold=1, fs=9)
    r = lambda k: (2.50, B[k][1] + B[k][3] / 2)
    ly, sy = L[1] + L[3] / 2, S[1] + S[3] / 2
    barrow(ax, r("photo"), (4.75, ly + 0.25), "H1a (+)", lpos=0.46)
    barrow(ax, r("pos"), (4.75, ly - 0.02), "H1b (+)", lpos=0.58)
    barrow(ax, r("vic"), (4.75, ly - 0.30), "H3b (−)", dashed=True, lpos=0.48, loff=(-0.05, 0.06))
    barrow(ax, r("vic"), (4.75, sy + 0.26), "H3a (+)", lpos=0.52)
    barrow(ax, r("stage"), (4.75, sy - 0.02), "H2 (−)", lpos=0.50)
    barrow(ax, r("imm"), (4.75, sy - 0.28), "H4 (+)", lpos=0.50)
    bbox(ax, 0.05, 0.06, W - 0.1, 0.58, ["Study 3 (RQ3): configurations of the five cues associated with high relative saving and approval"],
         dashed=True, fc="#FAFAFA", fs=9.0, italic=True)
    save(fig, out, "fig2_research_model", dpi=480)


def fig_flow(out):
    W, H = FIG_IN, 6.9
    fig, ax = canvas(W, H)
    lx, lw_ = 0.05, 0.95
    rows = [("Data", 6.05, 0.7), ("Screening", 5.05, 0.7), ("Measures", 3.3, 1.5), ("Sample", 2.4, 0.6), ("Analysis", 0.2, 1.85)]
    for t, y, h in rows:
        ax.add_patch(FancyBboxPatch((lx, y), lw_, h, boxstyle="round,pad=0,rounding_size=0.06", fc="#EDEDED", ec="none"))
        ax.text(lx + lw_ / 2, y + h / 2, t, ha="center", va="center", fontsize=10, fontweight="bold")
    X, WB = 1.2, 5.35
    bbox(ax, X, 6.05, WB, 0.7, ["Xiaohongshu notes on camping and outings, 2022–2026", "N = 15,371"], bold=1, fs=9.5)
    bbox(ax, X, 5.05, WB, 0.7, ["Posted 2022–2026 · travel-related, non-advertising · at least 15 characters", "N = 11,018"], bold=1, fs=9)
    barrow(ax, (X + WB / 2, 6.05), (X + WB / 2, 5.75))
    ax.add_patch(Rectangle((X, 3.3), WB, 1.5, fc="white", ec=BK, lw=1.0, ls=(0, (4, 3))))
    mw = 1.22
    ms = [("LLM annotation", ["staging, nearby", "places, affect,", "content type"]), ("Lexicon", ["immediacy cue", "(near time,", "near place)"]),
          ("BERTopic", ["37 categories", "(36 topics +", "noise)"]), ("Metadata", ["photos, likes,", "saves, exposure,", "video"])]
    for i, (t, ls) in enumerate(ms):
        bbox(ax, X + 0.1 + i * (mw + 0.1), 3.4, mw, 1.3, [t] + ls, bold=1, fs=8.8)
    barrow(ax, (X + WB / 2, 5.05), (X + WB / 2, 4.8))
    bbox(ax, X, 2.4, WB, 0.6, ["Analytic sample: N = 10,357 complete cases", "(platform-truncated counts excluded; same sample for all three studies)"], bold=1, fs=9)
    barrow(ax, (X + WB / 2, 3.3), (X + WB / 2, 3.0))
    w3 = (WB - 0.3) / 3
    studies = [["Study 1: topics", "BERTopic, 36 topics", "Eight experience", "families", "Composition by year"],
               ["Study 2: net effects", "(H1–H4)", "Poisson QMLE", "Likes; saves with", "offset log(1 + likes)", "Robustness checks"],
               ["Study 3: configurations", "(RQ1–RQ3)", "fsQCA, within-year", "calibration", "Necessity, sufficiency", "Permutation benchmark"]]
    for i, ls in enumerate(studies):
        x0 = X + i * (w3 + 0.15)
        bbox(ax, x0, 0.2, w3, 1.85, ls, bold=1, fs=8.6)
        barrow(ax, (X + WB / 2, 2.4), (x0 + w3 / 2, 2.05))
    save(fig, out, "fig3_data_processing_flow", dpi=480)


HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "output", "results")
OUT = os.path.join(os.path.dirname(HERE), "output", "figures", "paper")
rd = lambda f: pd.read_csv(os.path.join(RES, f))
TERMS = [("pic_num", "Photo count (per photo)", "H1a"), ("sentiment_z", "Positive affect (per SD)", "H1b"),
         ("photo_guide", "Staging cue", "H2"), ("el_nearby", "Nearby-place information", "H3a/H3b"),
         ("immediacy", "Immediacy cue", "H4")]
LK, SV = "approval_likes", "commitment_star_given_like"
CONDS = [("PHOTO", "Photo count"), ("POS", "Positive affect"), ("STAGE", "Staging cue"),
         ("VICIN", "Nearby-place information"), ("IMMED", "Immediacy cue")]


def clean(ax, grid=None):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=8.5, width=0.8)
    if grid:
        ax.grid(axis=grid, color="#DDDDDD", lw=0.6)
        ax.set_axisbelow(True)


def ptitle(ax, t, fs=10):
    ax.set_title(t, fontsize=fs, fontweight="bold", color=INK, loc="left")


def sample():
    s = rd("analysis_sample.csv")
    s["lnL"] = np.log1p(s["like"])
    s["lnS"] = np.log1p(s["star"])
    s["lnR"] = np.log((s["star"] + 1) / (s["like"] + 1))
    return s


FAM_COL = {"Aesthetic & luxury experiences": "#8B2E1F", "Family farms & team-building": "#2B2B2B", "Hiking & outdoor sports": "#6E6E6E",
           "Urban parks & city-fringe leisure": "#B0B0B0", "Rural idyll & nature viewing": "#6F7A45", "Coastal & hot-spring resorts": "#D9A89C",
           "Festivals, markets & creative events": "#C9A66B", "Gear & lifestyle culture": "#E6E6E6"}


def fig_topics(out):
    sh = rd("paper_topic_year_share.csv").set_index("year")
    n = sh.pop("n")
    order = [c for c in FAM_COL if c in sh.columns]
    fig, ax = plt.subplots(figsize=(5.7, 3.3))
    left = np.zeros(len(sh))
    for c in order:
        v = sh[c].values
        ax.barh(range(len(sh)), v, left=left, color=FAM_COL[c], edgecolor="white", lw=0.6, label=c)
        for i, (l, x) in enumerate(zip(left, v)):
            if x >= 7:
                ax.text(l + x / 2, i, f"{x:.0f}", ha="center", va="center", fontsize=8.5,
                        color="white" if FAM_COL[c] in ("#8B2E1F", "#2B2B2B", "#6E6E6E", "#6F7A45") else INK)
        left += v
    ax.set_yticks(range(len(sh)))
    ax.set_yticklabels([f"{y}  (n = {int(n.loc[y]):,})" for y in sh.index], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of topic-assigned notes (%)", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    clean(ax)
    save(fig, out, "fig6_topics_by_year", dpi=360)


def fig_topic_map(out):
    u = rd("paper_topic_umap.csv")
    c = rd("paper_topic_centroids.csv").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.85, 5.6))
    noise = u[u.topic < 0]
    ax.scatter(noise.x, noise.y, s=1.5, color="#E4E4E4", linewidths=0, rasterized=True)
    for fam, col in FAM_COL.items():
        d_ = u[(u.topic >= 0) & (u.family_en == fam)]
        ax.scatter(d_.x, d_.y, s=2.5, color=col, linewidths=0, alpha=0.8, rasterized=True, label=fam)
    for i, r in c.iterrows():
        ax.text(r.x, r.y, str(int(r.topic) + 1), fontsize=7, ha="center", va="center", color=INK,
                bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec="#444444", lw=0.5))
    ax.set_xticks([])
    ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_linewidth(0.6)
    ax.set_xlabel("UMAP dimension 1", fontsize=9)
    ax.set_ylabel("UMAP dimension 2", fontsize=9)
    h = [plt.Line2D([0], [0], marker="o", ls="", color=col, ms=5, label=f) for f, col in FAM_COL.items()]
    h.append(plt.Line2D([0], [0], marker="o", ls="", color="#CFCFCF", ms=5, label="Noise (unassigned)"))
    ax.legend(handles=h, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)
    save(fig, out, "fig4_topic_map", dpi=480)


def fig_topic_tree(out):
    import io
    from scipy.cluster.hierarchy import dendrogram
    parts = open(os.path.join(RES, "paper_topic_linkage.csv")).read().split("\n\n")
    Z = pd.read_csv(io.StringIO(parts[0]))[["c1", "c2", "dist", "size"]].to_numpy(float)
    names = pd.read_csv(io.StringIO(parts[1])).set_index("topic")
    fig, ax = plt.subplots(figsize=(4.8, 7.4))
    dn = dendrogram(Z, orientation="right", no_labels=True, ax=ax, color_threshold=0, above_threshold_color="#555555")
    order = dn["leaves"]
    ax.set_yticks(5 + 10 * np.arange(len(order)))
    ax.set_yticklabels([names.loc[t, "name_en"] for t in order], fontsize=7.5)
    ax.set_xlim(-0.012, ax.get_xlim()[1])
    for k_, t in enumerate(order):
        ax.scatter(-0.006, 5 + 10 * k_, s=34, marker="s", color=FAM_COL.get(names.loc[t, "family_en"], INK), edgecolor="#333333", linewidths=0.4, zorder=3, clip_on=False)
    ax.set_xlabel("Cosine distance between topic centroids (average linkage)", fontsize=9)
    clean(ax)
    save(fig, out, "fig5_topic_tree", dpi=360)


def fig_desc(out):
    s = sample()
    fig = plt.figure(figsize=(5.70, 4.30))
    axa = fig.add_axes([0.115, 0.585, 0.33, 0.335])
    axb = fig.add_axes([0.585, 0.585, 0.30, 0.335])
    axcb = fig.add_axes([0.915, 0.585, 0.017, 0.335])
    axc = fig.add_axes([0.115, 0.095, 0.865, 0.335])
    ax = axa
    b = np.linspace(0, s[["lnL", "lnS"]].max().max(), 40)
    ax.hist(s.lnL, bins=b, color=LIKE_C, alpha=0.75, label="Likes")
    ax.hist(s.lnS, bins=b, color=BLUE, alpha=0.65, label="Saves")
    ax.set_xlabel("log(1 + count)", fontsize=8.5)
    ax.set_ylabel("Notes", fontsize=8.5)
    ax.legend(frameon=False, fontsize=8)
    ptitle(ax, "(a) Heavy-tailed counts", fs=8.5)
    clean(ax)
    ax.tick_params(labelsize=8)
    ax = axb
    hb = ax.hexbin(s.lnL, s.lnS, gridsize=38, bins="log", cmap="Greys", mincnt=1, linewidths=0.2)
    m = np.linspace(0, s.lnL.max(), 50)
    ax.plot(m, m, color=BLUE, lw=1.2, ls="--", label="Saves = likes")
    ax.set_xlabel("log(1 + likes)", fontsize=8.5)
    ax.set_ylabel("log(1 + saves)", fontsize=8.5)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    clean(ax)
    ax.tick_params(labelsize=8)
    cb = fig.colorbar(hb, cax=axcb)
    cb.ax.tick_params(labelsize=7)
    cb.set_label("Notes (log scale)", fontsize=7.5, labelpad=2)
    ptitle(ax, "(b) Saves track likes", fs=8.5)
    ax = axc
    yrs = sorted(s.year.unique())
    data = [s[s.year == y].lnR.values for y in yrs]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color=BLUE, lw=1.6), whiskerprops=dict(color=INK, lw=0.8),
                    capprops=dict(color=INK, lw=0.8), boxprops=dict(color=INK, lw=0.8))
    for p in bp["boxes"]:
        p.set_facecolor("#E6E6E6")
    ax.tick_params(labelsize=8)
    ax.set_xticklabels([f"{y}\nn = {len(d):,}" for y, d in zip(yrs, data)], fontsize=8)
    ax.set_ylabel("log[(saves + 1) / (likes + 1)]", fontsize=8.5)
    ax.axhline(0, color=GRAY, lw=0.7, ls=":")
    ptitle(ax, "(c) Relative saving by year", fs=8.5)
    clean(ax, "y")
    save(fig, out, "fig7_descriptives", dpi=360)


def fig_contrast(out):
    s = sample()
    cues = [("pic_num", "Photo count", "q"), ("sentiment", "Positive affect", "q"), ("photo_guide", "Staging cue", "b"),
            ("el_nearby", "Nearby places", "b"), ("immediacy", "Immediacy", "b")]
    fig, axes = plt.subplots(2, 5, figsize=(5.7, 3.95), sharey="row")
    for j, (v, lab, kind) in enumerate(cues):
        if kind == "b":
            g = s[v].astype(int)
            labels = ["absent", "present"]
        else:
            g = pd.qcut(s[v].rank(method="first"), 4, labels=False)
            labels = ["Q1", "Q2", "Q3", "Q4"]
        for i, (y, yl, col) in enumerate([("lnL", "Mean log(1 + likes)", LIKE_C), ("lnR", "Mean log saves per like", BLUE)]):
            ax = axes[i, j]
            gm = s.groupby(g)[y].agg(["mean", "std", "count"])
            se = 1.96 * gm["std"] / np.sqrt(gm["count"])
            x = np.arange(len(gm))
            ax.errorbar(x, gm["mean"], yerr=se, color=col, marker="o", ms=5, lw=1.4, capsize=3,
                        ls="-" if kind == "q" else "none")
            if kind == "b":
                ax.plot(x, gm["mean"], color=col, lw=1.0, alpha=0.6)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8.5)
            ax.set_xlim(-0.4, len(gm) - 0.6)
            if j == 0:
                ax.set_ylabel(yl, fontsize=9.5)
            if i == 0:
                ptitle(ax, lab, fs=9.5)
            clean(ax, "y")
    fig.text(0.5, -0.005, "Unadjusted means with 95% confidence intervals; continuous cues grouped in quartiles.",
             ha="center", fontsize=8.5, color=GRAY, style="italic")
    fig.tight_layout()
    save(fig, out, "fig8_cue_contrasts", dpi=360)


def fig_forest(out):
    t = rd("paper_t3_two_stage.csv")
    t = t[t.spec == "primary"]
    fig, axes = plt.subplots(1, 2, figsize=(5.48, 2.95), sharey=True)
    for ax, stage, ttl, col in [(axes[0], LK, "(a) Approval: likes", LIKE_C), (axes[1], SV, "(b) Relative saving: saves per like", BLUE)]:
        s = t[t.stage == stage].set_index("term")
        for i, (k, lab, h) in enumerate(TERMS):
            r = s.loc[k]
            sig = r.p < 0.05
            ax.plot([r.ci_low, r.ci_high], [i, i], color=col if sig else "#9A9A9A", lw=2.0 if sig else 1.2)
            ax.plot(r.irr, i, "D" if sig else "o", ms=6.5, mfc=col if sig else "white", mec=col if sig else "#9A9A9A", mew=1.2)
            ax.text(1.4, i, f"{r.irr:.3f}", va="center", ha="left", fontsize=8.5, fontweight="bold" if sig else "normal",
                    color=INK if sig else GRAY)
        ax.axvline(1.0, color=INK, lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xlim(0.66, 1.62)
        ax.set_xticks([0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4])
        ax.set_xticklabels(["0.7", "0.8", "0.9", "1.0", "1.1", "1.2", "1.4"], fontsize=8.5)
        ax.minorticks_off()
        ptitle(ax, ttl)
        ax.set_xlabel("Incidence rate ratio (95% CI)", fontsize=9)
        clean(ax, "x")
    axes[0].set_yticks(range(len(TERMS)))
    axes[0].set_yticklabels([f"{lab}  [{h}]" for _, lab, h in TERMS], fontsize=9)
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, out, "fig9_study1_effects", dpi=360)


def fig_heat(out):
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    rv = rd("paper_robustness_checks.csv")
    t3 = rd("paper_t3_two_stage.csv")
    t3 = t3[t3.spec == "primary"]
    cols = ["Primary", "Camping\nonly", "Author\nproxies", "Batch\neffects", "No topic\ncontrols"]
    ts = rd("paper_topic_sensitivity.csv")
    rows = []
    for stage, sl in [(LK, "Likes"), (SV, "Saves per like")]:
        for k, lab, h in TERMS:
            pre = ("appr_" if stage == LK else "conv_") + k
            nt = ts[ts.setting == "no content controls"].iloc[0]
            vals = [t3[(t3.stage == stage) & (t3.term == k)].iloc[0]]
            for ck in ("camping_mention_subset", "author_proxies", "batch_fe"):
                vals.append(rv[(rv.check == ck) & (rv.stage == stage) & (rv.term == k)].iloc[0])
            vals.append(type("R", (), {"irr": nt[pre + "_irr"], "p": nt[pre + "_p"]})())
            rows.append((sl, lab, vals))
    M = np.array([[v.irr for v in r[2]] for r in rows])
    P = np.array([[v.p for v in r[2]] for r in rows])
    cmap = LinearSegmentedColormap.from_list("ga", ["#3A3A3A", "#F7F7F7", "#8B2E1F"])
    fig, ax = plt.subplots(figsize=(5.72, 4.0))
    im = ax.imshow(np.log(M), cmap=cmap, norm=TwoSlopeNorm(0, np.log(0.75), np.log(1.25)), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            st = "***" if P[i, j] < .001 else "**" if P[i, j] < .01 else "*" if P[i, j] < .05 else ""
            dark = abs(np.log(M[i, j])) > 0.14
            ax.text(j, i, f"{M[i, j]:.2f}{st}", ha="center", va="center", fontsize=8.5,
                    color="white" if dark else INK, fontweight="bold" if st else "normal")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r[1]}" for r in rows], fontsize=8.8)
    ax.axhline(len(TERMS) - 0.5, color="white", lw=5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_ticks(np.log([0.75, 0.9, 1, 1.1, 1.25]))
    cb.set_ticklabels(["0.75", "0.90", "1.00", "1.10", "1.25"])
    cb.ax.tick_params(labelsize=8)
    cb.set_label("IRR", fontsize=9)
    fig.tight_layout()
    save(fig, out, "fig10_robustness_heatmap", dpi=360)


def fig_spec(out):
    ts = rd("paper_topic_sensitivity.csv")
    items = [("appr_pic_num", "Photo count\n→ likes", LIKE_C), ("appr_sentiment_z", "Positive affect\n→ likes", LIKE_C),
             ("appr_el_nearby", "Nearby-place info\n→ likes", LIKE_C), ("conv_photo_guide", "Staging cue\n→ saves per like", BLUE),
             ("conv_el_nearby", "Nearby-place info\n→ saves per like", BLUE), ("conv_immediacy", "Immediacy cue\n→ saves per like", BLUE)]
    fig, axes = plt.subplots(2, 3, figsize=(5.7, 3.75))
    for ax, (k, lab, col) in zip(axes.ravel(), items):
        d = ts.sort_values(k + "_irr").reset_index(drop=True)
        sig = d[k + "_p"] < 0.05
        x = np.arange(len(d))
        ax.vlines(x, 1.0, d[k + "_irr"], color="#BBBBBB", lw=0.8)
        ax.scatter(x[sig], d[k + "_irr"][sig], color=col, s=26, zorder=3)
        ax.scatter(x[~sig], d[k + "_irr"][~sig], facecolor="white", edgecolor=col, s=26, zorder=3, lw=1.0)
        ax.axhline(1.0, color=INK, lw=0.8, ls="--")
        ax.set_xticks([])
        ax.set_xlabel(f"{len(d)} topic-control settings (sorted)", fontsize=8.5, labelpad=6)
        ptitle(ax, lab)
        clean(ax, "y")
    axes[0, 0].set_ylabel("IRR", fontsize=9)
    axes[1, 0].set_ylabel("IRR", fontsize=9)
    fig.text(0.5, -0.035, "Filled markers: p < .05; open markers: p ≥ .05. Dashed line: IRR = 1.", ha="center", fontsize=8.5,
             color=GRAY, style="italic")
    fig.tight_layout(h_pad=0.6, w_pad=0.8)
    save(fig, out, "fig11_specification_curves", dpi=360)


def fig_truth(out):
    fig, axes = plt.subplots(1, 2, figsize=(5.7, 3.3), sharey=True)
    for ax, (f, ttl, col) in zip(axes, [("qca_truth_table_likes.csv", "(a) High approval (likes)", LIKE_C),
                                       ("qca_truth_table_save.csv", "(b) High relative saving\n(saves per like)", BLUE)]):
        t = rd(f)
        suc = t.sufficient == 1
        ax.scatter(t.incl[~suc], t.PRI[~suc], s=t.n[~suc] / 4 + 15, facecolor="white", edgecolor="#888888", lw=1.0, label="Not sufficient")
        ax.scatter(t.incl[suc], t.PRI[suc], s=t.n[suc] / 4 + 15, color=col, alpha=0.9, edgecolor=INK, lw=0.6, label="Sufficient")
        ax.axvline(0.80, color=INK, lw=0.8, ls="--")
        ax.axhline(0.65, color=INK, lw=0.8, ls="--")
        ax.text(0.801, 0.02, "consistency .80", fontsize=8, rotation=90, va="bottom", ha="left", color=GRAY)
        ax.text(0.43, 0.655, "PRI .65", fontsize=8, va="bottom", ha="left", color=GRAY)
        ax.set_xlim(0.42, 0.92)
        ax.set_ylim(0, 0.95)
        ax.set_xlabel("Raw consistency", fontsize=9)
        ptitle(ax, ttl)
        ax.legend(frameon=False, fontsize=8.2, loc="lower left", markerscale=0.6)
        clean(ax)
    axes[0].set_ylabel("PRI", fontsize=9)
    fig.text(0.5, -0.02, "Each bubble is one of the 32 truth-table rows (area proportional to number of notes).",
             ha="center", fontsize=8.3, color=GRAY, style="italic")
    fig.tight_layout()
    save(fig, out, "fig12_truth_tables", dpi=360)


def fig_qca(out):
    lift = rd("qca_single_condition_lift.csv")
    sol_all = rd("qca_solutions.csv")
    sol = sol_all[(sol_all.spec == "primary") & (sol_all.outcome == "SAVE") & (sol_all.solution_type == "intermediate")]
    likes_sol = sol_all[(sol_all.spec == "primary") & (sol_all.outcome == "LIKES") & (sol_all.solution_type == "intermediate") & (sol_all.path == "SOLUTION")].iloc[0]
    paths = sol[sol.path != "SOLUTION"].reset_index(drop=True)
    total = sol[sol.path == "SOLUTION"].iloc[0]
    fig = plt.figure(figsize=(5.4, 5.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.95], hspace=0.60)
    ax = fig.add_subplot(gs[0])
    y = np.arange(len(CONDS))
    for off, oc, col, lab in [(-0.19, "LIKES", LIKE_C, "Likes (approval)"), (0.19, "SAVE", BLUE, "Saves per like (relative saving)")]:
        v = [float(lift[(lift.outcome == oc) & (lift.condition == c)].lift.iloc[0]) for c, _ in CONDS]
        ax.barh(y + off, v, height=0.34, color=col, label=lab)
        for yi, vi in zip(y + off, v):
            ax.text(vi + 0.002, yi, f"{vi:+.3f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([c[1] for c in CONDS], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Consistency lift over permutation null", fontsize=9)
    ax.set_xlim(0, 0.105)
    ax.legend(fontsize=8.3, frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.30), ncol=2)
    ptitle(ax, "(a) Single-condition lift")
    clean(ax, "x")
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, len(paths) + 2.35)
    ax2.set_ylim(-4.6, len(CONDS) + 0.9)
    ax2.axis("off")
    ptitle(ax2, "(b) Sufficient configurations for high relative saving")
    names = [c[0] for c in CONDS]
    for j, row in paths.iterrows():
        x = 2.6 + j
        ax2.text(x, len(CONDS) + 0.35, f"C{j + 1}", ha="center", fontsize=10, fontweight="bold", color=INK)
        parts = [p.strip() for p in row.path.split("*")]
        for i, nme in enumerate(names):
            yy = len(CONDS) - 1 - i
            if nme in parts:
                ax2.plot(x, yy, "o", ms=9.5, mfc=INK, mec=INK)
            elif "~" + nme in parts:
                ax2.plot(x, yy, "o", ms=9.5, mfc="white", mec=INK, mew=1.5)
                ax2.plot([x - 0.05, x + 0.05], [yy - 0.10, yy + 0.10], color=INK, lw=1.4)
                ax2.plot([x - 0.05, x + 0.05], [yy + 0.10, yy - 0.10], color=INK, lw=1.4)
        ax2.text(x, -1.35, f"{row.cons:.3f}", ha="center", fontsize=9)
        ax2.text(x, -2.10, f"{row.raw_coverage:.3f}", ha="center", fontsize=9)
    for i, (nme, lab) in enumerate(CONDS):
        ax2.text(2.1, len(CONDS) - 1 - i, lab, ha="right", va="center", fontsize=9)
    vy = len(CONDS) - 1 - names.index("VICIN")
    ax2.add_patch(Rectangle((2.28, vy - 0.42), len(paths) - 1 + 0.64, 0.84, fc="none", ec=BLUE, lw=1.4, ls="-"))
    ax2.text(2.1, -1.35, "Consistency", ha="right", fontsize=9, color=GRAY)
    ax2.text(2.1, -2.10, "Raw coverage", ha="right", fontsize=9, color=GRAY)
    ax2.text(-0.15, -2.95, f"Relative-saving solution: cons. {total.solution_cons:.3f}, cov. {total.solution_cov:.3f}.",
             ha="left", fontsize=7.2, fontweight="bold", color=INK)
    ax2.text(-0.15, -3.60, f"Likes: 1 configuration (cons. {likes_sol.solution_cons:.3f}, PRI {likes_sol.solution_pri:.3f}, cov. {likes_sol.solution_cov:.3f}).",
             ha="left", fontsize=7.2, fontweight="bold", color=INK)
    ax2.text(-0.15, -4.25, "Filled circle = present; crossed circle = absent; blank = irrelevant. Red frame: shared core condition.",
             ha="left", fontsize=7.2, color=GRAY)
    save(fig, out, "fig13_study2_configurations", dpi=360)


def fig_xy(out):
    c = rd("qca_calibrated_data.csv")
    sol = rd("qca_solutions.csv")
    sol = sol[(sol.spec == "primary") & (sol.outcome == "SAVE") & (sol.solution_type == "intermediate") & (sol.path != "SOLUTION")].reset_index(drop=True)
    fig, axes = plt.subplots(2, 2, figsize=(5.7, 5.0), sharey=True)
    for j, (ax, row) in enumerate(zip(axes.ravel(), sol.itertuples())):
        parts = [p.strip() for p in row.path.split("*")]
        m = np.ones(len(c))
        for p in parts:
            m = np.minimum(m, 1 - c[p[1:]] if p.startswith("~") else c[p])
        hb = ax.hexbin(m, c.SAVE, gridsize=26, bins="log", cmap="Greys", mincnt=1, extent=(0, 1, 0, 1), linewidths=0.2)
        ax.plot([0, 1], [0, 1], color=BLUE, lw=1.3, ls="--")
        ax.set_xlabel(f"Membership in C{j + 1}", fontsize=9)
        ptitle(ax, f"C{j + 1}  (consistency {row.cons:.3f})")
        clean(ax)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    for ax_ in axes[:, 0]:
        ax_.set_ylabel("Membership in high relative saving", fontsize=9)
    fig.tight_layout(h_pad=1.0, w_pad=1.0, rect=(0, 0, 0.965, 1))
    cb = fig.colorbar(hb, ax=axes, fraction=0.03, pad=0.02)
    cb.ax.tick_params(labelsize=7.5)
    cb.ax.yaxis.tick_left()
    cb.ax.set_title("Notes (log scale)", fontsize=7.5, pad=3)
    save(fig, out, "fig14_xy_plots", dpi=360)


def fig_perm(out):
    pm = rd("qca_permutation.csv")
    sp = rd("qca_specs.csv")
    sp = sp[sp.outcome == "SAVE"].copy()
    fig = plt.figure(figsize=(5.45, 3.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.62)
    ax = fig.add_subplot(gs[0])
    obs_list = []
    for oc, col, lab in [("LIKES", LIKE_C, "Likes"), ("SAVE", BLUE, "Saves per like")]:
        d = pm[pm.outcome == oc]
        null = d[d.perm > 0].max_row_consistency
        obs = float(d[d.perm == 0].max_row_consistency.iloc[0])
        ax.hist(null, bins=22, color=col, alpha=0.55, label=lab)
        obs_list.append((obs, col))
        ax.text(obs + (-0.002 if oc == "SAVE" else 0.002), ax.get_ylim()[1] * (0.70 if oc == "SAVE" else 0.50), f"observed\n{obs:.3f}", color=col, fontsize=8, ha="right" if oc == "SAVE" else "left", va="top")
    ymax = ax.get_ylim()[1]
    for obs, col in obs_list:
        ax.vlines(obs, 0, ymax, color=col, lw=2.0)
    ax.set_ylim(0, ymax * 1.42)
    ax.set_xlabel("Highest row consistency", fontsize=9)
    ax.set_ylabel("Permutations", fontsize=9)
    ax.legend(frameon=False, fontsize=8.2, loc="upper left", title="Permutation null", title_fontsize=8.2)
    ptitle(ax, "(a) Permutation benchmark")
    clean(ax)
    ax = fig.add_subplot(gs[1])
    sp["lab"] = (sp.spec.str.replace("_", " ").str.replace("VICIN", "nearby place").str.replace("PHOTO", "photo count")
                  .str.replace("POS", "positive affect").str.replace("STAGE", "staging").str.replace("IMMED", "immediacy"))
    sp = sp.sort_values(["n_paths", "spec"], ascending=[False, True]).reset_index(drop=True)
    y = np.arange(len(sp))[::-1]
    for yi, r in zip(y, sp.itertuples()):
        if r.n_paths > 0:
            ax.plot([0, r.solution_cons], [yi, yi], color="#BBBBBB", lw=0.8)
            ax.scatter(r.solution_cons, yi, s=30 + r.n_paths * 22, color=BLUE if r.vicin_in_all_paths else GRAY, edgecolor=INK, lw=0.6, zorder=3)
            ax.text(r.solution_cons + 0.07, yi, f"{r.n_paths} path(s); coverage {r.solution_cov:.2f}", va="center", fontsize=7.6)
        else:
            ax.text(0.04, yi, "no sufficient path", va="center", fontsize=7.6, color=GRAY, style="italic")
    ax.set_yticks(y)
    ax.set_yticklabels(sp.lab, fontsize=8)
    ax.set_xlim(0, 1.45)
    ax.set_ylim(-0.7, len(sp) - 0.3)
    ax.set_xlabel("Solution consistency", fontsize=9)
    ptitle(ax, "(b) Sensitivity of the relative-saving solution")
    clean(ax, "x")
    save(fig, out, "fig15_permutation_sensitivity", dpi=360)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (fig_framework, fig_model, fig_flow, fig_topics, fig_topic_map, fig_topic_tree, fig_desc, fig_contrast, fig_forest, fig_heat, fig_spec, fig_truth, fig_qca, fig_xy, fig_perm):
        f(OUT)
        print("saved", f.__name__)
