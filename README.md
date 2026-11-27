# Approval and relative saving in camping notes on Xiaohongshu

Analysis data, analysis code and annotation prompt for the study of likes (approval) and saves relative to likes (future-visit interest) in 10,357 Xiaohongshu camping notes posted in 2022-2026.

## Contents

```
README.md                 this file
prompt.json               annotation prompt and output fields (Chinese, as used on the notes)
main.py                   pipeline driver (10 steps, logs in output/logs/)
requirements.txt          pinned package versions (Python 3.10)
code/                     analysis scripts
output/results/           result tables and analysis data (CSV, JSON, NPY)
```

Key data files in `output/results/`:

| File | Rows | Content |
|---|---|---|
| `analysis_sample.csv` | 10,357 | Complete cases used in Studies 2 and 3: note ID, collection batch, year, content type, hashed author ID, likes, saves, comments, photo count, positive affect, staging cue, nearby-place information, immediacy cue, five logistics elements |
| `iut_measures.csv` | 11,018 | All cleaned notes with the measured cues, exposure days, text length, video flag and controls |
| `doc_topics.csv`, `topic_probs.npy` | 11,018 | BERTopic topic assignment and topic probabilities (36 topics; -1 = noise) |
| `topic_names.csv`, `family_map.csv` | 36 | Topic names and the eight experience families |
| `paper_*.csv`, `qca_*.csv` | | Result tables of Studies 1-3 |

Post text, account names and profile links are not included. Author IDs are hashed; note IDs are the platform's public note identifiers.

## Pipeline

| Step | Script | Runs from the files in this repository |
|---|---|---|
| 1 | `01_clean_embed.py` | needs the post text |
| 2-3 | `02_train_bertopic.py`, `03_make_family_map.py` | needs the post text |
| 4 | `10_measure_iut.py` | needs the post text |
| 5 | `17_paper_analysis.py` (Study 2) | needs the post text |
| 6-7 | `16_topic_landscape.py`, `18_topic_sensitivity.py` | needs the post text |
| 8 | `21_fsqca.py` (Study 3) | yes, from `analysis_sample.csv` |
| 9 | `22_qca_r_check.R` (optional R `QCA` cross-check) | yes |
| 10 | `19_paper_figures.py` | yes, from the result tables |

```bash
pip install -r requirements.txt
python3 main.py --from 8 --to 10     # fsQCA, R cross-check (needs Rscript and the QCA package) and figures
```

Steps 1-7 are included for transparency; their outputs are in `output/results/`.

## Shared modules

`qcalib.py` (fsQCA engine: calibration, necessity, truth table, Quine-McCluskey, solutions), `iut_estlib.py` (Poisson QMLE, fractional logit and OLS with author-clustered standard errors) and `_tf_guard.py` (blocks a broken TensorFlow plug-in from being imported by umap and bertopic).
