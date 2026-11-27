# -*- coding: utf-8 -*-
"""Approval and relative saving: analysis pipeline.

Usage:
    python3 main.py            # run all 10 steps (step 1 loads the frozen embeddings of 11,018 notes; delete data/frozen/embeddings_bge-small-zh-v1.5.npy to recompute them on CPU, ~45 min)
    python3 main.py --from 2   # reuse the step-1 corpus and embeddings
    python3 main.py --from 5 --to 9   # rerun the analysis steps (5-9) only
    python3 main.py --refit    # retrain BERTopic instead of using the frozen topic layer

Steps (see README.md):
    1  01_clean_embed.py         raw CSV -> clean_corpus.csv, embeddings.npy
    2  02_train_bertopic.py      frozen topic layer -> doc_topics.csv, topic_probs.npy, model_selection.json
    3  03_make_family_map.py     topic_names.csv, family_map.csv
    4  10_measure_iut.py         iut_measures.csv, iut_validity.json
    5  17_paper_analysis.py      Study 2: two-stage models with year FE and topic controls,
                                  robustness (paper_*.csv|json), analysis_sample.csv
    6  16_topic_landscape.py     Study 1: topic landscape descriptives (feeds Section 4.1 and Figures 4-5)
    7  18_topic_sensitivity.py   paper_topic_sensitivity.csv
    8  21_fsqca.py               Study 3: fsQCA on analysis_sample.csv, calibration and
                                  permutation within year (qca_*.csv|json)
    9  22_qca_r_check.R          optional: R QCA cross-check of step 8 (qca_r_crosscheck.csv; needs Rscript + QCA)
   10  19_paper_figures.py       figures 1-15 (output/figures/paper/)

All steps run on CPU without network access. Steps run in one process via runpy; logs go to
output/logs/step<N>_*.log.
"""
import argparse
import os
import runpy
import shutil
import subprocess
import sys
import time

# Prevent bytecode generation across main and child processes
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

# Suppress broken TF loading chain (idempotent with code/_tf_guard.py)
for _m in ("tensorflow", "tensorflow.python", "keras"):
    sys.modules.setdefault(_m, None)

ROOT = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(ROOT, "code")
LOGS = os.path.join(ROOT, "output", "logs")
os.makedirs(LOGS, exist_ok=True)
sys.path.insert(0, CODE)  # Allow runpy scripts to import _tf_guard and iut_estlib

STEPS = [
    ("01_clean_embed.py", "Clean corpus and compute sentence embeddings (bge-small-zh-v1.5)"),
    ("02_train_bertopic.py", "Topic layer (frozen BERTopic outputs; --refit to retrain)"),
    ("03_make_family_map.py", "Map topics to experience families"),
    ("10_measure_iut.py", "Measure cues and controls from annotated fields and lexicons"),
    ("17_paper_analysis.py", "Two-stage models with year FE and topic assignment controls, robustness"),
    ("16_topic_landscape.py", "Study 1: topic landscape descriptives (feeds Section 4.1 and Figures 4-5)"),
    ("18_topic_sensitivity.py", "Topic-model sensitivity and NMF/LDA content controls"),
    ("21_fsqca.py", "Study 3: fuzzy-set QCA, tests and robustness"),
    ("22_qca_r_check.R", "Optional: R QCA package cross-check of the fsQCA results"),
    ("19_paper_figures.py", "Figures 1-15"),
]


class Tee:
    """Simultaneously write output to terminal and a log file."""

    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout
        self.stderr = sys.stderr

    def write(self, data):
        # A logging handler created in an earlier step may still hold this stream
        # after the step's log file has been closed; skip the file in that case.
        if not self.file.closed:
            self.file.write(data)
        self.stdout.write(data)

    def flush(self):
        if not self.file.closed:
            self.file.flush()
        self.stdout.flush()

    def isatty(self):
        return False

    def close(self):
        self.file.close()


def main():
    ap = argparse.ArgumentParser(description="Camping Approval and Relative Saving Analysis Pipeline")
    ap.add_argument("--from", dest="frm", type=int, default=1, metavar="N",
                    choices=range(1, len(STEPS) + 1), help="Step number to start from (default 1)")
    ap.add_argument("--to", dest="to", type=int, default=len(STEPS), metavar="N",
                    choices=range(1, len(STEPS) + 1), help="Step number to stop after (inclusive, default last)")
    ap.add_argument("--refit", action="store_true",
                    help="Refit BERTopic model (default uses frozen topic layer to keep results stable)")
    args = ap.parse_args()

    t_all = time.time()
    print(f"Approval and relative-saving pipeline: {len(STEPS)} steps total, running steps {args.frm} to {args.to}")
    for i, (script, desc) in enumerate(STEPS, 1):
        if i < args.frm:
            print(f"[{i}/{len(STEPS)}] Skipping {script} (--from {args.frm})")
            continue
        if i > args.to:
            break
        log_path = os.path.join(LOGS, f"step{i}_{os.path.splitext(script)[0]}.log")
        print(f"\n[{i}/{len(STEPS)}] {desc} ({script}) -> log: {os.path.relpath(log_path, ROOT)}")
        sys.stdout.flush()
        tee = Tee(log_path)
        sys.stdout, sys.stderr = tee, tee
        t0 = time.time()
        old_argv = sys.argv
        sys.argv = [script] + (["--refit"] if args.refit else [])
        try:
            if script.endswith(".R"):
                if shutil.which("Rscript") is None:
                    print("Rscript not found; skipping the optional R cross-check")
                else:
                    res = subprocess.run(["Rscript", os.path.join(CODE, script)], capture_output=True, text=True)
                    print(res.stdout, res.stderr)
                    res.check_returncode()
            else:
                runpy.run_path(os.path.join(CODE, script), run_name="__main__")
        except SystemExit as e:
            # Subscripts (e.g., step 02 frozen branch) may call sys.exit(0) to finish early
            if e.code not in (0, None):
                raise
        finally:
            sys.argv = old_argv
            sys.stdout, sys.stderr = tee.stdout, tee.stderr
            tee.close()
        print(f"[{i}/{len(STEPS)}] Completed in {time.time() - t0:.1f}s")

    print(f"\nSteps {args.frm}-{args.to} completed in {(time.time() - t_all) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
