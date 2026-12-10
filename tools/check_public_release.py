#!/usr/bin/env python3
"""Fail when a public commit would add a path that must stay private.

Run directly or through the versioned pre-push hook::

    python tools/check_public_release.py --tree
    python tools/check_public_release.py --staged

The check is intentionally small: it blocks known sensitive path families,
oversized files, and obvious credential strings. It is not a substitute for
reviewing the staged diff.
"""
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Path families that must never be pushed to the public repository.
FORBIDDEN = [
    (r"(^|/)tickets_large_first_reply_label\.csv$", "raw ticket export"),
    (r"(^|/)faiss_metadata\.parquet$", "FAISS metadata with ticket text"),
    (r"_details\.json$", "per-ticket evaluation record"),
    (r"_interim\.json$", "per-ticket interim record"),
    (r"(^|/)judge_cache_.*\.db$", "regenerable judge cache"),
    (r"(^|/)_validate_.*\.db$", "regenerable validation cache"),
    (r"(^|/)(EMAILS|HUMAN_EVAL_COMBINED_PLAN|SECOND_RATER_CHECKLIST)\.md$", "private correspondence"),
    (r"^revision_ieee_access/02_human_study/results/(?!e[12]/|combined_full/)[^/]+/", "unknown rater directory"),
    (r"(^|/)rater_(?!e[12]_)[a-z0-9]+_", "real-name rater file"),
    (r"(^|/)human_eval_(?!agreement|combined|e[12]_)[a-z0-9]+_(summary|alignment|item_level|length|preferences|flags|sensitivity)", "real-name rater file"),
    (r"^revision_ieee_access/02_human_study/packages/", "study package"),
    (r"^revision_ieee_access/03_manuscript/", "publication or submission file"),
    (r"^revision_ieee_access/04_submission/", "submission staging"),
    (r"^revision_ieee_access/05_overleaf/", "manuscript build assets"),
    (r"^review/", "review materials"),
    (r"^session-.*\.md$", "local session transcript"),
    (r"^READY_TO_UPLOAD", "submission bundle"),
    (r"^SUBMISSION_PRIVATE/", "private submission material"),
    (r"^SUBMISSION_README\.md$", "submission instructions"),
    (r"^(paper|access_revision|access)\.(pdf|tex)$", "manuscript file"),
    (r"(^|/)(ieeeaccess|IEEEtran)\.(cls|bst)$", "IEEE publication class"),
    (r"(^|/)(supplementary|response_to_reviewers|cover_letter)\.(tex|pdf)$", "publication file"),
    (r"^IEEE_Access_(Final|Verification)", "submission or verification bundle"),
    (r"^(IEEE_Access \(14\)|Predicting_Users_Mobility|The Same Reranking).*\.pdf$", "unrelated PDF"),
    (r"^(FIGURE_CAPTIONS|FIGURE_SPECS|IEEE_ACCESS_|PAPER_OUTLINE|PAPER_STORY|STATUS_REPORT|SIKDD_OVERLAP_AUDIT).*\.md$", "internal planning note"),
    (r"^(build_access_revision|build_final_package|build_submission_assets|highlight_manuscript)\.py$", "manuscript or packaging tooling"),
    (r"^experiments/(37_flatten_submission|40_reorder_bibliography|43_format_generated_table)\.py$", "manuscript formatting tooling"),
    (r"^(cov-1|p[0-9]+-[0-9]+|pg[0-9]+-[0-9]+)\.png$", "page screenshot"),
    (r"^paper_ieee_access\.egg-info/", "generated package metadata"),
    (r"^notebooks/(00_retrieval_and_data_analysis\.md|08_paper_companion\.ipynb|companion_foundations\.py)$", "draft export with ticket text"),
]

SECRETS = [
    (re.compile(r"sk-or-[A-Za-z0-9_-]{16,}"), "OpenRouter key"),
    (re.compile(r"sk-proj-[A-Za-z0-9_-]{16,}"), "OpenAI key"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "AWS access key"),
    (re.compile(r"ghp_[A-Za-z0-9]{36}"), "GitHub token"),
    (re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"), "private key"),
]

TEXT_SUFFIXES = {".py", ".md", ".json", ".csv", ".txt", ".yaml", ".yml", ".tex", ".ipynb", ".toml", ".cfg", ".ini"}
MAX_BYTES = 200 * 1024 * 1024


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True, errors="replace")


def paths(mode: str) -> list[str]:
    if mode == "staged":
        return [p for p in git("diff", "--cached", "--name-only", "--diff-filter=ACMR").splitlines() if p]
    return [p for p in git("ls-tree", "-r", "--name-only", "HEAD").splitlines() if p]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--staged", action="store_true", help="check the index instead of HEAD")
    parser.add_argument("--tree", action="store_true", help="check HEAD (the default)")
    args = parser.parse_args()
    mode = "staged" if args.staged else "tree"

    problems: list[str] = []
    for path in paths(mode):
        for pattern, reason in FORBIDDEN:
            if re.search(pattern, path, re.I):
                problems.append(f"forbidden path ({reason}): {path}")
                break
        full = ROOT / path
        if full.is_file() and full.stat().st_size > MAX_BYTES:
            problems.append(f"file exceeds {MAX_BYTES // (1024 * 1024)} MB: {path}")

        if full.is_file() and full.suffix.lower() in TEXT_SUFFIXES and full.stat().st_size < 2_000_000:
            try:
                text = full.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for pattern, label in SECRETS:
                if pattern.search(text):
                    problems.append(f"possible {label} in: {path}")

    if problems:
        print("public-release check failed:")
        for problem in problems:
            print("  -", problem)
        return 1
    print(f"public-release check passed ({mode}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
