"""Check that numbers quoted in README.md and note/research-note.tex come from results/*.csv.

Every number with a decimal point or a percent sign is looked up in all results/*.csv cells (including numbers
inside text cells such as "+0.136 (+2.9)"). A number matches when it equals a cell to the precision shown: a value
written as 0.52 matches a cell within 0.005; a percentage such as 12.2% matches 100 x a cell within 0.05. Signs
are ignored. Prints each document's unmatched numbers with a little context; it never changes anything.

    PYTHONPATH=. python scripts/check_doc_numbers.py [docs/results.md ...]"""

import re
import sys

import numpy as np
import pandas as pd

from mts import config as C

NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?:\s?\\?%)?")


def cell_values(old: bool = False) -> np.ndarray:
    """Numbers in the current results files, or in the *_pre_a1.csv copies when old=True."""
    vals = []
    for path in sorted(C.RESULTS_DIR.glob("*.csv")):
        if path.stem.endswith("_pre_a1") != old:
            continue
        for tok in re.findall(r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", path.read_text()):
            vals.append(float(tok))
    return np.unique(np.abs(np.array(vals)))


def matches(v: float, decimals: int, percent: bool, pool: np.ndarray) -> bool:
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    target = pool * 100 if percent else pool
    i = np.searchsorted(target, v - tol)
    return i < len(target) and target[i] <= v + tol


def clean_tex(text: str) -> str:
    body = text.split(r"\begin{document}", 1)[1].split(r"\section*{References}", 1)[0]
    body = re.sub(r"\\includegraphics\[[^\]]*\]", "", body)
    return body.replace("$-$", "").replace(r"\%", "%").replace("--", " ")


def check(text: str, pool: np.ndarray, scale: float = 1.0) -> list:
    """(number as written, context, digits shown, matched) for each number in `text` (times `scale`, which is
    only used for the chance calibration). A percentage counts its decimals after scaling by 100 to a fraction."""
    out = []
    for m in NUMBER.finditer(text):
        raw = m.group().replace(",", "").replace("\\", "").strip()
        percent = raw.endswith("%")
        num = raw.rstrip("%").strip()
        if "." not in num and not percent:
            continue
        decimals = len(num.split(".")[1]) if "." in num else 0
        v = float(num) * scale
        ok = (matches(v, decimals, True, pool) or matches(v, decimals, False, pool)) if percent else (
            matches(v, decimals, False, pool) or matches(v, decimals, True, pool))
        shown = decimals + (2 if percent else 0)           # digits of a fraction the number pins down
        out.append((raw, text[max(0, m.start() - 40): m.end() + 25].replace("\n", " "), shown, ok))
    return out


if __name__ == "__main__":
    pool, old_pool = cell_values(), cell_values(old=True)
    docs = {"README.md": (C.ROOT / "README.md").read_text(),
            "note/research-note.tex": clean_tex((C.ROOT / "note" / "research-note.tex").read_text())}
    for extra in sys.argv[1:]:                      # optional: more markdown files to check the same way
        docs[extra] = (C.ROOT / extra).read_text()
    for name, text in docs.items():
        res = check(text, pool)
        calib = check(text, pool, scale=1.37)
        sharp = [r for r in res if r[2] >= 3]               # 3+ digits of a fraction: a chance match is unlikely
        bad = [r for r in res if not r[3]]
        print(f"\n{name}: {len(res)} numbers, {len(bad)} unmatched. {len(sharp)} pin down 3+ digits, "
              f"{sum(r[3] for r in sharp)} of them match; with every number scaled by 1.37 only "
              f"{sum(r[3] for r in calib if r[2] >= 3)} of those would still match, so coarser numbers "
              f"(1-2 digits) are only weakly checked.")
        for raw, ctx, _, _ in bad:
            tag = "  (matches only a *_pre_a1.csv copy: stale)" if any(r[3] for r in check(raw, old_pool)) else ""
            print(f"  {raw:>8}  ...{ctx}...{tag}")
