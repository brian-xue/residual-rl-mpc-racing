"""Who drove a recorded hard case: the MPC alone (``none``), or with the residual evaluated in NumPy (``numpy``)?

    PYTHONPATH=. uv run python results/phase5c/labels.py check                 # do the saved tables say what was driven?
    PYTHONPATH=. uv run python results/phase5c/labels.py migrate --raw DIR     # correct tables that were written before 29 December 2026, and record what was changed

Most recorded hard cases were driven with the residual, some by the MPC alone. The timing program of Phase V-B, which is frozen and which timing.py uses, drives each of them with its own
controller, but writes ``numpy`` in the column ``residual`` for all of them. So 15 of the 341 timed cases had the wrong label. Nothing else was wrong: not the controller, not a time, not a digest.

timing.py now sets the label when a measuring process has ended (``corrected``). ``check`` runs whenever the tables are read. ``migrate`` changes the label in the text of the saved files and
leaves every other character. raw/label_migration.json has the SHA-256 of the text before and after, so the change can be undone and proven (tests/test_phase5c.py).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import lzma
import pathlib

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
TABLES = {"hard": "case", "hard_steps": "case", "notes": "run", "notes_runs": "run"}  # with recorded hard cases in them, and the column with their name. In the notes there are laps, too
REFERENCE, RECORD = "driving_recorded", "label_migration.json"
OPEN = {".csv": open, ".gz": gzip.open, ".xz": lzma.open}


def residual_of(controller: str) -> str:
    """As the programs choose the controller: ``slip-mpc`` is the MPC alone, ``slip-rl:2`` has the policy with seed 2."""
    return "numpy" if controller.partition(":")[2] else "none"


def who_drove(rows: pd.DataFrame) -> pd.Series:
    """Label by case, from rows with ``case`` and ``controller``: those of Phase II, or driving_recorded.csv.xz."""
    return rows.drop_duplicates("case").set_index("case").controller.map(residual_of)


def corrected(d: pd.DataFrame, who: pd.Series) -> pd.DataFrame:
    """The table with the right label in every row of a recorded hard case. Laps are no such cases and keep theirs. No other column is touched."""
    label = d["case" if "case" in d else "run"].map(who)
    if "case" in d and label.isna().any():
        raise ValueError(f"not a recorded hard case: {sorted(set(d.case[label.isna()]))}")
    return d.assign(residual=label.fillna(d.residual))


def wrong(D: dict) -> dict:
    """{table: cases with the wrong label}, for the tables of analysis.py."""
    who, out = who_drove(D[REFERENCE]), {}
    for name, key in TABLES.items():
        label = D[name][key].map(who)
        out[name] = sorted(set(D[name][key][label.notna() & (label != D[name].residual)]))
    return out


def check(D: dict) -> None:
    if bad := {k: len(v) for k, v in wrong(D).items() if v}:
        raise ValueError(f"cases with a label that is not that of their controller: {bad}. For tables from before the correction: results/phase5c/labels.py migrate")


# ----------------------------------------------------------------------------------------------------------------- the saved files
def file_of(raw: pathlib.Path, name: str) -> pathlib.Path:
    return next(p for p in (raw / f"{name}.csv{x}" for x in ("", ".xz", ".gz")) if p.exists())


def text_of(path: pathlib.Path) -> str:
    with OPEN[path.suffix](path, "rt", encoding="utf-8", newline="") as f:
        return f.read()


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def relabelled(text: str, key: str, cases, old: str, new: str) -> tuple[str, int]:
    """The text of a CSV file with another word in the column ``residual`` for these cases: (text, changed rows). Every other character stays."""
    if '"' in text or "\r" in text:
        raise ValueError("only for files without quotes")
    head, *lines = text.split("\n")
    k, r, cases, n = head.split(",").index(key), head.split(",").index("residual"), set(cases), 0
    for i, line in enumerate(lines):
        x = line.split(",")
        if len(x) > k and x[k] in cases:
            if x[r] != old:
                raise ValueError(f"row {i + 2}: {x[r]} and not {old}")
            x[r] = new
            lines[i], n = ",".join(x), n + 1
    return "\n".join([head, *lines]), n


def migrate(raw: pathlib.Path) -> dict:
    path = file_of(raw, REFERENCE)
    who = who_drove(pd.read_csv(path, low_memory=False))
    alone, files, found = set(who.index[who == "none"]), {}, set()
    for name, key in TABLES.items():
        f = file_of(raw, name)
        before, stored = text_of(f), hashlib.sha256(f.read_bytes()).hexdigest()
        cases = sorted(alone & set(pd.read_csv(f, usecols=[key], low_memory=False)[key]))
        found.add(tuple(cases))
        after, n = relabelled(before, key, cases, "numpy", "none")
        with OPEN[f.suffix](f, "wt", encoding="utf-8", newline="", **(dict(preset=9) if f.suffix == ".xz" else {})) as out:
            out.write(after)
        files[f.name] = dict(rows=before.count("\n") - 1, rows_changed=n, cases_changed=len(cases), text_sha256_before=sha(before), text_sha256_after=sha(after), file_sha256_before=stored)
    if len(found) != 1:
        raise ValueError("the tables do not have the same cases")
    return dict(reference=dict(file=path.name, column="controller", sha256=hashlib.sha256(path.read_bytes()).hexdigest()), column="residual", before="numpy", after="none", cases=cases, files=files)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["check", "migrate"])
    ap.add_argument("--raw", type=pathlib.Path, default=HERE / "raw")
    a = ap.parse_args()
    if a.cmd == "migrate":
        if (a.raw / RECORD).exists():
            raise SystemExit(f"{a.raw / RECORD} exists: these tables are corrected already")
        (a.raw / RECORD).write_text(json.dumps(migrate(a.raw), indent=1) + "\n")
    D = {k: pd.read_csv(file_of(a.raw, k), low_memory=False, keep_default_na=False) for k in (*TABLES, REFERENCE)}
    check(D)
    for name, key in TABLES.items():
        d = D[name][D[name][key].isin(set(D[REFERENCE].case))].drop_duplicates(key)
        print(f"{name}: {len(d)} hard cases, {(d.residual == 'none').sum()} by the MPC alone, {(d.residual == 'numpy').sum()} with the residual")


if __name__ == "__main__":
    main()
