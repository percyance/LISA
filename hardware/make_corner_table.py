"""Table of the high-pass resistors of the board for the corner of every recording (Supplementary Table 4).

Reads the corners of LISA from config/corners.yaml (lisa.config.corners: {dataset: {session: corner_hz}}), groups the
sessions of a dataset that share a corner, and gives for each corner the E96 pair R5, R4 = 2 R5 (quality factor within
1 % of 0.707) with C6 = C7 = 10 nF whose circuit corner 1 / (2 pi C sqrt(R4 R5)) is closest to it (lisa.circuit.e96_pair).
Prints the table as Markdown, or with --update-readme replaces the table between the corner-table markers of
hardware/README.md.
  python hardware/make_corner_table.py
  python hardware/make_corner_table.py --update-readme
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml

from lisa import circuit, config

ORDER = ("human", "monkey_i", "monkey_n", "monkey_lni", "rat", "mouse")
PAPER_NAME = {"human": "Human", "monkey_i": "Monkey I", "monkey_n": "Monkey N", "monkey_lni": "Monkeys L, Ni",
              "rat": "Rat", "mouse": "Mouse"}
README = Path(__file__).resolve().parent / "README.md"
BEGIN, END = "<!-- corner-table:begin -->", "<!-- corner-table:end -->"


def corner_of(v) -> float:
    """Corner in Hz of one session entry (a number, or a mapping with a ``corner_hz`` or ``corner`` field)."""
    if isinstance(v, dict):
        v = v.get("corner_hz", v.get("corner"))
    return float(v)


def kohm(r: float) -> str:
    """Resistance in kilohms with three significant digits, as on the E96 labels."""
    return f"{r:.{2 if r < 10 else 1}f}"


def rows(corners: dict) -> list:
    """(dataset name, number of sessions, first session, corner, E96 pair) per dataset and corner."""
    out = []
    for ds in [d for d in ORDER if d in corners] + sorted(d for d in corners if d not in ORDER):
        groups = {}
        for ses, v in (corners[ds] or {}).items():
            groups.setdefault(corner_of(v), []).append(str(ses))
        for fc in sorted(groups):
            ses = sorted(groups[fc])
            out.append((PAPER_NAME.get(ds, ds), len(ses), ses[0], fc, circuit.e96_pair(fc)))
    return out


def markdown(corners: dict) -> str:
    lines = ["| Dataset | Sessions | First session | Corner (Hz) | R5 (kΩ) | R4 (kΩ) | Circuit corner (Hz) | Q |",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    for name, n, first, fc, p in rows(corners):
        lines.append(f"| {name} | {n} | {first} | {fc:g} | {kohm(p.r5_kohm)} | {kohm(p.r4_kohm)} | "
                     f"{p.corner_hz:.0f} | {p.q:.3f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corners", help="a YAML file in the format of config/corners.yaml (default: the shipped one)")
    ap.add_argument("--update-readme", action="store_true", help="write the table into hardware/README.md")
    a = ap.parse_args()
    if a.corners:
        with open(a.corners) as f:
            corners = yaml.safe_load(f) or {}
    else:
        try:
            corners = config.corners()
        except FileNotFoundError as e:
            raise SystemExit(f"{e}: config/corners.yaml is written by the st-SNR step (scripts/st_snr_*.py)")
    table = markdown(corners)
    if not a.update_readme:
        print(table)
        return
    text = README.read_text(encoding="utf-8")
    block = f"{BEGIN}\n{table}\n{END}"
    new, n = re.subn(re.escape(BEGIN) + r".*?" + re.escape(END), lambda _: block, text, flags=re.S)
    if n != 1:
        raise SystemExit(f"{README}: the markers {BEGIN} ... {END} were not found exactly once")
    README.write_text(new, encoding="utf-8")
    print(f"updated {README}")


if __name__ == "__main__":
    main()
