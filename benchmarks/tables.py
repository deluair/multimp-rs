"""Render or verify the two README tables from the committed measurement."""
import json
import statistics
import sys
from pathlib import Path

d = json.loads(Path("benchmarks/results.json").read_text())
empirical = [
    "| Outcome and method | Rows | Missing | Full mean | Observed mean | Imputed subset mean | Pooled mean | SE | FMI |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for name, v in d["empirical"].items():
    fields = ("full_mean", "observed_mean", "missing_mean", "pooled_mean", "se", "fmi")
    cells = ["—" if v[k] is None else f"{v[k]:.4f}" for k in fields]
    empirical.append(f"| {name} | {v['rows']:,} | {v['missing']:,} | " + " | ".join(cells) + " |")

timing = [
    "| Engine | Workers | Median ms | Time / Rust (4) | Max cell diff | Max checksum diff |",
    "|---|---:|---:|---:|---:|---:|",
]
names = {"rust": "Rust", "clang": "Clang C", "rust_serial": "Rust", "clang_serial": "Clang C",
         "numpy": "Python / NumPy", "R": "Base R"}
for k, name in names.items():
    if k not in d["samples_ms"] and k == "R" and d["R"] is None:
        continue
    samples = d["samples_ms"][k]
    ms = d["median_ms"][k]
    ratio = d["speedup_vs"][k]
    err = d["element_max_abs"][k]
    check = d["checksum_max_abs"][k]
    if (len(samples) != 9 or statistics.median(samples) != ms or
            ms/d["median_ms"]["rust"] != ratio or max(err, check) > 1e-10):
        raise ValueError(k)
    timing.append(f"| {name} | {d['workers'][k]} | {ms:.6f} | {ratio:.3f}× | {err:.4g} | {check:.4g} |")

path = Path("README.md")
doc = path.read_text()
for key, lines in (("empirical", empirical), ("timing", timing)):
    a = f"<!-- {key} -->"
    b = f"<!-- /{key} -->"
    start = doc.index(a) + len(a)
    doc = doc[:start] + "\n" + "\n".join(lines) + "\n" + doc[doc.index(b, start):]
if "--record" in sys.argv:
    path.write_text(doc)
elif doc != path.read_text():
    sys.exit("README tables differ from benchmarks/results.json")
