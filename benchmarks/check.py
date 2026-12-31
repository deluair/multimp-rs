"""Cross-language moment parity and independent SciPy inference checks."""
import json
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy import stats


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def measure(exe):
    lines = command(exe).splitlines()
    return list(map(float, lines[:9])), list(map(float, lines[9:13])), lines[13:]


n, m = 32768, 64
i = np.arange(n * m).reshape(n, m)
q = ((i * 17 + i // 73) % 1024) / 256.0
u = ((i * 31 + i // 113) % 512 + 1) / 512.0
rust, rs, inference = measure("target/release/kernel")
clang, cs, _ = measure("target/reference")
python = []
for run in range(12):
    start = time.perf_counter()
    mean = q.mean(axis=1)
    within = u.mean(axis=1)
    between = q.var(axis=1, ddof=1)
    total = within + (1 + 1 / m) * between
    if not (np.isfinite(total).all() and (within > 0).all() and (u >= 0).all()):
        raise ValueError("invalid inputs")
    elapsed = time.perf_counter() - start
    if run >= 3:
        python.append(elapsed)

checks = [float(np.cumsum(x)[-1]) for x in (mean, within, between, total)]
if checks != rs or checks != cs:
    raise ArithmeticError((checks, rs, cs))

r = (1 + 1 / m) * between[0] / within[0]
old = (m - 1) * (1 + 1 / r) ** 2
observed = 37 * 38 / 40 / (1 + r)
df = old * observed / (old + observed)
fmi = (r + 2 / (df + 3)) / (1 + r)
p = 2 * stats.t.sf(abs(mean[0]) / np.sqrt(total[0]), df)
b = q[:2].reshape(m, 2)
cov = np.diag(u[:2].reshape(m, 2).mean(axis=0)) + (1 + 1 / m) * np.cov(b.T)
w = b.mean(axis=0) @ np.linalg.solve(cov, b.mean(axis=0))
expected = [df, fmi, p, w, stats.chi2.sf(w, 2)]
actual = list(map(float, " ".join(inference).split()))
np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)
# Exercise the CSV front end and the large-df limit of the t tail.
for delta in (0.0, 0.00001, 0.001, 0.01):
    csv = subprocess.check_output(
        ["target/release/multimp-cli", "pool"],
        input=f"1,1\n{1 + delta},1\n", text=True,
    )
    tail = float(csv.strip().split(",")[-1])
    extra = 0.75 * delta ** 2
    nu = ((1 + extra) / extra) ** 2 if extra else np.inf
    target = 2 * stats.t.sf((1 + delta / 2) / np.sqrt(1 + extra), nu)
    np.testing.assert_allclose(tail, target, rtol=1e-10, atol=0)

samples = {"rust": rust, "clang": clang, "numpy": python}
medians = {k: statistics.median(v) for k, v in samples.items()}
cpu = platform.processor()
if platform.system() == "Darwin":
    cpu = command("sysctl", "-n", "machdep.cpu.brand_string")
result = {
    "utc": datetime.now(timezone.utc).isoformat(),
    "host": platform.platform(), "cpu": cpu,
    "rustc": command("rustc", "-V"),
    "clang": command("clang", "--version").splitlines()[0],
    "c_flags": "-O3 -ffp-contract=off",
    "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
    "kernel": "pool_batch", "estimands": n, "imputations": m, "warmups": 3,
    "samples_seconds": samples, "median_seconds": medians,
    "speedup_vs": {k: medians[k] / medians["rust"] for k in ("clang", "numpy")},
    "checksums": dict(zip(("rust", "clang", "numpy"), (rs, cs, checks))),
    "checksum_order": ["mean", "within", "between", "total"],
    "inference_order": ["df", "fmi", "p", "wald", "wald_p"],
    "rust_inference": actual, "scipy_inference": expected,
}
Path("benchmarks/results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print("Exact checksums and SciPy inference passed", medians)
