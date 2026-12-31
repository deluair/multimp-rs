"""Same-host real panel comparison and independent inference checks."""
import hashlib
import io
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels.api as sm
from scipy import stats

CLI = "target/release/multimp-cli"
KERNEL = "target/release/kernel"
M = 16
W = 21
FIELDS = ["mean", "within", "between", "total"]
DATA = Path("data")
TARGET = Path("target")


def command(*args, stdin=None):
    return subprocess.check_output(args, text=True, input=stdin).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_text(x):
    f = io.StringIO()
    np.savetxt(f, x, delimiter=",", fmt="%.17g")
    return f.getvalue()


def cli(*args, x=None):
    out = command(CLI, *args, stdin=csv_text(x) if x is not None else None)
    return np.loadtxt(io.StringIO(out), delimiter=",", skiprows=1, ndmin=2)


def diff(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-10, equal_nan=False)
    return float(np.max(np.abs(np.asarray(a) - b)))


def inference():
    cms = DATA / "cms_hcris_fy2024_sth.csv"
    d = pd.read_csv(cms)
    x = sm.add_constant(d[["rural", "teaching"]].to_numpy())
    fit = sm.OLS(d.alos.to_numpy(), x).fit()
    ids = d.cluster_id.to_numpy()
    refs = {"classical": fit.cov_params(),
            "hac:4": fit.get_robustcov_results("HAC", maxlags=4, use_correction=False).cov_params(),
            "crv1": fit.get_robustcov_results("cluster", groups=ids).cov_params()}
    for i in range(4):
        refs[f"hc{i}"] = fit.get_robustcov_results(f"HC{i}").cov_params()
    # Independent residual-space adjustment (Rust works in coefficient space).
    bread = np.linalg.inv(x.T @ x)
    groups = np.unique(ids)
    for kind, power in (("crv2", 0.5), ("crv3", 1)):
        meat = np.zeros_like(bread)
        for g in groups:
            mask = ids == g
            z = x[mask]
            eig, v = np.linalg.eigh(np.eye(len(z)) - z @ bread @ z.T)
            score = z.T @ v @ ((v.T @ fit.resid[mask]) / eig**power)
            meat += np.outer(score, score)
        if power == 1:
            meat *= (len(groups) - 1) / len(groups)
        refs[kind] = bread @ meat @ bread
    errors = {}
    for key, cov in refs.items():
        cols = "alos,rural,teaching" + (",cluster_id" if key.startswith("crv") else "")
        result = cli("ols", key, "--csv", cms, cols)
        errors[key] = diff(result[:, 1:3], np.column_stack([fit.params, cov.diagonal()]))
    for delta in (0., .00001, .001, .01):
        tail = cli("pool", x=[[1, 1], [1 + delta, 1]])[0, -1]
        extra = .75 * delta**2
        nu = ((1 + extra) / extra)**2 if extra else np.inf
        errors[f"tail_{delta}"] = diff(tail, 2 * stats.t.sf((1+delta/2)/np.sqrt(1+extra), nu))
    return errors


def empirical():
    # Held-out outcomes are for validation only. Historical gaps have no ground truth.
    bank = pd.read_csv(DATA / "fdic_call_2026q3.csv")
    cms = pd.read_csv(DATA / "cms_hcris_fy2024_sth.csv")
    fed = pd.read_csv(DATA / "fed_chgdel_quarterly.csv")
    cases = {
        "FDIC NIMY": np.column_stack([np.log(bank.ASSET), bank.EQ/bank.ASSET, bank.NIMY]),
        "CMS ALOS": np.column_stack([cms.beds, cms.rural, cms.teaching, cms.alos]),
        "Fed del_cre": fed[["chg_total", "del_total", "del_cre"]].to_numpy(),
    }
    results = {}
    for label, raw in cases.items():
        x = raw.copy()
        held = not np.isnan(x[:, -1]).any()
        if held:
            x[np.random.default_rng(42).random(len(x)) < .2, -1] = np.nan
        missing = np.isnan(x[:, -1])
        models = {"PMM": ["fcs", "20", "42", "10", "2", "reg,"*(x.shape[1]-1)+"pmm:5"]}
        if not held:
            models["MCMC"] = ["mcmc", "20", "42", "100", "5"]
        for name, args in models.items():
            source = (["--csv", DATA / "fed_chgdel_quarterly.csv", "chg_total,del_total,del_cre"]
                      if not held else [])
            out = command(CLI, *args, *source, stdin=csv_text(x) if held else None)
            y = np.loadtxt(io.StringIO(out), delimiter=",")[:, -1].reshape(20, len(x))
            np.testing.assert_array_equal(y[:, ~missing], np.tile(x[~missing, -1], (20, 1)))
            if name == "PMM" and not np.isin(y[:, missing], x[~missing, -1]).all():
                raise ValueError("non-donor PMM draw")
            q = y.mean(axis=1)
            u = y.var(axis=1, ddof=1) / len(x)
            pooled = cli("pool", str(len(x)-1), x=np.column_stack([q, u]))[0]
            total = u.mean() + 1.05 * np.var(q, ddof=1)
            ratio = 1.05 * np.var(q, ddof=1) / u.mean()
            obs = (len(x)-1)*len(x)/(len(x)+2)/(1+ratio)
            df = 1/(1/obs+(ratio/(1+ratio))**2/19)
            fmi = (ratio + 2/(df+3))/(1+ratio)
            expected = [q.mean(), u.mean(), q.var(ddof=1), total, df, ratio/(1+ratio),
                        fmi, 2*stats.t.sf(abs(q.mean())/np.sqrt(total), df)]
            err = diff(pooled, expected)
            # Two pooled estimates with non-diagonal within-imputation covariance.
            estimates = np.column_stack([q, x[:, 0].mean()*np.ones(len(q))])
            covs = np.array([np.cov(v, x[:, 0])/len(x) for v in y])
            cols = np.column_stack([estimates, covs[:, 0, 0], covs[:, 1, 0], covs[:, 1, 1]])
            # Test a nearby joint null to exercise nonzero chi-square tails.
            cols[:, :2] -= estimates[0] - np.sqrt(covs[0].diagonal())
            a = cols[:, :2].mean(axis=0)
            v = covs.mean(axis=0) + 1.05*np.cov(cols[:, :2].T)
            w = a @ np.linalg.solve(v, a)
            werr = diff(cli("wald", "2", x=cols)[0], [w, 2, stats.chi2.sf(w, 2)])
            results[label+" "+name] = dict(rows=len(x), missing=int(missing.sum()),
                full_mean=float(raw[:, -1].mean()) if held else None,
                observed_mean=x[~missing, -1].mean(), pooled_mean=pooled[0],
                se=np.sqrt(pooled[3]), df=pooled[4], fmi=pooled[6],
                missing_mean=y[:, missing].mean(), scalar_max_error=err, wald_max_error=werr)
    return results


def prepare():
    raw = pd.read_csv(DATA / "ff49_daily_2000_2026.csv.gz").to_numpy()[:, 1:].copy()
    n, series = raw.shape
    mask = np.random.default_rng(42).random(raw.shape) < .1
    # Observed peer return, excluding the target even in training rows.
    obs = np.where(mask, 0., raw)
    peers = (obs.sum(axis=1, keepdims=True)-obs)/((~mask).sum(axis=1, keepdims=True)-(~mask))
    y = np.where(mask, np.nan, raw)
    path = TARGET / "panel.bin"
    np.savetxt(TARGET / "masked.csv", np.column_stack([peers.T.ravel(), y.T.ravel()]), delimiter=",")
    command(KERNEL, "prepare", TARGET / "masked.csv", path)
    x = np.fromfile(path, "<f8").reshape(series, n, M)
    if not (x[~mask.T] == raw.T[~mask.T, None]).all() or not np.isin(x[mask.T], raw[~mask]).all():
        raise ValueError("invalid PMM panel")
    return x, path, int(mask.sum())


def numpy_pool(x):
    # Series blocks keep temporary prefix arrays bounded.
    result = np.empty((len(x), x.shape[2]-W+1, 4))
    def rolling(a):
        prefix = np.cumsum(a, axis=1)
        s = prefix[:, W-1:].copy()
        s[:, 1:] -= prefix[:, :-W]
        return s
    for block, out in zip(x, result):
        q = rolling(block)/W
        u = (rolling(block*block)-W*q*q)/(W*(W-1))
        a = q.mean(axis=0)
        b = u.mean(axis=0)
        d = ((q-a)**2).sum(axis=0)/(M-1)
        total = b+(1+1/M)*d
        if not (np.isfinite(total).all() and (b > 0).all() and (u >= 0).all()):
            raise ValueError("invalid moments")
        out[:, 0], out[:, 1], out[:, 2], out[:, 3] = a, b, d, total
    return result.reshape(-1, 4)


def measure():
    x, path, missing = prepare()
    series, n, m = x.shape
    engines = {"rust": [KERNEL], "clang": ["target/reference"]}
    if shutil.which("Rscript"):
        engines["R"] = ["Rscript", "--vanilla", "benchmarks/reference.R"]
    engines.update({"rust_serial": [KERNEL], "clang_serial": ["target/reference"]})
    workers = {k: 4 if k in ("rust", "clang") else 1 for k in [*engines, "numpy"]}
    samples, arrays = {}, {}
    for name, exe in engines.items():
        dest = TARGET / (name+".bin")
        lines = command(*exe, str(n), str(series), path, dest, str(workers[name])).splitlines()
        samples[name] = list(map(float, lines))
        arrays[name] = np.fromfile(dest, "<f8").reshape(-1, 4)
    x = np.ascontiguousarray(x.transpose(0, 2, 1))
    samples["numpy"] = []
    for i in range(12):
        start = time.perf_counter()
        y = numpy_pool(x)
        ms = (time.perf_counter()-start)*1000
        if i >= 3:
            samples["numpy"].append(ms)
    arrays["numpy"] = y
    if any(len(s) != 9 or min(s) <= 0 for s in samples.values()):
        raise ValueError("invalid sample set")
    times = {k: statistics.median(v) for k, v in samples.items()}
    checks = {k: [math.fsum(col) for col in arr.T] for k, arr in arrays.items()}
    return dict(kernel="21-session rolling means, IID mean variances, Rubin moments",
                warmups=3, workers=workers,
                series=series, sessions=n, observations=series*n, masked=missing, imputations=m,
                windows=len(y), input_sha256=sha(path), samples_ms=samples, median_ms=times,
                speedup_vs={k: t/times["rust"] for k, t in times.items()},
                checksum_order=FIELDS, checksums=checks,
                checksum_max_abs={k: diff(v, np.array(checks["rust"])) for k, v in checks.items()},
                element_max_abs={k: diff(v, arrays["rust"]) for k, v in arrays.items()})


def main():
    hashes = {}
    manifest = (DATA / "MANIFEST.md").read_text()
    for line in manifest.splitlines():
        if ".csv|" in line or ".csv.gz|" in line:
            _, name, _, rows, cols, digest, _ = line.split("|")
            f = DATA / name
            if sha(f) != digest or pd.read_csv(f).shape != (int(rows), int(cols)):
                raise ValueError(name)
            hashes[name] = digest
    if len(hashes) != 4:
        raise ValueError("incomplete manifest")
    cpu = platform.processor()
    if platform.system() == "Darwin":
        cpu = command("sysctl", "-n", "machdep.cpu.brand_string")
    result = dict(utc=datetime.now(timezone.utc).isoformat(), host=platform.platform(),
                  cpu=cpu, logical_cpus=os.cpu_count(), rustc=command("rustc", "-V"),
                  clang=command("clang", "--version").splitlines()[0],
                  rustflags=os.environ["RUSTFLAGS"], c_flags=os.environ["CFLAGS"],
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  statsmodels=sm.__version__, pandas=pd.__version__,
                  R=command("Rscript", "--version") if shutil.which("Rscript") else None,
                  sha256=hashes, inference_max_abs=inference(), empirical=empirical(), **measure())
    dest = Path("benchmarks") if "--record" in sys.argv else TARGET
    (dest / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("Verified parity", result["element_max_abs"], "median ms", result["median_ms"])


if __name__ == "__main__":
    main()
