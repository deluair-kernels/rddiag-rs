"""Measure seven independent launches per engine on the same return pairs."""

import csv
import gzip
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STATA = os.environ.get(
    "STATA", "/Applications/StataNow/StataSE.app/Contents/MacOS/stata-se"
)
R = os.environ.get("RSCRIPT", "Rscript")
H = "0.05005"
RUNS = 7


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pairs(path):
    with gzip.open(ROOT / "data/ff49.csv.gz", "rt") as stream, path.open("w") as out:
        rows = csv.reader(stream)
        names = next(rows)[1:]
        previous = next(rows)
        start = previous[0]
        out.write("x,y\n")
        n = 0
        for row in rows:
            assert row[0] > previous[0] and len(row) == len(previous) == len(names) + 1
            for x, y in zip(previous[1:], row[1:], strict=True):
                assert math.isfinite(float(x)) and math.isfinite(float(y))
                out.write(f"{x},{y}\n")
                n += 1
            previous = row
    return {
        "rows": n,
        "industries": len(names),
        "start": start,
        "end": previous[0],
        "sha256": digest(path),
        "h": float(H),
    }


def output(*args):
    return (
        subprocess.check_output(args, text=True, stderr=subprocess.STDOUT)
        .strip()
        .splitlines()[0]
    )


def measure(tmp):
    path = tmp / "pairs.csv"
    workload = pairs(path)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    bench = ROOT / "benchmarks"
    target = ROOT / "target"
    pinned = {
        "lrdrobust.mlib": "1d20d3bfabda1aed6ca0a987ebdc04c50bc35ce2b820196108429ad381fcb457",
        "rdbwselect.ado": "11b5e95993292b1690ef66656bb2afbbe39180b6f8ffe586c8ab7d41d8c6d712",
        "rdrobust.ado": "1a22319ccfde5642c7ad9444cc00011012ed6f838dd19c4855e639ba3a3270b6",
    }
    for filename, sha in pinned.items():
        path_ado = target / "ado" / filename
        if not path_ado.is_file() or digest(path_ado) != sha:
            raise ValueError(
                f"Missing or different {filename}. See README for pinned Stata files."
            )
    flags = ["-O3", "-mcpu=native"]
    subprocess.run(
        ["clang", *flags, bench / "kernel.c", "-o", tmp / "clang"], check=True
    )
    subprocess.run(
        ["cargo", "build", "--release", "--example", "kernel"],
        cwd=ROOT,
        env=dict(env, RUSTFLAGS="-C target-cpu=native"),
        check=True,
    )
    commands = {
        "Rust": [target / "release/examples/kernel"],
        "Clang": [tmp / "clang"],
        "NumPy": [sys.executable, bench / "kernel.py"],
        "R": [R, "--vanilla", bench / "kernel.R"],
        "Stata regress": [STATA, "-b", "do", bench / "bench_stata.do"],
        "Stata rdrobust": [STATA, "-b", "do", bench / "bench_stata.do"],
    }
    runs = {name: [] for name in commands}
    for i in range(RUNS):
        names = list(commands)
        for name in names[i % len(names) :] + names[: i % len(names)]:
            cmd = [*commands[name], path, H]
            receipt = tmp / f"result-{i}-{name.replace(' ', '')}.txt"
            if name.startswith("Stata"):
                cmd.extend([receipt, name.split()[1], target / "ado"])
            start = time.perf_counter_ns()
            raw = subprocess.check_output(cmd, cwd=tmp, text=True, env=env)
            wall = (time.perf_counter_ns() - start) / 1e6
            if name.startswith("Stata"):
                if not receipt.exists():
                    raise RuntimeError((tmp / "bench_stata.log").read_text()[-800:])
                raw = receipt.read_text()
                version, se_flag = raw.split()[4:]
                assert se_flag == "1"
            ms, jump, se, n = map(float, raw.split()[:4])
            assert ms > 0 and wall >= ms and n > 0 and se > 0
            print(i, name, ms, wall, jump, se, n, flush=True)
            runs[name].append(
                {
                    "compute_ms": ms,
                    "wall_ms": wall,
                    "jump": jump,
                    "hc0": se,
                    "active": int(n),
                }
            )
    ref = runs["Rust"][0]
    engines = {}
    for name, values in runs.items():
        assert all(v["active"] == ref["active"] for v in values)
        errors = {k: max(abs(v[k] - ref[k]) for v in values) for k in ("jump", "hc0")}
        assert max(errors.values()) <= 1e-10, (name, errors)
        engines[name] = dict(
            runs=values,
            abs_diff=errors,
            **{
                key: statistics.median(v[key] for v in values)
                for key in ("compute_ms", "wall_ms")
            },
        )
    for engine in engines.values():
        engine["ratio"] = engine["compute_ms"] / engines["Rust"]["compute_ms"]
    return {
        "utc": datetime.now(UTC).isoformat(),
        "host": {
            "os": platform.platform(),
            "cpu": output("sysctl", "-n", "machdep.cpu.brand_string"),
            "cores": int(output("sysctl", "-n", "hw.ncpu")),
            "ram_bytes": int(output("sysctl", "-n", "hw.memsize")),
        },
        "versions": {
            "rust": output("rustc", "-V"),
            "clang": output("clang", "--version"),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "R": output(R, "--version"),
            "stata_se": version,
            "rdrobust": "b879aeb60c66c09ef93780888f576e743936c135",
        },
        "flags": {
            "clang": flags,
            "rust": "--release -C target-cpu=native",
            "native_workers": 4,
            "blas_threads": 1,
        },
        "data": {p.name: digest(p) for p in sorted((ROOT / "data").glob("*.csv*"))},
        "workload": workload,
        "engines": engines,
    }


if __name__ == "__main__":
    subprocess.run(["cargo", "build", "--release", "--bins"], cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "target") as folder:
        result = measure(Path(folder))
    from run_benchmarks import fixture_parity, senate

    result["fixture_parity"] = fixture_parity()
    result["senate"] = senate()
    (ROOT / "benchmarks/results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
