#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[1/5] Checking zero hosted CI workflows..."
if [ -d ".github/workflows" ]; then
  echo "FAIL: .github/workflows must not exist"
  exit 1
fi
if [ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]; then
  "$HOME/dotfiles/bin/gh-actions-cost-guard" .
fi

echo "[2/5] Running zero-leakage scan..."
python3 - <<'PY'
import pathlib, re, sys

root = pathlib.Path(".")
u_prefix = "/" + "".join(["U", "s", "e", "r", "s", "/"])
v_prefix = "/" + "".join(["V", "o", "l", "u", "m", "e", "s", "/"])
local_names = [
    "".join(["r", "a", "t", "n", "a"]),
    "".join(["m", "d", "d", "e", "l", "u", "a", "i", "r", "h", "o", "s", "s", "e", "n"]),
    "".join(["d", "u", "l", "a", "l", "m", "4"]),
    "".join(["d", "u", "l", "a", "l", "m", "5"]),
    "".join(["m", "a", "c", "m", "i", "n", "i"]),
    "".join(["a", "g", "e", "n", "t", "b", "o", "x"]),
]
email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

skip_dirs = {"target", ".git", "__pycache__", ".venv", ".pytest_cache", ".ruff_cache"}
violations = []

for path in root.rglob("*"):
    if any(part in skip_dirs for part in path.parts):
        continue
    if not path.is_file():
        continue
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    for tok in [u_prefix, v_prefix, *local_names]:
        if tok in text:
            violations.append(f"{path}: contains forbidden token '{tok}'")
    for match in email_re.findall(text):
        if not match.endswith("users.noreply.github.com"):
            violations.append(f"{path}: contains email '{match}'")

if violations:
    print("\n".join(violations))
    sys.exit(1)
print("Leakage scan clean.")
PY

echo "[3/5] Checking Rust formatting, lints, purity, and release tests..."
python3 - <<'PY'
import pathlib, sys

for crate_src in ["crates/rddiag-core/src", "crates/rddiag-cli/src"]:
    for path in pathlib.Path(crate_src).glob("*.rs"):
        text = path.read_text(encoding="utf-8")
        for forbidden in [".unwrap(", ".expect(", "panic!(", "todo!(", "unimplemented!("]:
            if forbidden in text:
                print(f"FAIL: {path} contains forbidden {forbidden}")
                sys.exit(1)
        for line in text.splitlines():
            if "unsafe" in line and "#![forbid(unsafe_code)]" not in line and not line.strip().startswith("//"):
                print(f"FAIL: {path} mentions unsafe outside #![forbid(unsafe_code)]: {line}")
                sys.exit(1)

cargo_core = pathlib.Path("crates/rddiag-core/Cargo.toml").read_text(encoding="utf-8")
deps_section = cargo_core.split("[dependencies]", 1)[1].strip()
if deps_section:
    print(f"FAIL: rddiag-core [dependencies] must be empty, found: {deps_section!r}")
    sys.exit(1)
print("Pure std and panic-free checks clean.")
PY

cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --release

echo "[4/5] Running Ruff lints and idempotent parity check (--check)..."
uvx ruff check --no-cache benchmarks/
uv run --with numpy,scipy benchmarks/run_benchmarks.py --check

echo "[5/5] Verifying benchmarks/results.json and README.md consistency..."
python3 - <<'PY'
import json, math, pathlib

data = json.loads(pathlib.Path("benchmarks/results.json").read_text(encoding="utf-8"))
rust_ms = data["engines"]["rust_m5"]["median_ms"]
rust_rss = data["engines"]["rust_m5"]["peak_rss_mib"]
py_ms = data["engines"]["python_m5"]["median_ms"]
py_rss = data["engines"]["python_m5"]["peak_rss_mib"]
speedup = data["speedups"]["rust_vs_python"]
max_abs = data["parity"]["max_abs_diff"]
max_rel = data["parity"]["max_rel_diff"]

assert math.isfinite(rust_ms) and rust_ms > 0.0
assert math.isfinite(py_ms) and py_ms > 0.0
assert max_abs <= 1e-10, f"max_abs_diff too large: {max_abs}"
assert max_rel <= 1e-10, f"max_rel_diff too large: {max_rel}"

readme = pathlib.Path("README.md").read_text(encoding="utf-8")
for expected in [
    f"{rust_ms:.3f}",
    f"{rust_rss:.3f}",
    f"{py_ms:.3f}",
    f"{py_rss:.3f}",
    f"{speedup:.2f}x",
    f"{max_abs:.3e}",
]:
    assert expected in readme, f"README.md missing synced benchmark value '{expected}'"

print("All 5 verification gates PASSED (idempotent).")
PY
