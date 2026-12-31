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
import pathlib, re, sys, subprocess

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

violations = []
tracked=subprocess.check_output(["git","ls-files","-z"]).decode().split("\0")
junk={".status",".prompt.txt",".runner.sh",".run.log",".events.jsonl",".last.md"}
for name in filter(None,tracked):
    p=pathlib.Path(name)
    if p.name in junk or p.suffix in {".DONE",".log",".dta"} or {"target","__pycache__"}.intersection(p.parts):
        violations.append(f"tracked runner or build artifact {name}")
    if p.exists() and p.stat().st_size>3_000_000:
        violations.append(f"oversized file {name}")
for name in [*junk,"check.DONE","target/check","__pycache__/check","check.log","check.dta"]:
    subprocess.run(["git","check-ignore","--no-index","-q",name],check=True)
paths=subprocess.check_output(["git","ls-files","--cached","--others","--exclude-standard","-z"]).decode()
for path in map(pathlib.Path,filter(None,paths.split("\0"))):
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
    for path in pathlib.Path(crate_src).rglob("*.rs"):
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

cargo build --workspace --release --bins --examples
echo "[4/5] Checking benchmark scripts..."
uvx ruff check --no-cache benchmarks/
clang -Wall -Wextra -Werror -fsyntax-only benchmarks/kernel.c

echo "[5/5] Checking numerical parity, real-data results and timing tables..."
if [[ -n "${RDDIAG_PYTHON:-}" ]]; then
  "$RDDIAG_PYTHON" benchmarks/run_benchmarks.py --check
else
  uv run --with numpy,scipy benchmarks/run_benchmarks.py --check
fi
git diff --check
git diff --cached --check
echo "All 5 local verification gates passed."
