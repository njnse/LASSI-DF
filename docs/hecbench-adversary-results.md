# HeCBench matrix-rotate adversary validation

The 15 December 2026 RNGD experiment translated the CUDA matrix-rotate example
with Qwen3-Coder-30B-A3B-Instruct-FP8 on four cards using SDK 2026.4. The
candidate passed its original LASSI stdout oracle with alignment 1.0 and
zero corrections. On 18 December, an offline experiment reused that candidate
and exercised the registered `sorted-draws` agent through the LASSI CLI on the
host CPU (Ubuntu 22.04 WSL, GCC 12.3.0).

The added fixture preserves the archived Qwen rotation function and uses a
binary I/O driver to pass the same matrix to the reference and candidate and
compare their output arrays. The original HeCBench OpenMP reference comes from
[commit 692cba32c5744f6ef024cca59f65e9488edba8bf](https://github.com/ORNL/HeCBench/tree/692cba32c5744f6ef024cca59f65e9488edba8bf/src/matrix-rotate-omp).
See the [HeCBench license](../assets/bench/hecbench-matrix-adversary/LICENSE.HeCBench).
The fixtures embed the existing LASSI I/O header and complete programs to
preserve the tested sources. Their replay completions are constructed fixtures
based on the archived translation and the I/O driver.

The tracked suite declares a held-out 8-by-8 matrix and an input contract
allowing side lengths 1 through 17 and finite float values in [-1000, 1000).
Both arms use 32 proposals, seed 20261218, and exact numerical equality
(maximum absolute error threshold zero). The intentional fault control skips
the rotation on odd side lengths. It passes the even-size baseline.

## Measured results

| Candidate | Binary baseline | Accepted proposals | Reference/candidate executions | Divergences |
|---|---:|---:|---:|---:|
| Archived Qwen translation | 1.0 | 32 | 64 | 0 |
| Seeded odd-size fault control | 1.0 | 32 | 64 | 14 |

Both arms received byte-identical input files. The draws included 17 odd
side lengths, three of which were 1-by-1 matrices where skipping rotation
has the same result. All 14 remaining odd cases revealed the seeded fault.
There were zero contract findings and zero refused proposals in both arms.
See the [recorded aggregate and counterexample statistics](hecbench-adversary-results.json).

This establishes end-to-end offline integration for the one previously passing
HeCBench translation and agreement over the sampled contract. The other two
cases in the original translation experiment, colorwheel and atomicCost,
did not pass the original LASSI oracle. Extending this experiment to additional
HeCBench examples, other inputs, and a live model endpoint remains future work.

## Reproduce

Use a Linux LASSI environment with Python 3.10, the repository dependencies
and the GCC 12.3.0 toolchain specified in `toolchains/gcc.pin`. Run from the
repository root. Choose a fresh scratch directory on the Linux filesystem.

```bash
scratch="$(mktemp -d "$HOME/lassi-hecbench-XXXXXX")"
export LASSI_SCRATCH="$scratch"
export LASSI_RUNS_ROOT="$scratch/results"
export LASSI_TOOLCHAINS="$scratch/toolchains"
export TMPDIR="$scratch/tmp"
mkdir -p "$LASSI_TOOLCHAINS" "$TMPDIR"

python tools/run_adversary_e2e.py --graphics off run \
  projects/hecbench-matrix-adversary-qwen.yaml --run-id qwen-check
python tools/run_adversary_e2e.py --graphics off run \
  projects/hecbench-matrix-adversary-fault-control.yaml --run-id control-check
```

The driver enables the existing WSL mount-table compatibility option. Our
WSL environment also required a local post-execution mount cleanup fallback
when `umount "$workdir"` reported a busy mount during result copy-back.
If that error occurs, apply [the exact experimental patch](hecbench-wsl-cleanup.patch)
in a disposable checkout, then rerun with fresh run IDs. The adjustment
detaches the private workdir mount after the sandboxed process exits.

```bash
git apply docs/hecbench-wsl-cleanup.patch
```

The trial JSON and raw binary inputs and outputs are written under the
configured scratch results directory.
