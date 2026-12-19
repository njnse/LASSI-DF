# Adversary exercise

Implemented from the supplied Writing and Registering an Adversary Agent guide:

- `lassi/agents/sorted_draws.py`: deterministic fresh in-contract arrays,
  alternately ascending and descending; explicit seed and input budget.
- `lassi/agents/ask_model.py`: replay-only model proposes JSON input sets;
  malformed sets are skipped, and the stage owns range and correctness checks.
- Both are imported and exported by `lassi/agents/__init__.py`.
- Separate recipes live in `projects/my-first-agent/`; the frozen official
  seeded recipes are unchanged.

The guide provides complete ask-model tests. Its sorted-draws section describes
nine tests but refers to another tutorial for their source; those nine tests
were implemented here. Passing counts are not a claim that the missing tutorial
test source was reproduced verbatim.

## Reproduce

Activate the existing Python 3.10 LASSI environment and run from this checkout:

```bash
python -m pytest -q tests/agents/test_sorted_draws.py tests/agents/test_ask_model.py
python -m pytest -q tests/agents
ruff check .
```

This validates proposal handling, registry bindings and recipe loading. The
recorded responses are synthetic; no live model endpoint is used.

## Scope

The original November 5 exercise validated components only. On November 29,
both agents were also exercised through the actual CLI pipeline on local WSL,
including C++ compilation and reference/candidate execution inside the sandbox.
The seeded candidates and ask-model responses are replay fixtures. The run uses
GCC 12.3.0 and the opt-in mount-table compatibility setting documented in BIBLE.
See [offline pipeline results](docs/adversary-results.md) for the measured outcomes.
To reproduce, set LASSI_SCRATCH, LASSI_RUNS_ROOT, LASSI_TOOLCHAINS and TMPDIR
to explicit local scratch paths, then run:

```bash
python tools/run_adversary_e2e.py --graphics off run projects/my-first-agent/sorted-seeded.yaml --run-id sorted-check
python tools/run_adversary_e2e.py --graphics off run projects/my-first-agent/ask-model-seeded.yaml --run-id ask-check
```

The driver enables the WSL mount-table compatibility option. Each run id must
be new. The control-sorted-draws.yaml and control-ask-model.yaml recipes use
correct reference code as the candidate for false-positive checks.
Planner remains a separate context-stage task; these changes implement the
adversary component pattern only.

## HeCBench matrix rotation

The registered `sorted-draws` agent was connected to an archived Qwen3-Coder
CUDA-to-OpenMP translation of the HeCBench matrix-rotate case. The binary I/O
adapter exercised 32 additional inputs after the original stdout check and a
fresh binary baseline passed. The archived candidate matched the reference on
all 32 inputs. A seeded fault control differed on 14 of the same inputs.

See [the HeCBench integration results and reproduction instructions](docs/hecbench-adversary-results.md).
