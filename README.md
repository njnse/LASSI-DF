# LASSI-DF

## Layout

| Path | What it holds |
| --- | --- |
| lassi/ | The package: the recipe loader and runner, stages, model backends, toolchains, executors (native, ttsim, gpu, sandbox), oracles, scoring, adversaries, frontends, IR, corpus, profilers, training, and the CLI |
| assets/ | Benchmark manifests and their programs, the lassi_io.h harness, prompt sets, context packs, and scoring profiles |
| projects/ | Recipes, the files a run starts from; projects/base.yaml is the shared base |
| toolchains/ | Pinned toolchains (gcc, CUDA, NVHPC, hipcc, tt-metal, tt-mlir, ttsim) and their install scripts |
| tests/ | The test suite and its synthetic fixtures |
| results/ | Results of earlier runs, each with provenance.json and summary.md |
| tools/ | Developer tools: fetch benchmark sources and upstream LASSI, extract prompt assets, export counterexamples, capture compiler fixtures, smoke-test ttsim, check a clone, workstation setup, and demos |

## Setup

LASSI-DF needs Python 3.10 and [uv](https://docs.astral.sh/uv/).

```
uv sync                         # the control plane: everything but the ML frameworks
uv run pytest -q                # the fast test suite
uv run --extra cpu pytest -q    # with PyTorch and Transformers on the CPU (or --extra cuda, --extra rocm)
uv run lassi --help             # the CLI: run, score, train, corpus, settings
```

Compiling and running candidates needs Linux with the pinned toolchains installed (toolchains/, below) and the
sandbox's requirements (util-linux, cgroups v2 through systemd). Tenstorrent programs run on ttsim, the simulator;
results from it are never performance numbers.

## Placeholders

This copy replaces the original hosts, paths, and people with neutral names, in the documentation, comments,
tests, and recorded results alike:

| Placeholder | Stands for |
| --- | --- |
| /path/to/scratch | The scratch root on the build host, where runs, toolchains, caches, and model weights live |
| /path/to/disk | The disk that holds the scratch root |
| /path/to/lassi | The repository's path inside the workstation's Linux distribution |
| /path/to/another-user | Another user's directory on the shared host |
| build-host | The shared Linux build host with the accelerators |
| workstation | The Windows workstation the repository was developed on |
| the cluster | The cluster the build host belongs to |
| \<owner\> | The project owner's GitHub account |
| \<repo\> | The repository's path on the workstation |

The recorded results keep their numbers, but their host names and paths were rewritten the same way, so they
describe the original runs with these placeholders. References in comments and in docs/BIBLE.md to plans/ files,
owner-queue items (OQ-nnn), and task ids (P16.8 and the like) point to the original project's planning records,
which this copy does not include.

## Paths to set for your machine

Nothing below is found automatically: set each before the step that needs it.

Environment variables (tools/local/host-profile.sh sets all of them for a workstation's Linux distribution):

| Variable | What it is | Read by |
| --- | --- | --- |
| LASSI_SCRATCH | The scratch root, outside the repository | the runner, the toolchain scripts, tools/demo/ |
| LASSI_RUNS_ROOT | Where run trees are written; it overrides runs_root in projects/base.yaml | the runner, lassi score |
| LASSI_TOOLCHAINS | Where pinned toolchains are installed, as <name>@<pin> | the runner, toolchains/*.sh |
| LASSI_ALLOWED_ROOT | The directory every install and temporary file must stay under | toolchains/*.sh (cuda, nvhpc, tt-metal, tt-mlir, ttsim) |
| LASSI_STOP_GIB | The free-space stop line, in GiB, for the large builds | toolchains/tt-metal.sh, tt-mlir.sh, ttsim.sh |
| LASSI_JOBS | The parallel build jobs | the toolchain builds |
| HF_HOME | The Hugging Face cache for in-process models | the hf_local backend, training |
| TMPDIR | Temporary files, on the scratch disk | every build and run |

Files with a machine-specific value:

| File | Key | What to set |
| --- | --- | --- |
| projects/base.yaml | runs_root | Your runs root, or leave it and set LASSI_RUNS_ROOT |
| toolchains/gcc.pin | EXECUTABLE, EXPECT_VERSION | Your host g++ 12 and the first line of its --version |
| toolchains/hipcc.pin | EXECUTABLE, EXPECT_VERSION | Your ROCm hipcc and its version line |
| toolchains/tt-metal.pin | CMAKE, NINJA, EXECUTABLE (clang++-20), FOREIGN_CHECKOUT | Your build tools, and a tt-metal checkout the install must never touch (or a path that does not exist) |
| toolchains/tt-mlir.pin | CMAKE, NINJA, PYTHON | Your build tools and Python 3.10 |
| tools/local/host-profile.sh | LASSI_LOCAL_ROOT, LASSI_LOCAL_DRIVE, LASSI_LOCAL_MEMORY_MAX | The workstation's scratch root, the Windows drive under it, and the memory cap for long jobs |
| tools/local/install-batch1.sh | the script's own path in its usage lines | Where the repository sits inside your Linux distribution |
| tools/demo/lassi-live, tools/demo/lassi-showcase | LASSI_SCRATCH | The scratch root the demos run under |
| projects/lassi-demo/*.yaml | model.base_url | The OpenAI-compatible server of the model a recipe names; unset, it is http://127.0.0.1:8123/v1 |

Benchmark sources that are not in the repository (lassi-hecbench-10, tt-pairs-v0's upstream kernels) are fetched
under $LASSI_SCRATCH with `uv run tools/fetch_bench.py assets/bench/<suite>.yaml`, and upstream LASSI with
`uv run tools/fetch_upstream.py`. A tracked suite, such as adv-seeded-v0, needs no fetch.
