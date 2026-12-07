# Offline Adversary Agent validation

Run date: 29 November 2026 (Eastern time). The run used upstream base
465c8f8a8cf3bee0bd79b5eb31d2ab1648cf49ab with local Adversary Agent changes,
Ubuntu 22.04 WSL on an AMD Ryzen 7 260 CPU, Python 3.10.12, and pinned GCC 12.3.0.
The LASSI CLI compiled and executed C++ in its sandbox. Candidates and
ask-model responses came from synthetic replay fixtures.

| Agent | Faulty candidates exposed | Correct controls flagged | Mismatching inputs |
|---|---:|---:|---:|
| sorted-draws | 8 / 12 | 0 / 6 | 256 |
| ask-model | 6 / 12 | 0 / 6 | 7 |

The agents covered 10 distinct faulty candidates in total. Both missed the
two NaN-handling faults in pair_max. All 36 trials completed and passed the
baseline oracle. The adversary stage evaluated 630 proposals and recorded
1,260 reference and candidate executions.

Sorted-draws evaluated 32 inputs per trial and ask-model evaluated three.
Coverage reflects these fixtures and unequal input budgets. Live-model
behavior requires a separate evaluation. See the [run instructions](../ADVERSARY_README.md).

Related regression checks recorded 438 passes and 70 skips.
