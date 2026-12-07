# Adversary exercise integration

Decision 2026-11-05: add the guide's sorted-draws and ask-model Agent components
with their explicit budget and replay settings. Neither changes core stage
logic. The document provides complete implementation text and ask-model tests;
the nine sorted-draws tests are authored here from its stated acceptance criteria.
Recorded replies are synthetic and no live model, hardware or candidate program
is executed during registration, unit tests or recipe loading. Official seeded
recipes remain unchanged; exercise recipes live in projects/my-first-agent.

On 2026-11-29 the offline recipes also ran through the real baseline, generate,
compile_loop, run_loop, oracle and adversary stages in local WSL. Candidate and
reference C++ programs ran through the sandbox with GCC 12.3.0. The local
LASSI_SANDBOX_NO_MTAB option suppresses libmount bookkeeping writes; it retains
the sandbox mounts, namespaces, limits and confinement. Correct-reference
control recipes were added alongside the exercise recipes. See [offline pipeline results](adversary-results.md).
