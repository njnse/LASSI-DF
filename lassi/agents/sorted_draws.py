"""The sorted-draws adversary: fresh in-contract draws with every array sorted, in turn ascending and descending.

A fresh draw (lassi.agents.fuzzer fresh_draw) fills every input with values
inside the item's input contract. This adversary sorts each array of the
draw by value, ascending at even trial positions and descending at odd ones.
Sorting keeps the same values, so every proposal stays inside the contract
by construction. It targets a case the fuzzer's docstring lists as not
covered: a relation between elements, such as a sorted array.

A recipe binds it with `adversary: {kind: sorted-draws, budget: {inputs: N},
seed: S}`. Both keys are required choices with no default. Fresh draw k
uses the seed draw_seed(seed, k), derived from this agent's own seed alone,
so the item's seed is never read (Agent Rule 5).
"""

from __future__ import annotations

import struct
from collections.abc import Mapping
from typing import Any, ClassVar

from lassi.agents.fuzzer import draw_seed, fresh_draw
from lassi.core.capabilities import PROPOSES_INPUTS
from lassi.core.interfaces import AdversaryView, Proposal
from lassi.core.registry import register
from lassi.harness import LassiArray

# The struct code of one element of each dtype; a bf16 element is read as its 16 raw bits and sorted by its value.
_CODES = {"i8": "b", "u8": "B", "i32": "i", "u32": "I", "i64": "q", "f16": "e", "f32": "f", "f64": "d", "bf16": "H"}


def _bf16_value(bits: int) -> float:
    """Return the value a bf16 bit pattern holds: the upper half of an f32."""
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def sort_array(array: LassiArray, descending: bool) -> LassiArray:
    """Return `array` with its elements sorted by value, ascending or descending; its name, dtype, and shape kept."""
    code = _CODES[array.dtype]
    count = len(array.data) // struct.calcsize(code)
    elements = struct.unpack(f"<{count}{code}", array.data)
    key = _bf16_value if array.dtype == "bf16" else None
    ordered = sorted(elements, key=key, reverse=descending)
    return LassiArray(array.name, array.dtype, array.shape, struct.pack(f"<{count}{code}", *ordered))


@register("Agent", "sorted-draws")
class SortedDraws:
    """The sorted-draws adversary: fresh in-contract draws, each array sorted, ascending then descending in turn.

    Built from the recipe section `adversary: {kind: sorted-draws, budget:
    {inputs: N}, seed: S}` as SortedDraws(budget={"inputs": N}, seed=S). A
    missing or bad key is refused with a ValueError naming it.
    """

    name: ClassVar[str] = "sorted-draws"
    capabilities: ClassVar[frozenset[str]] = frozenset({PROPOSES_INPUTS})
    config_keys: ClassVar[frozenset[str]] = frozenset({"budget", "seed"})

    def __init__(self, *, budget: Mapping[str, Any] | None = None, seed: int | None = None) -> None:
        """Keep budget.inputs and the seed, both required choices; a ValueError names a missing or bad one."""
        inputs = budget.get("inputs") if isinstance(budget, Mapping) else None
        if isinstance(inputs, bool) or not isinstance(inputs, int) or inputs < 1:
            raise ValueError(f"adversary.budget.inputs must be an int of at least 1, not {inputs!r}")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64:
            raise ValueError(f"adversary.seed must be an int in [0, 2**64), not {seed!r}")
        self.inputs = inputs
        self.seed = seed

    def propose(self, view: AdversaryView) -> list[Proposal]:
        """Return the trial's next sorted draws: at most view.budget_left, and none past budget.inputs in the trial.

        The trial's position is the number of earlier outcomes, so the stage
        may ask for one set at a time or many and gets the same sets.
        """
        start = len(view.outcomes)
        count = max(0, min(view.budget_left, self.inputs - start))
        found = []
        for position in range(start, start + count):
            arrays = fresh_draw(view.contract, draw_seed(self.seed, position))
            descending = position % 2 == 1
            found.append(Proposal(tuple(sort_array(array, descending) for array in arrays)))
        return found
