"""Sorted adversary registration, contracts and deterministic batching tests."""

from __future__ import annotations

import struct

import pytest

from lassi.agents.sorted_draws import SortedDraws, sort_array
from lassi.core.interfaces import AdversaryView, ProposalOutcome
from lassi.core.registry import DEFAULT_REGISTRY
from lassi.harness import ContractInput, InputContract, LassiArray, check_inputs, write_array

CONTRACT = InputContract((ContractInput("x", "f32", (64,), -1000.0, 1000.0),))


def view(budget, earlier=()):
    return AdversaryView(
        contract=CONTRACT,
        source={},
        candidate={},
        budget_left=budget,
        outcomes=tuple(ProposalOutcome(p, "synthetic-ran") for p in earlier),
    )


def test_registered():
    assert DEFAULT_REGISTRY.get("Agent", "sorted-draws").factory is SortedDraws


@pytest.mark.parametrize(
    "settings",
    [{}, {"budget": {"inputs": 0}, "seed": 1}, {"budget": {"inputs": 2}}, {"budget": {"inputs": 2}, "seed": -1}],
)
def test_invalid_settings(settings):
    with pytest.raises(ValueError):
        SortedDraws(**settings)


def test_dtype_sorting():
    for dtype, code in {
        "i8": "b",
        "u8": "B",
        "i32": "i",
        "u32": "I",
        "i64": "q",
        "f16": "e",
        "f32": "f",
        "f64": "d",
        "bf16": "H",
    }.items():
        values = [0x4000, 0x3F80, 0x4040] if dtype == "bf16" else [2, 1, 3]
        array = LassiArray("x", dtype, (3,), struct.pack("<3" + code, *values))
        assert list(struct.unpack("<3" + code, sort_array(array, False).data)) == sorted(values)
        assert list(struct.unpack("<3" + code, sort_array(array, True).data)) == sorted(values, reverse=True)


def test_reproducibility_and_contract(tmp_path):
    first = SortedDraws(budget={"inputs": 4}, seed=7).propose(view(4))
    assert first == SortedDraws(budget={"inputs": 4}, seed=7).propose(view(4))
    for i, proposal in enumerate(first):
        paths = {}
        for array in proposal.arrays:
            path = tmp_path / f"{i}-{array.name}.lassiio"
            write_array(path, array.name, array.dtype, array.shape, array.data)
            paths[array.name] = path
        check_inputs(CONTRACT, list(paths.values()))


def test_alternating_order_and_budget():
    agent = SortedDraws(budget={"inputs": 4}, seed=7)
    proposals = agent.propose(view(2))
    assert len(proposals) == 2
    for i, proposal in enumerate(proposals):
        values = list(struct.unpack("<64f", proposal.arrays[0].data))
        assert values == sorted(values, reverse=bool(i % 2))


def test_batching_and_exhaustion():
    agent = SortedDraws(budget={"inputs": 4}, seed=7)
    full = agent.propose(view(4))
    first = agent.propose(view(1))
    assert first + agent.propose(view(3, first)) == full
    assert agent.propose(view(10, full)) == []
