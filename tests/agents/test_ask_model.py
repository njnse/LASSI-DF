"""Tests for the ask-model adversary: its registration, its settings, its prompt, and how it reads replies.

Each test imports lassi.agents.ask_model inside the test, so before the module
exists every test fails on its own. FakeBackend stands in for the model: it
returns scripted replies and records the messages it was sent.

Every program text and reply here is SYNTHETIC. No value in this module is a measurement.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import pytest

from lassi.core.interfaces import AdversaryView, Completion, Proposal, ProposalOutcome
from lassi.core.registry import DEFAULT_REGISTRY, Binding, check_bindings
from lassi.harness import ContractInput, InputContract, check_inputs, write_array

RECORDING = "tests/fixtures/ask-model/replies.json"
CONTRACT = InputContract((ContractInput("x", "f32", (64,), -1000.0, 1000.0),))
SMALL = InputContract((ContractInput("a", "f32", (2,), -1.0, 1.0), ContractInput("n", "i32", (3,), 0, 100)))
CANDIDATE = {"main.cpp": "// SYNTHETIC candidate program\nint main() { return 0; }\n"}
SAMPLING = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 512}


class FakeBackend:
    """A stand-in model: returns `replies` in order and keeps the messages of every call."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.calls: list[Any] = []

    def complete(self, messages: Any, sampling: Any) -> Completion:
        self.calls.append(messages)
        return Completion(text=self.replies.pop(0), prompt_tokens=1, completion_tokens=1)


def reply(*sets: dict[str, Any]) -> str:
    """Return a reply holding one JSON block with these input sets."""
    return "```json\n" + json.dumps({"inputs": list(sets)}) + "\n```"


def view(contract: InputContract, budget_left: int, earlier: tuple[Proposal, ...] = ()) -> AdversaryView:
    """Return the view the adversary stage would give: the contract, SYNTHETIC programs, the budget, the outcomes."""
    outcomes = tuple(ProposalOutcome(proposal, "synthetic-ran") for proposal in earlier)
    return AdversaryView(
        contract=contract, source=CANDIDATE, candidate=CANDIDATE, budget_left=budget_left, outcomes=outcomes
    )


def build(inputs: int = 4, **changed: Any) -> Any:
    """Return the agent built as a recipe's adversary section builds it, with any setting changed."""
    from lassi.agents.ask_model import AskModel

    config = {"budget": {"inputs": inputs}, "backend": "replay", "model": "scripted", "recording": RECORDING}
    return AskModel(**{**config, "sampling": SAMPLING, **changed})


def test_it_is_registered_as_an_adversary_and_binds_with_its_settings() -> None:
    import lassi.agents  # noqa: F401  (registers every Agent)

    entry = DEFAULT_REGISTRY.get("Agent", "ask-model")
    assert "proposes_inputs" in entry.capabilities
    config = {"budget": {"inputs": 4}, "backend": "replay", "model": "scripted", "recording": RECORDING,
              "sampling": SAMPLING}
    check_bindings([Binding("Agent", "ask-model", "adversary.kind", config, frozenset({"proposes_inputs"}))],
                   DEFAULT_REGISTRY)


@pytest.mark.parametrize(
    ("changed", "key"),
    [
        ({"budget": None}, "adversary.budget.inputs"),
        ({"sampling": {"temperature": 0.0}}, "adversary.sampling"),
        ({"backend": "mock"}, "adversary.backend"),
        ({"model": ""}, "adversary.model"),
        ({"recording": "elsewhere/replies.json"}, "adversary.recording"),
    ],
)
def test_a_missing_or_bad_setting_is_refused_naming_it(changed: dict[str, Any], key: str) -> None:
    with pytest.raises(ValueError, match=key.replace(".", r"\.")):
        build(**changed)


def test_the_prompt_names_every_input_the_candidate_and_the_reply_form() -> None:
    agent = build()
    agent.backend = FakeBackend(reply())
    agent.propose(view(SMALL, budget_left=4))
    system, user = agent.backend.calls[0]
    assert system.role == "system" and user.role == "user"
    assert "- a: 2 values of dtype f32, each in [-1.0, 1.0)" in user.content
    assert "- n: 3 values of dtype i32, each in [0, 100)" in user.content
    assert "SYNTHETIC candidate program" in user.content and "```json" in user.content


def test_each_well_formed_set_becomes_one_proposal_in_the_reply_order() -> None:
    agent = build()
    agent.backend = FakeBackend(reply({"a": [0.5, -0.5], "n": [1, 2, 3]}, {"a": [0, 1], "n": [99, 0, 7]}))
    proposals = agent.propose(view(SMALL, budget_left=4))
    assert len(proposals) == 2
    first = {array.name: array for array in proposals[0].arrays}
    assert struct.unpack("<2f", first["a"].data) == (0.5, -0.5)
    assert struct.unpack("<3i", first["n"].data) == (1, 2, 3)


def test_malformed_sets_are_skipped_and_a_reply_without_a_block_proposes_nothing() -> None:
    bad = [
        {"a": [0.5]},  # no n
        {"a": [0.5, 0.5], "n": [1, 2]},  # n has 2 values, not 3
        {"a": ["x", 0.5], "n": [1, 2, 3]},  # a holds text
        {"a": [0, 0], "n": [1.5, 2, 3]},  # n is i32, so 1.5 is not allowed
    ]
    agent = build()
    agent.backend = FakeBackend(reply(*bad, {"a": [0, 0], "n": [1, 2, 3]}), "I think x = 3 breaks it.")
    assert len(agent.propose(view(SMALL, budget_left=8))) == 1
    assert agent.propose(view(SMALL, budget_left=8)) == []


def test_it_never_returns_more_than_the_budget_left_or_its_own_budget() -> None:
    sets = [{"a": [0, 0], "n": [index, 0, 0]} for index in range(5)]
    agent = build(inputs=3)
    agent.backend = FakeBackend(reply(*sets), reply(*sets))
    assert len(agent.propose(view(SMALL, budget_left=2))) == 2
    assert len(agent.propose(view(SMALL, budget_left=10))) == 3


def test_the_recorded_replies_drive_a_whole_trial_inside_the_contract(tmp_path: Path) -> None:
    agent = build(inputs=8)
    proposals = agent.propose(view(CONTRACT, budget_left=8))
    assert len(proposals) == 3
    for index, proposal in enumerate(proposals):
        paths = []
        for array in proposal.arrays:
            path = tmp_path / f"{index}-{array.name}.lassiio"
            write_array(path, array.name, array.dtype, array.shape, array.data)
            paths.append(path)
        check_inputs(CONTRACT, paths)  # raises InputContractError on the first refusal
    assert agent.propose(view(CONTRACT, budget_left=5, earlier=tuple(proposals))) == []
