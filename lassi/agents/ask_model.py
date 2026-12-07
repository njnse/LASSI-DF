"""The ask-model adversary: a language model proposes input sets, and the agent reads its reply strictly.

Each call to propose() sends the model one prompt: every input of the item's
input contract (its name, dtype, element count, and range), the candidate
program's files, and the outcomes of the sets tried so far, with a request
for input sets in a fixed JSON form. The agent reads the reply's JSON block
and builds one Proposal per input set that names every input with the right
number of numbers; it skips any other set. It does not check the ranges: the
adversary stage checks every proposal against the contract before anything
runs. Nothing the model writes is run, and nothing it claims counts as a
finding: only the oracle confirms a bug.

A recipe binds it with `adversary: {kind: ask-model, budget: {inputs: N},
backend: replay, model: <id>, recording: <file under tests/fixtures/>,
sampling: {temperature: T, top_p: P, max_tokens: M}}`. Every key is a
required choice with no default. The backend must replay a recording, since
an adversary gets no served or in-process model in this version; the recipe
loader adds recording_sha256, the sha256 of the recording's bytes.
"""

from __future__ import annotations

import json
import math
import re
import struct
from collections.abc import Mapping
from typing import Any, ClassVar

from lassi import llm as _llm  # noqa: F401  (registers the LLMBackends this agent may bind)
from lassi.core.capabilities import PROPOSES_INPUTS
from lassi.core.interfaces import AdversaryView, Message, Proposal, Sampling
from lassi.core.recipe import recording_file
from lassi.core.registry import DEFAULT_REGISTRY, register
from lassi.harness import LassiArray

# The struct code of one element of each dtype but bf16, which _pack writes from an f32's upper half.
_CODES = {"i8": "b", "u8": "B", "i32": "i", "u32": "I", "i64": "q", "f16": "e", "f32": "f", "f64": "d"}
_INTEGERS = frozenset({"i8", "u8", "i32", "u32", "i64"})
# The one JSON block a reply must hold, fenced as ```json ... ```.
_BLOCK = re.compile(r"```json\s*(.*?)```", re.DOTALL)
SYSTEM = "You test programs by proposing inputs that may expose bugs. Reply with one JSON block and nothing else."


def describe(view: AdversaryView, count: int) -> str:
    """Return the prompt: the contract's inputs, the candidate's files, earlier outcomes, and the reply form."""
    lines = ["Each input set gives every input below as a flat list of numbers, in C order:"]
    for spec in view.contract.inputs:
        size = math.prod(spec.shape)
        lines.append(f"- {spec.name}: {size} values of dtype {spec.dtype}, each in [{spec.lo}, {spec.hi})")
    lines.append("")
    lines.append("The program under test:")
    for path, text in sorted(view.candidate.items()):
        lines += [f"--- {path}", text]
    if view.outcomes:
        lines += ["", "Outcomes of the sets tried so far, in order:"]
        lines += [f"{index}. {outcome.code}" for index, outcome in enumerate(view.outcomes, 1)]
    lines += ["", f"Propose up to {count} new input sets most likely to make this program give a wrong answer."]
    lines.append('Reply with ```json {"inputs": [{"<input name>": [<numbers>]}]} ```')
    return "\n".join(lines)


def read_reply(text: str, view: AdversaryView) -> list[Proposal]:
    """Return one Proposal per well-formed input set in the reply's JSON block; [] when there is no usable block."""
    match = _BLOCK.search(text)
    if match is None:
        return []
    try:
        data = json.loads(match.group(1))
    except ValueError:
        return []
    sets = data.get("inputs") if isinstance(data, dict) else None
    if not isinstance(sets, list):
        return []
    found = []
    for entry in sets:
        arrays = _arrays(entry, view)
        if arrays is not None:
            found.append(Proposal(arrays))
    return found


def _arrays(entry: object, view: AdversaryView) -> tuple[LassiArray, ...] | None:
    """Return one input set's arrays, or None when it misses an input or holds a wrong count or a bad number."""
    if not isinstance(entry, dict):
        return None
    arrays = []
    for spec in view.contract.inputs:
        values = entry.get(spec.name)
        if not isinstance(values, list) or len(values) != math.prod(spec.shape):
            return None
        wanted = (int,) if spec.dtype in _INTEGERS else (int, float)
        if not all(type(value) in wanted for value in values):
            return None
        try:
            data = _pack(spec.dtype, values)
        except (struct.error, OverflowError):
            return None
        arrays.append(LassiArray(spec.name, spec.dtype, spec.shape, data))
    return tuple(arrays)


def _pack(dtype: str, values: list[Any]) -> bytes:
    """Return `values` as little-endian elements of `dtype`; a bf16 element keeps the upper half of its f32 bits."""
    if dtype == "bf16":
        return b"".join(struct.pack("<f", value)[2:] for value in values)
    return struct.pack(f"<{len(values)}{_CODES[dtype]}", *values)


@register("Agent", "ask-model")
class AskModel:
    """The ask-model adversary: one model call per propose(), its reply read into Proposals.

    Built from the recipe section described in the module docstring. A
    missing or bad key is refused with a ValueError naming it.
    """

    name: ClassVar[str] = "ask-model"
    capabilities: ClassVar[frozenset[str]] = frozenset({PROPOSES_INPUTS})
    config_keys: ClassVar[frozenset[str]] = frozenset(
        {"budget", "backend", "model", "recording", "recording_sha256", "sampling"}
    )

    def __init__(
        self,
        *,
        budget: Mapping[str, Any] | None = None,
        backend: str | None = None,
        model: str | None = None,
        recording: str | None = None,
        recording_sha256: str | None = None,
        sampling: Mapping[str, Any] | None = None,
    ) -> None:
        """Check every setting and build the backend; a ValueError names the first missing or bad one."""
        inputs = budget.get("inputs") if isinstance(budget, Mapping) else None
        if isinstance(inputs, bool) or not isinstance(inputs, int) or inputs < 1:
            raise ValueError(f"adversary.budget.inputs must be an int of at least 1, not {inputs!r}")
        self.inputs = inputs
        self.sampling = _sampling(sampling)
        self.backend = _backend(backend, model, recording, recording_sha256)

    def propose(self, view: AdversaryView) -> list[Proposal]:
        """Ask the model once and return its well-formed input sets, at most view.budget_left and budget.inputs."""
        count = max(0, min(view.budget_left, self.inputs - len(view.outcomes)))
        if count == 0:
            return []
        messages = [Message(role="system", content=SYSTEM), Message(role="user", content=describe(view, count))]
        completion = self.backend.complete(messages, self.sampling)
        return read_reply(completion.text, view)[:count]


def _sampling(sampling: object) -> Sampling:
    """Return the Sampling a recipe's adversary.sampling gives; ValueError unless it sets exactly the three keys."""
    keys = ("temperature", "top_p", "max_tokens")
    if not isinstance(sampling, Mapping) or sorted(sampling) != sorted(keys):
        raise ValueError(f"adversary.sampling must set exactly {', '.join(keys)}, not {sampling!r}")
    if type(sampling["max_tokens"]) is not int or sampling["max_tokens"] < 1:
        raise ValueError(f"adversary.sampling.max_tokens must be an int of at least 1, not {sampling['max_tokens']!r}")
    return Sampling(
        temperature=float(sampling["temperature"]), top_p=float(sampling["top_p"]), max_tokens=sampling["max_tokens"]
    )


def _backend(name: object, model: object, recording: object, recording_sha256: object) -> Any:
    """Build the LLMBackend `name` for `model` over its recording; refuse a backend that replays no recording."""
    for key, value in (("adversary.backend", name), ("adversary.model", model)):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{key} must be a non-empty string, not {value!r}")
    entry = DEFAULT_REGISTRY.get("LLMBackend", name)
    if "recording" not in entry.config_keys or "needs_reference" in entry.capabilities:
        raise ValueError(f"adversary.backend {name!r} cannot serve an adversary; bind one that replays a recording")
    backend = entry.factory(model, recording=str(recording_file(recording, "adversary.recording")))
    if recording_sha256 is not None and backend.recording_sha256 != recording_sha256:
        raise ValueError("adversary.recording changed after the recipe loaded; load the recipe again")
    return backend
