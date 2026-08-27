"""Planner contracts for the deliberative layer of the reference architecture."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Protocol

from .hierarchy import HierarchyNodeKind
from .models import ActionType
from .scene_graph import SceneEntity, SemanticSceneGraph


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


@dataclass(frozen=True)
class Goal:
    """Desired semantic outcome, independent of UI coordinates and selectors."""

    name: str
    parameters: Mapping[str, str] = field(default_factory=dict)
    # The original instruction is preserved for general planners. Domain
    # planners may leave it empty and continue to use validated parameters.
    instruction: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("goal name must not be empty")
        object.__setattr__(self, "parameters", dict(self.parameters))
        object.__setattr__(self, "instruction", self.instruction.strip())


@dataclass(frozen=True)
class EntityQuery:
    """Relative, planner-facing address into a SemanticSceneGraph.

    ``semantic_name`` describes intent and remains stable under UI drift.
    The other fields are optional observable constraints used to resolve that
    intent in the current graph. A supervisor can repair the grounding when
    these deterministic constraints no longer match.
    """

    semantic_name: str
    entity_id: str | None = None
    kind: HierarchyNodeKind | None = None
    role: str | None = None
    observed_name: str | None = None
    within: str | None = None
    enabled: bool | None = None
    properties: Mapping[str, str] = field(default_factory=dict)
    # Human-readable intent may differ from the canonical semantic identity
    # used for anchors (for example ``invoice.vendor`` vs ``Vendor``).
    description: str | None = None

    def __post_init__(self) -> None:
        if not self.semantic_name.strip():
            raise ValueError("entity query semantic_name must not be empty")
        object.__setattr__(self, "properties", dict(self.properties))

    @property
    def display_name(self) -> str:
        return self.description or self.semantic_name

    def resolve(self, graph: SemanticSceneGraph) -> tuple[SceneEntity, ...]:
        return graph.find(
            entity_id=self.entity_id,
            kind=self.kind,
            role=self.role,
            name=self.observed_name,
            within=self.within,
            enabled=self.enabled,
            properties=self.properties,
        )


class ConditionKind(str, Enum):
    EXISTS = "exists"
    NOT_EXISTS = "not_exists"
    ENABLED = "enabled"
    UNBLOCKED = "unblocked"
    PROPERTY_EQUALS = "property_equals"
    NAME_CONTAINS = "name_contains"


@dataclass(frozen=True)
class Condition:
    """Observable precondition or postcondition over the scene graph."""

    kind: ConditionKind
    query: EntityQuery
    property_name: str | None = None
    expected_value: str | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if self.kind == ConditionKind.PROPERTY_EQUALS and not self.property_name:
            raise ValueError("PROPERTY_EQUALS requires property_name")
        if self.kind in {
            ConditionKind.PROPERTY_EQUALS,
            ConditionKind.NAME_CONTAINS,
        } and self.expected_value is None:
            raise ValueError(f"{self.kind.value} requires expected_value")

    def evaluate(self, graph: SemanticSceneGraph) -> bool:
        entities = self.query.resolve(graph)
        if self.kind == ConditionKind.EXISTS:
            return bool(entities)
        if self.kind == ConditionKind.NOT_EXISTS:
            return not entities
        if self.kind == ConditionKind.ENABLED:
            return any(entity.enabled for entity in entities)
        if self.kind == ConditionKind.UNBLOCKED:
            return any(not graph.blockers_of(entity.entity_id) for entity in entities)
        if self.kind == ConditionKind.PROPERTY_EQUALS:
            return any(
                entity.properties.get(self.property_name or "")
                == (self.expected_value or "")
                for entity in entities
            )
        if self.kind == ConditionKind.NAME_CONTAINS:
            expected = _normalise(self.expected_value or "")
            return any(expected in _normalise(entity.name) for entity in entities)
        raise ValueError(f"unsupported condition kind: {self.kind}")


@dataclass(frozen=True)
class PlanStep:
    """One semantic action with explicit guards and expected effects."""

    step_id: str
    action: ActionType
    target: EntityQuery
    value: str | None = None
    preconditions: tuple[Condition, ...] = ()
    postconditions: tuple[Condition, ...] = ()
    rationale: str = ""
    planner_confidence: float = 1.0

    def __post_init__(self) -> None:
        if not self.step_id.strip():
            raise ValueError("plan step_id must not be empty")
        if self.action == ActionType.TYPE and self.value is None:
            raise ValueError("TYPE plan steps require a value")
        if not 0.0 <= self.planner_confidence <= 1.0:
            raise ValueError("planner_confidence must be in [0, 1]")

    def preconditions_satisfied(self, graph: SemanticSceneGraph) -> bool:
        return all(condition.evaluate(graph) for condition in self.preconditions)

    def postconditions_satisfied(self, graph: SemanticSceneGraph) -> bool:
        return bool(self.postconditions) and all(
            condition.evaluate(graph) for condition in self.postconditions
        )


@dataclass(frozen=True)
class Plan:
    goal: Goal
    steps: tuple[PlanStep, ...]
    planner_name: str
    goal_conditions: tuple[Condition, ...] = ()

    @property
    def complete(self) -> bool:
        return not self.steps

    def goal_satisfied(self, graph: SemanticSceneGraph) -> bool:
        if self.steps:
            return False
        return not self.goal_conditions or all(
            condition.evaluate(graph) for condition in self.goal_conditions
        )

    def advance(self) -> "Plan":
        if not self.steps:
            return self
        return Plan(
            self.goal,
            self.steps[1:],
            self.planner_name,
            self.goal_conditions,
        )


class Planner(Protocol):
    def create_plan(self, goal: Goal, graph: SemanticSceneGraph) -> Plan:
        ...
