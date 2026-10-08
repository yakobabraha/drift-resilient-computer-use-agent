"""Planner contracts for the deliberative layer of the reference architecture."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import Enum
from itertools import combinations
from typing import Mapping, Protocol

from .hierarchy import HierarchyNodeKind
from .models import ActionType, Rect
from .scene_graph import SceneEntity, SemanticSceneGraph
from .semantic_grounding import (
    ContextQuery,
    DEFAULT_SEMANTIC_RESOLVER,
    SemanticEntityMatch,
)


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def parse_ui_number(text: str) -> Decimal | None:
    """Parse common UI number/currency formats without depending on OS locale."""

    candidate = re.sub(r"[^0-9,.-]+", "", text.strip())
    if not candidate:
        return None
    if "," in candidate and "." in candidate:
        decimal_mark = "," if candidate.rfind(",") > candidate.rfind(".") else "."
        thousands_mark = "." if decimal_mark == "," else ","
        candidate = candidate.replace(thousands_mark, "").replace(decimal_mark, ".")
    elif "," in candidate:
        candidate = candidate.replace(",", ".")
    try:
        return Decimal(candidate)
    except InvalidOperation:
        return None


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
    contexts: tuple[ContextQuery, ...] = ()
    # Human-readable intent may differ from the canonical semantic identity
    # used for anchors (for example ``invoice.vendor`` vs ``Vendor``).
    description: str | None = None

    def __post_init__(self) -> None:
        if not self.semantic_name.strip():
            raise ValueError("entity query semantic_name must not be empty")
        # Foundation-model schemas commonly serialize an omitted optional
        # string as ``""``. Treat that as absent: an empty observed name must
        # not become an exact query for every visually unlabeled control.
        if self.observed_name is not None and not self.observed_name.strip():
            object.__setattr__(self, "observed_name", None)
        object.__setattr__(self, "properties", dict(self.properties))
        object.__setattr__(self, "contexts", tuple(self.contexts))

    @property
    def display_name(self) -> str:
        return self.description or self.semantic_name

    @property
    def anchor_key(self) -> str:
        """Return the planner's canonical identity for visual memory.

        Contexts constrain where the current target is grounded, but they are
        model-proposed descriptions and can legitimately vary between plans.
        Including them in the cache key caused one semantic control to acquire
        multiple unrelated anchors after label/layout drift. The semantic name
        is the explicit stable ID in the planner contract and therefore owns
        the anchor across all contextual descriptions.
        """

        return self.semantic_name

    def resolve(self, graph: SemanticSceneGraph) -> tuple[SceneEntity, ...]:
        return tuple(match.entity for match in self.resolve_matches(graph))

    def resolve_matches(
        self,
        graph: SemanticSceneGraph,
        *,
        allow_relaxation: bool = True,
    ) -> tuple[SemanticEntityMatch, ...]:
        """Resolve exact constraints first, then use semantic graph evidence."""

        if not self.contexts and (
            self.entity_id is not None or self.observed_name is not None
        ):
            exact = graph.find(
                entity_id=self.entity_id,
                kind=self.kind,
                role=self.role,
                name=self.observed_name,
                within=self.within,
                enabled=self.enabled,
                properties=self.properties,
            )
            if exact:
                # In screenshot-only perception a coarse detected rectangle
                # can absorb its nearby OCR label and look like an exact
                # named textbox. Prefer an independently synthesized LABELS
                # edge to another control: it contains stronger relational
                # evidence about which rectangle actually accepts input.
                visually_contaminated = any(
                    "edge-ui-detector" in entity.properties.get(
                        "perception-sources", ""
                    )
                    and "rapidocr" in entity.properties.get(
                        "perception-sources", ""
                    )
                    for entity in exact
                )
                input_role = (self.role or "").casefold() in {
                    "textbox",
                    "combobox",
                    "spinbutton",
                }
                if (visually_contaminated or input_role) and self.observed_name:
                    relational = DEFAULT_SEMANTIC_RESOLVER.resolve(
                        graph,
                        intent=self.observed_name,
                        kind=self.kind,
                        role=self.role,
                        within=self.within,
                        enabled=self.enabled,
                        properties=self.properties,
                        contexts=self.contexts,
                    )
                    labelled = tuple(
                        match
                        for match in relational
                        if match.source.startswith("graph-label")
                        and match.entity not in exact
                    )
                    if labelled:
                        return labelled
                return tuple(
                    SemanticEntityMatch(entity, 1.0, "exact-query", entity.name)
                    for entity in exact
                )
            if self.entity_id is not None:
                return ()

        structural = graph.find(
            kind=self.kind,
            role=self.role,
            within=self.within,
            enabled=self.enabled,
            properties=self.properties,
        )
        if not self.contexts and self.properties and structural:
            return tuple(
                SemanticEntityMatch(entity, 1.0, "exact-properties", entity.name)
                for entity in structural
            )
        if not self.contexts and len(structural) == 1:
            entity = structural[0]
            return (
                SemanticEntityMatch(
                    entity,
                    0.92,
                    "unique-structural-candidate",
                    entity.name,
                ),
            )

        # Start with every planner constraint. If layout drift makes a hint
        # stale, progressively relax it only through the resolver's existing
        # uniqueness/ambiguity guard. A repeated label across rows therefore
        # still fails closed instead of selecting an arbitrary control.
        variants: list[tuple[str, str | None, tuple[ContextQuery, ...]]] = []
        intents = [self.observed_name or self.display_name]
        if not allow_relaxation:
            return DEFAULT_SEMANTIC_RESOLVER.resolve(
                graph,
                intent=intents[0],
                kind=self.kind,
                role=self.role,
                within=self.within,
                enabled=self.enabled,
                properties=self.properties,
                contexts=self.contexts,
            )
        if self.display_name not in intents:
            intents.append(self.display_name)
        context_variants = [
            tuple(subset)
            for size in range(len(self.contexts), -1, -1)
            for subset in combinations(self.contexts, size)
        ]
        constraints = [
            (role, contexts)
            for role in ((self.role, None) if self.role is not None else (None,))
            for contexts in context_variants
        ]
        for intent in intents:
            for role, contexts in constraints:
                candidate = (intent, role, contexts)
                if candidate not in variants:
                    variants.append(candidate)
        for intent, role, contexts in variants:
            matches = DEFAULT_SEMANTIC_RESOLVER.resolve(
                graph,
                intent=intent,
                kind=self.kind,
                role=role,
                within=self.within,
                enabled=self.enabled,
                properties=self.properties,
                contexts=contexts,
            )
            if matches:
                return matches
        return ()


class ConditionKind(str, Enum):
    """Enumerate the predicates supported by plans and the deterministic validator."""
    EXISTS = "exists"
    NOT_EXISTS = "not_exists"
    ENABLED = "enabled"
    UNBLOCKED = "unblocked"
    PROPERTY_EQUALS = "property_equals"
    NUMERIC_EQUALS = "numeric_equals"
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
        if self.kind in {
            ConditionKind.PROPERTY_EQUALS,
            ConditionKind.NUMERIC_EQUALS,
        } and not self.property_name:
            raise ValueError(f"{self.kind.value.upper()} requires property_name")
        if self.kind in {
            ConditionKind.PROPERTY_EQUALS,
            ConditionKind.NUMERIC_EQUALS,
            ConditionKind.NAME_CONTAINS,
        } and self.expected_value is None:
            raise ValueError(f"{self.kind.value} requires expected_value")

    def evaluate(
        self,
        graph: SemanticSceneGraph,
        *,
        focus_bounds: Rect | None = None,
    ) -> bool:
        """Evaluate a typed predicate against graph entities and retained verified effects."""
        entities = self.query.resolve(graph)

        if self.kind in {
            ConditionKind.PROPERTY_EQUALS,
            ConditionKind.NUMERIC_EQUALS,
        } and (entities or focus_bounds is not None):
            correlated = list(entities)
            for candidate in graph.entities.values():
                raw_focus = candidate.properties.get(
                    "active-perception-bounds",
                    "",
                )
                try:
                    values = tuple(int(value) for value in raw_focus.split(","))
                except ValueError:
                    continue
                if len(values) != 4:
                    continue
                focus = Rect(*values)
                focus_area = max(1, focus.width * focus.height)
                correlation_targets = (
                    (focus_bounds,)
                    if focus_bounds is not None
                    else tuple(entity.bounds for entity in entities)
                )
                for target in correlation_targets:
                    left = max(focus.x, target.x)
                    top = max(focus.y, target.y)
                    right = min(
                        focus.x + focus.width,
                        target.x + target.width,
                    )
                    bottom = min(
                        focus.y + focus.height,
                        target.y + target.height,
                    )
                    overlap = max(0, right - left) * max(0, bottom - top)
                    target_area = max(1, target.width * target.height)
                    if overlap / min(focus_area, target_area) >= 0.75:
                        if candidate not in correlated:
                            correlated.append(candidate)
                        break
            entities = tuple(correlated)

        def property_values(entity: SceneEntity) -> tuple[str, ...]:
            """Collect comparable property values from the selected graph entity."""
            property_name = self.property_name or ""
            values: list[str] = []
            primary = entity.properties.get(property_name)
            if primary is not None:
                values.append(primary)
            if property_name == "value":
                raw_candidates = entity.properties.get("value-candidates", "")
                try:
                    candidates = json.loads(raw_candidates)
                except (TypeError, ValueError, json.JSONDecodeError):
                    candidates = ()
                if isinstance(candidates, list):
                    values.extend(
                        str(candidate)
                        for candidate in candidates
                        if isinstance(candidate, (str, int, float))
                    )
            return tuple(dict.fromkeys(values))

        if self.kind == ConditionKind.EXISTS:
            return bool(entities)
        if self.kind == ConditionKind.NOT_EXISTS:
            return not entities
        if self.kind == ConditionKind.ENABLED:
            return any(entity.enabled for entity in entities)
        if self.kind == ConditionKind.UNBLOCKED:
            return any(not graph.blockers_of(entity.entity_id) for entity in entities)
        if self.kind == ConditionKind.PROPERTY_EQUALS:
            exact = any(
                observed == (self.expected_value or "")
                for entity in entities
                for observed in property_values(entity)
            )
            if exact or focus_bounds is None:
                return exact
            # Native widgets often render a typed number using localized or
            # currency formatting (``18`` -> ``$18,00``). Accept equivalent
            # numeric rendering only for evidence tied to the exact action
            # ROI. Digit strings with significant leading zeros remain exact
            # identifiers rather than being weakened to numeric equality.
            expected_text = (self.expected_value or "").strip()
            if re.fullmatch(r"[+-]?0\d+", expected_text):
                return False
            expected_number = parse_ui_number(expected_text)
            return expected_number is not None and any(
                parse_ui_number(observed) == expected_number
                for entity in entities
                for observed in property_values(entity)
            )
        if self.kind == ConditionKind.NUMERIC_EQUALS:
            expected = parse_ui_number(self.expected_value or "")
            return expected is not None and any(
                parse_ui_number(observed) == expected
                for entity in entities
                for observed in property_values(entity)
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

    def postconditions_satisfied(
        self,
        graph: SemanticSceneGraph,
        *,
        focus_bounds: Rect | None = None,
    ) -> bool:
        """Check whether the current step produced its declared semantic effects."""
        return bool(self.postconditions) and all(
            condition.evaluate(graph, focus_bounds=focus_bounds)
            for condition in self.postconditions
        )


@dataclass(frozen=True)
class Plan:
    """Hold an ordered workflow, its current cursor, and task-level goal conditions."""
    goal: Goal
    steps: tuple[PlanStep, ...]
    planner_name: str
    goal_conditions: tuple[Condition, ...] = ()

    @property
    def complete(self) -> bool:
        return not self.steps

    def goal_satisfied(
        self,
        graph: SemanticSceneGraph,
        verified_conditions: tuple[Condition, ...] = (),
    ) -> bool:
        """Check whether every task-level goal condition currently holds."""
        if self.steps:
            return False
        return not self.goal_conditions or all(
            condition in verified_conditions or condition.evaluate(graph)
            for condition in self.goal_conditions
        )

    def advance(self) -> "Plan":
        """Move the plan cursor past the verified current step."""
        if not self.steps:
            return self
        return Plan(
            self.goal,
            self.steps[1:],
            self.planner_name,
            self.goal_conditions,
        )


class Planner(Protocol):
    """Define the planner interface used by the execution coordinator."""
    def create_plan(self, goal: Goal, graph: SemanticSceneGraph) -> Plan:
        ...
