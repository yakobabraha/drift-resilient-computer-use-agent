"""Application-independent semantic grounding over a Semantic Scene Graph."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

from .hierarchy import HierarchyNodeKind
from .scene_graph import SceneEntity, SceneRelationType, SemanticSceneGraph


_CONTROL_PREFIXES = {
    "box",
    "cbo",
    "cmb",
    "control",
    "ctl",
    "edit",
    "field",
    "fld",
    "input",
    "text",
    "textbox",
    "txt",
}

# Planner descriptions are often longer than the concise label rendered by an
# application (for example, "Product ID field in row 1" versus "Product ID").
# These words describe how the control is phrased, not its domain meaning.
_GENERIC_QUERY_TOKENS = {
    "a",
    "an",
    "at",
    "box",
    "called",
    "control",
    "edit",
    "field",
    "for",
    "in",
    "input",
    "inside",
    "located",
    "named",
    "of",
    "on",
    "specifically",
    "text",
    "textbox",
    "the",
    "under",
    "with",
    "within",
}


def _semantic_tokens(text: str) -> tuple[str, ...]:
    """Tokenize and normalize text used by semantic grounding."""
    expanded = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    tokens = re.findall(r"[a-z0-9]+", expanded.casefold())
    while tokens and tokens[0] in _CONTROL_PREFIXES:
        tokens.pop(0)
    return tuple(token for token in tokens if token not in _GENERIC_QUERY_TOKENS)


def _semantic_similarity(intent: str, evidence: str) -> float:
    """Score token agreement between a query and observed evidence."""
    expected = set(_semantic_tokens(intent))
    observed = set(_semantic_tokens(evidence))
    if not expected or not observed:
        return 0.0
    overlap = len(expected & observed)
    coverage = overlap / len(expected)
    precision = overlap / len(observed)
    # Precision is deliberately weighted more strongly. A visible label is
    # commonly a concise subset of a planner's natural-language description;
    # contextual hierarchy constraints separately disambiguate repeated labels.
    return 0.35 * coverage + 0.65 * precision


@dataclass(frozen=True)
class SemanticEntityMatch:
    """One graph entity grounded to intent with inspectable evidence."""

    entity: SceneEntity
    confidence: float
    source: str
    evidence: str


@dataclass(frozen=True)
class ContextQuery:
    """Semantic constraint over an ancestor in the synthesized hierarchy."""

    semantic_name: str
    kind: HierarchyNodeKind | None = None
    role: str | None = None
    description: str | None = None
    ordinal: int | None = None
    properties: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if not self.semantic_name.strip():
            raise ValueError("context semantic_name must not be empty")
        if self.ordinal is not None and self.ordinal < 0:
            raise ValueError("context ordinal must be non-negative")
        object.__setattr__(self, "properties", dict(self.properties or {}))

    @property
    def display_name(self) -> str:
        return self.description or self.semantic_name

    @property
    def stable_key(self) -> str:
        ordinal = "" if self.ordinal is None else f"[{self.ordinal}]"
        return f"{self.semantic_name}{ordinal}"


class SemanticEntityResolver:
    """Resolve intent without depending on application-specific control IDs."""

    def __init__(self, *, threshold: float = 0.58, ambiguity_margin: float = 0.10):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        if not 0.0 <= ambiguity_margin <= 1.0:
            raise ValueError("ambiguity_margin must be in [0, 1]")
        self.threshold = threshold
        self.ambiguity_margin = ambiguity_margin

    @staticmethod
    def _evidence_strings(entity: SceneEntity) -> tuple[tuple[str, str, float], ...]:
        """Collect labels, properties, and contextual text for entity ranking."""
        values: list[tuple[str, str, float]] = []
        if entity.name:
            values.append(("accessible-name", entity.name, 0.90))
        for property_name in (
            "aria-label",
            "automation_id",
            "control_tip_text",
            "help_text",
            "placeholder",
            "status_bar_text",
            "title",
        ):
            value = entity.properties.get(property_name, "")
            if value:
                values.append((property_name, value, 0.82))
        return tuple(values)

    def resolve(
        self,
        graph: SemanticSceneGraph,
        *,
        intent: str,
        kind: HierarchyNodeKind | None = None,
        role: str | None = None,
        within: str | None = None,
        enabled: bool | None = None,
        properties: Mapping[str, str] | None = None,
        contexts: tuple[ContextQuery, ...] = (),
    ) -> tuple[SemanticEntityMatch, ...]:
        """Rank scene entities against a plan query using semantics, context, role, and ordinal evidence."""
        candidates = graph.find(
            kind=kind,
            role=role,
            within=within,
            enabled=enabled,
            properties=properties,
        )
        scored: list[SemanticEntityMatch] = []
        for entity in candidates:
            context_evidence: list[str] = []
            context_confidences: list[float] = []
            ancestors = graph.ancestors_of(entity.entity_id)
            context_failed = False
            for context in contexts:
                possible = [
                    (
                        ancestor,
                        graph.containment_confidence(
                            ancestor.entity_id,
                            entity.entity_id,
                        ),
                    )
                    for ancestor in ancestors
                    if (context.kind is None or ancestor.kind == context.kind)
                    and (
                        context.role is None
                        or ancestor.role.casefold() == context.role.casefold()
                    )
                    and all(
                        ancestor.properties.get(key) == value
                        for key, value in (context.properties or {}).items()
                    )
                    and (
                        context.ordinal is None
                        or ancestor.properties.get("row-index")
                        == str(context.ordinal)
                    )
                ]
                if context.description:
                    contextual = [
                        (
                            _semantic_similarity(context.display_name, ancestor.name)
                            * containment_confidence,
                            ancestor,
                        )
                        for ancestor, containment_confidence in possible
                    ]
                    contextual = [item for item in contextual if item[0] >= self.threshold]
                    if not contextual:
                        context_failed = True
                        break
                    context_score, matched_context = max(
                        contextual,
                        key=lambda item: (item[0], -item[1].bounds.y, -item[1].bounds.x),
                    )
                elif possible:
                    matched_context, containment_confidence = possible[0]
                    context_score = 0.95 * containment_confidence
                else:
                    context_failed = True
                    break
                context_confidences.append(context_score)
                context_evidence.append(matched_context.name)
            if context_failed:
                continue

            best = SemanticEntityMatch(entity, 0.0, "none", "")
            label_edges = graph.relation_edges(
                entity.entity_id,
                SceneRelationType.LABELS,
                outgoing=False,
            )
            for edge in label_edges:
                label = graph.entities[edge.source_id]
                score = (
                    0.98
                    * edge.confidence
                    * _semantic_similarity(intent, label.name)
                )
                if score > best.confidence:
                    best = SemanticEntityMatch(
                        entity,
                        score,
                        "graph-label",
                        f"{label.name} ({edge.evidence}, relation={edge.confidence:.3f})",
                    )
            for source, evidence, reliability in self._evidence_strings(entity):
                score = reliability * _semantic_similarity(intent, evidence)
                if score > best.confidence:
                    best = SemanticEntityMatch(entity, score, source, evidence)
            if best.confidence > 0.0 and context_confidences:
                contextual_confidence = min(context_confidences)
                best = SemanticEntityMatch(
                    entity,
                    best.confidence * (0.90 + 0.10 * contextual_confidence),
                    f"{best.source}+context",
                    " within ".join((best.evidence, *context_evidence)),
                )
            if best.confidence >= self.threshold:
                scored.append(best)

        # For text-entry controls, a synthesized LABELS edge is stronger
        # addressing evidence than an OCR-named edge rectangle. The latter
        # may simply be the visible label itself, while the relation explicitly
        # identifies the neighbouring control that accepts input.
        if (role or "").casefold() in {"textbox", "combobox", "spinbutton"}:
            relational = [
                match
                for match in scored
                if match.source.startswith("graph-label")
            ]
            if relational:
                scored = relational
        scored.sort(
            key=lambda match: (
                -match.confidence,
                match.entity.bounds.y,
                match.entity.bounds.x,
            )
        )
        if not scored:
            return ()
        if (
            len(scored) > 1
            and scored[0].confidence - scored[1].confidence < self.ambiguity_margin
        ):
            return ()
        return (scored[0],)


DEFAULT_SEMANTIC_RESOLVER = SemanticEntityResolver()
