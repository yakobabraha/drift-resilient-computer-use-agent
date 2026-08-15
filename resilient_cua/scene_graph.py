"""Semantic Scene Graph pattern for explicit, queryable UI state."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Mapping

from .hierarchy import HierarchyNodeKind, UIHierarchy, UIHierarchyNode
from .models import Rect


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


class SceneRelationType(str, Enum):
    CONTAINS = "contains"
    LABELS = "labels"
    SUBMITS = "submits"
    BLOCKS = "blocks"
    ABOVE = "above"
    LEFT_OF = "left_of"


@dataclass(frozen=True)
class SceneEntity:
    entity_id: str
    kind: HierarchyNodeKind
    role: str
    name: str
    bounds: Rect
    enabled: bool
    source_id: str | None
    properties: Mapping[str, str]


@dataclass(frozen=True)
class SceneRelation:
    source_id: str
    relation: SceneRelationType
    target_id: str
    confidence: float


@dataclass(frozen=True)
class SemanticSceneGraph:
    """Static graph for one observation, as specified by the paper."""

    entities: Mapping[str, SceneEntity]
    relations: tuple[SceneRelation, ...]
    root_id: str

    def get(self, entity_id: str) -> SceneEntity | None:
        return self.entities.get(entity_id)

    def related(
        self,
        entity_id: str,
        relation: SceneRelationType | str,
        *,
        outgoing: bool = True,
    ) -> tuple[SceneEntity, ...]:
        relation_type = SceneRelationType(relation)
        if outgoing:
            ids = [
                edge.target_id
                for edge in self.relations
                if edge.source_id == entity_id and edge.relation == relation_type
            ]
        else:
            ids = [
                edge.source_id
                for edge in self.relations
                if edge.target_id == entity_id and edge.relation == relation_type
            ]
        return tuple(self.entities[item] for item in ids)

    def ancestors_of(self, entity_id: str) -> tuple[SceneEntity, ...]:
        ancestors: list[SceneEntity] = []
        current_ids = [entity_id]
        seen = {entity_id}
        while current_ids:
            current = current_ids.pop(0)
            parents = self.related(
                current, SceneRelationType.CONTAINS, outgoing=False
            )
            for parent in parents:
                if parent.entity_id in seen:
                    continue
                seen.add(parent.entity_id)
                ancestors.append(parent)
                current_ids.append(parent.entity_id)
        return tuple(ancestors)

    def descendants_of(self, entity_id: str) -> tuple[SceneEntity, ...]:
        descendants: list[SceneEntity] = []
        current_ids = [entity_id]
        seen = {entity_id}
        while current_ids:
            current = current_ids.pop(0)
            children = self.related(current, SceneRelationType.CONTAINS)
            for child in children:
                if child.entity_id in seen:
                    continue
                seen.add(child.entity_id)
                descendants.append(child)
                current_ids.append(child.entity_id)
        return tuple(descendants)

    def contains(self, container_id: str, entity_id: str) -> bool:
        return any(
            item.entity_id == container_id for item in self.ancestors_of(entity_id)
        )

    def find(
        self,
        *,
        entity_id: str | None = None,
        kind: HierarchyNodeKind | str | None = None,
        role: str | None = None,
        name: str | None = None,
        within: str | None = None,
        enabled: bool | None = None,
        properties: Mapping[str, str] | None = None,
    ) -> tuple[SceneEntity, ...]:
        expected_kind = HierarchyNodeKind(kind) if kind is not None else None
        expected_role = _normalise(role or "")
        expected_name = _normalise(name or "")
        expected_properties = dict(properties or {})
        matches = []
        for entity in self.entities.values():
            if entity.entity_id == self.root_id:
                continue
            if entity_id is not None and entity.entity_id != entity_id:
                continue
            if expected_kind is not None and entity.kind != expected_kind:
                continue
            if expected_role and _normalise(entity.role) != expected_role:
                continue
            if expected_name and expected_name not in _normalise(entity.name):
                continue
            if within is not None and not self.contains(within, entity.entity_id):
                continue
            if enabled is not None and entity.enabled != enabled:
                continue
            if any(entity.properties.get(key) != value for key, value in expected_properties.items()):
                continue
            matches.append(entity)
        return tuple(sorted(matches, key=lambda item: (item.bounds.y, item.bounds.x)))

    def blockers_of(self, entity_id: str) -> tuple[SceneEntity, ...]:
        targets = {entity_id}
        targets.update(item.entity_id for item in self.ancestors_of(entity_id))
        blocker_ids = {
            edge.source_id
            for edge in self.relations
            if edge.relation == SceneRelationType.BLOCKS and edge.target_id in targets
        }
        return tuple(
            sorted(
                (self.entities[item] for item in blocker_ids),
                key=lambda entity: entity.entity_id,
            )
        )


class SemanticSceneGraphBuilder:
    """Create semantic, functional and spatial relations from a UI hierarchy."""

    @staticmethod
    def _overlap(start_a: int, length_a: int, start_b: int, length_b: int) -> int:
        return max(0, min(start_a + length_a, start_b + length_b) - max(start_a, start_b))

    @staticmethod
    def _nearest_ancestor(
        hierarchy: UIHierarchy,
        node_id: str,
        kind: HierarchyNodeKind,
    ) -> UIHierarchyNode | None:
        return next(
            (item for item in hierarchy.ancestors_of(node_id) if item.kind == kind),
            None,
        )

    def build(self, hierarchy: UIHierarchy) -> SemanticSceneGraph:
        entities = {
            node.node_id: SceneEntity(
                entity_id=node.node_id,
                kind=node.kind,
                role=node.role,
                name=node.name,
                bounds=node.bounds,
                enabled=node.enabled,
                source_id=node.source_id,
                properties=dict(node.attributes),
            )
            for node in hierarchy.nodes.values()
        }

        relation_keys: set[tuple[str, SceneRelationType, str]] = set()

        def add(source: str, relation: SceneRelationType, target: str) -> None:
            if source in entities and target in entities and source != target:
                relation_keys.add((source, relation, target))

        for node in hierarchy.nodes.values():
            if node.parent_id is not None:
                add(node.parent_id, SceneRelationType.CONTAINS, node.node_id)

            labelled_target = node.attributes.get("for")
            if node.kind == HierarchyNodeKind.LABEL and labelled_target:
                add(node.node_id, SceneRelationType.LABELS, labelled_target)

            if (
                node.kind == HierarchyNodeKind.CONTROL
                and node.attributes.get("type", "").casefold() == "submit"
            ):
                form = self._nearest_ancestor(
                    hierarchy, node.node_id, HierarchyNodeKind.FORM
                )
                if form is not None:
                    add(node.node_id, SceneRelationType.SUBMITS, form.node_id)

        forms = hierarchy.find(kind=HierarchyNodeKind.FORM)
        dialogs = hierarchy.find(kind=HierarchyNodeKind.DIALOG)
        for dialog in dialogs:
            if dialog.attributes.get("aria-modal", "").casefold() != "true":
                continue
            for form in forms:
                if not hierarchy.contains(dialog.node_id, form.node_id):
                    add(dialog.node_id, SceneRelationType.BLOCKS, form.node_id)

        for parent in hierarchy.nodes.values():
            siblings = [
                hierarchy.nodes[child_id]
                for child_id in parent.child_ids
                if hierarchy.nodes[child_id].kind == HierarchyNodeKind.CONTROL
            ]
            for index, first in enumerate(siblings):
                for second in siblings[index + 1 :]:
                    vertical_overlap = self._overlap(
                        first.bounds.y,
                        first.bounds.height,
                        second.bounds.y,
                        second.bounds.height,
                    )
                    horizontal_overlap = self._overlap(
                        first.bounds.x,
                        first.bounds.width,
                        second.bounds.x,
                        second.bounds.width,
                    )
                    if (
                        vertical_overlap > 0
                        and first.bounds.x + first.bounds.width <= second.bounds.x
                    ):
                        add(first.node_id, SceneRelationType.LEFT_OF, second.node_id)
                    elif (
                        vertical_overlap > 0
                        and second.bounds.x + second.bounds.width <= first.bounds.x
                    ):
                        add(second.node_id, SceneRelationType.LEFT_OF, first.node_id)
                    if (
                        horizontal_overlap > 0
                        and first.bounds.y + first.bounds.height <= second.bounds.y
                    ):
                        add(first.node_id, SceneRelationType.ABOVE, second.node_id)
                    elif (
                        horizontal_overlap > 0
                        and second.bounds.y + second.bounds.height <= first.bounds.y
                    ):
                        add(second.node_id, SceneRelationType.ABOVE, first.node_id)

        relations = tuple(
            SceneRelation(source, relation, target, confidence=1.0)
            for source, relation, target in sorted(
                relation_keys, key=lambda item: (item[0], item[1].value, item[2])
            )
        )
        return SemanticSceneGraph(entities, relations, hierarchy.root_id)
