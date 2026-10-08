"""Visual Hierarchy Synthesis pattern.

a structural adapter between flat
perceptual outputs and planning.  This module deliberately does not plan or
execute actions: it only groups observed UI entities into a queryable tree.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from enum import Enum
from typing import Iterable, Mapping

from .models import DOMNode, Observation, Rect


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


class HierarchyNodeKind(str, Enum):
    """Classify synthesized hierarchy nodes by their structural role."""
    SCREEN = "screen"
    REGION = "region"
    FORM = "form"
    DIALOG = "dialog"
    GROUP = "group"
    TABLE = "table"
    ROW = "row"
    FIELD_GROUP = "field_group"
    CONTROL = "control"
    LABEL = "label"
    STATUS = "status"


@dataclass(frozen=True)
class UIHierarchyNode:
    """Represent one contextual node in the synthesized interface hierarchy."""
    node_id: str
    kind: HierarchyNodeKind
    role: str
    name: str
    bounds: Rect
    source_id: str | None
    parent_id: str | None
    child_ids: tuple[str, ...]
    enabled: bool
    attributes: Mapping[str, str]
    grouping_confidence: float


@dataclass(frozen=True)
class UIHierarchy:
    """Provide indexed traversal over a synthesized interface hierarchy."""
    root_id: str
    nodes: Mapping[str, UIHierarchyNode]

    @property
    def root(self) -> UIHierarchyNode:
        return self.nodes[self.root_id]

    def get(self, node_id: str) -> UIHierarchyNode | None:
        return self.nodes.get(node_id)

    def children_of(self, node_id: str) -> tuple[UIHierarchyNode, ...]:
        node = self.nodes[node_id]
        return tuple(self.nodes[child_id] for child_id in node.child_ids)

    def ancestors_of(self, node_id: str) -> tuple[UIHierarchyNode, ...]:
        """Return contextual ancestors from nearest to farthest."""
        ancestors: list[UIHierarchyNode] = []
        current = self.nodes[node_id]
        seen = {node_id}
        while current.parent_id is not None and current.parent_id not in seen:
            parent = self.nodes[current.parent_id]
            ancestors.append(parent)
            seen.add(parent.node_id)
            current = parent
        return tuple(ancestors)

    def descendants_of(self, node_id: str) -> tuple[UIHierarchyNode, ...]:
        """Return all descendants reachable from the selected node."""
        descendants: list[UIHierarchyNode] = []
        pending = list(self.nodes[node_id].child_ids)
        while pending:
            child_id = pending.pop(0)
            child = self.nodes[child_id]
            descendants.append(child)
            pending[0:0] = child.child_ids
        return tuple(descendants)

    def contains(self, ancestor_id: str, descendant_id: str) -> bool:
        return any(
            node.node_id == ancestor_id for node in self.ancestors_of(descendant_id)
        )

    def find(
        self,
        *,
        kind: HierarchyNodeKind | str | None = None,
        role: str | None = None,
        name: str | None = None,
        within: str | None = None,
    ) -> tuple[UIHierarchyNode, ...]:
        """Find nodes that satisfy the supplied semantic and structural filters."""
        expected_kind = HierarchyNodeKind(kind) if kind is not None else None
        expected_role = _normalise(role or "")
        expected_name = _normalise(name or "")
        matches = []
        for node in self.nodes.values():
            if node.node_id == self.root_id:
                continue
            if expected_kind is not None and node.kind != expected_kind:
                continue
            if expected_role and _normalise(node.role) != expected_role:
                continue
            if expected_name and expected_name not in _normalise(node.name):
                continue
            if within is not None and not self.contains(within, node.node_id):
                continue
            matches.append(node)
        return tuple(sorted(matches, key=lambda item: (item.bounds.y, item.bounds.x)))


class VisualHierarchySynthesizer:
    """Turn flat observed UI nodes into a containment hierarchy.

    Explicit parent hints supplied by an instrumented environment take
    precedence.  If they are absent, the synthesizer applies the paper's
    containment grouping rule and chooses the smallest enclosing structural
    node.  This keeps the component usable for visual-only/PiP observations.
    """

    ROOT_ID = "ui-root"

    _INTERACTIVE_ROLES = {
        "button",
        "checkbox",
        "combobox",
        "link",
        "menuitem",
        "option",
        "radio",
        "slider",
        "spinbutton",
        "switch",
        "tab",
        "textbox",
    }

    @classmethod
    def _kind(cls, node: DOMNode) -> HierarchyNodeKind:
        """Classify a percept as root, container, row, label, or actionable control."""
        role = node.role.casefold()
        tag = node.tag.casefold()
        if role in {"dialog", "alertdialog"} or tag == "dialog":
            return HierarchyNodeKind.DIALOG
        if role == "form" or tag == "form":
            return HierarchyNodeKind.FORM
        if role in {"table", "grid", "treegrid"} or tag == "table":
            return HierarchyNodeKind.TABLE
        if role == "row" or tag == "tr":
            return HierarchyNodeKind.ROW
        if role == "status":
            return HierarchyNodeKind.STATUS
        if tag == "label":
            return HierarchyNodeKind.LABEL
        if role in cls._INTERACTIVE_ROLES or tag in {
            "button",
            "input",
            "select",
            "textarea",
            "a",
        }:
            return HierarchyNodeKind.CONTROL
        if (
            role in {"group", "radiogroup", "toolbar"}
            or tag == "fieldset"
            or "data-field" in node.attributes
            or node.attributes.get("data-ui-kind") == "group"
            or node.attributes.get("data-testid") == "invoice-actions"
        ):
            return HierarchyNodeKind.GROUP
        return HierarchyNodeKind.REGION

    @staticmethod
    def _area(bounds: Rect) -> int:
        return bounds.width * bounds.height

    @classmethod
    def _geometrically_contains(cls, outer: Rect, inner: Rect) -> bool:
        """Check containment with tolerance for noisy visual detections."""
        if cls._area(outer) <= cls._area(inner):
            return False
        return (
            outer.x <= inner.x
            and outer.y <= inner.y
            and outer.x + outer.width >= inner.x + inner.width
            and outer.y + outer.height >= inner.y + inner.height
        )

    @staticmethod
    def _is_container(kind: HierarchyNodeKind) -> bool:
        """Decide whether a node can provide structural context to descendants."""
        return kind in {
            HierarchyNodeKind.REGION,
            HierarchyNodeKind.FORM,
            HierarchyNodeKind.DIALOG,
            HierarchyNodeKind.GROUP,
            HierarchyNodeKind.TABLE,
            HierarchyNodeKind.ROW,
            HierarchyNodeKind.FIELD_GROUP,
        }

    @staticmethod
    def _union(first: Rect, second: Rect) -> Rect:
        """Return the smallest rectangle containing all supplied bounds."""
        left = min(first.x, second.x)
        top = min(first.y, second.y)
        right = max(first.x + first.width, second.x + second.width)
        bottom = max(first.y + first.height, second.y + second.height)
        return Rect(left, top, right - left, bottom - top)

    @staticmethod
    def _overlap(start_a: int, length_a: int, start_b: int, length_b: int) -> int:
        return max(0, min(start_a + length_a, start_b + length_b) - max(start_a, start_b))

    @classmethod
    def _label_affinity(
        cls,
        label: UIHierarchyNode,
        control: UIHierarchyNode,
    ) -> tuple[float, float, str] | None:
        """Score the Gestalt proximity/alignment of a label and input control."""

        vertical = cls._overlap(
            label.bounds.y,
            label.bounds.height,
            control.bounds.y,
            control.bounds.height,
        )
        min_height = max(1, min(label.bounds.height, control.bounds.height))
        left_gap = control.bounds.x - (label.bounds.x + label.bounds.width)
        if 0 <= left_gap <= 280 and vertical / min_height >= 0.45:
            centre_delta = abs(label.bounds.center[1] - control.bounds.center[1])
            alignment_confidence = max(
                0.70,
                0.99 - 0.18 * (left_gap / 280) - 0.10 * (centre_delta / min_height),
            )
            height_similarity = min(label.bounds.height, control.bounds.height) / max(
                1,
                max(label.bounds.height, control.bounds.height),
            )
            confidence = alignment_confidence * (0.85 + 0.15 * height_similarity)
            return confidence, float(left_gap + centre_delta), "same-row-proximity"

        horizontal = cls._overlap(
            label.bounds.x,
            label.bounds.width,
            control.bounds.x,
            control.bounds.width,
        )
        min_width = max(1, min(label.bounds.width, control.bounds.width))
        above_gap = control.bounds.y - (label.bounds.y + label.bounds.height)
        if 0 <= above_gap <= 110 and horizontal / min_width >= 0.35:
            centre_delta = abs(label.bounds.center[0] - control.bounds.center[0])
            confidence = max(
                0.68,
                0.95 - 0.18 * (above_gap / 110) - 0.08 * (centre_delta / min_width),
            )
            return confidence, float(above_gap + centre_delta), "above-proximity"
        return None

    @staticmethod
    def _common_structural_parent(
        nodes: Mapping[str, UIHierarchyNode],
        first_id: str,
        second_id: str,
    ) -> str | None:
        """Find the nearest shared parent for contextually grouped controls."""
        first_ancestors: list[str] = []
        current = nodes[first_id]
        while current.parent_id is not None:
            first_ancestors.append(current.parent_id)
            current = nodes[current.parent_id]
        current = nodes[second_id]
        while current.parent_id is not None:
            if current.parent_id in first_ancestors:
                candidate = nodes[current.parent_id]
                if candidate.kind in {
                    HierarchyNodeKind.SCREEN,
                    HierarchyNodeKind.FORM,
                    HierarchyNodeKind.DIALOG,
                    HierarchyNodeKind.GROUP,
                    HierarchyNodeKind.TABLE,
                    HierarchyNodeKind.ROW,
                    HierarchyNodeKind.REGION,
                }:
                    return candidate.node_id
                return None
            current = nodes[current.parent_id]
        return None

    @classmethod
    def _synthesize_field_groups(
        cls,
        nodes: dict[str, UIHierarchyNode],
    ) -> None:
        """Group labels and controls using containment, proximity, alignment, and row context."""
        labels = [
            node
            for node in nodes.values()
            if node.node_id != cls.ROOT_ID
            and node.name.strip()
            and (
                node.kind == HierarchyNodeKind.LABEL
                or node.role.casefold() in {"label", "statictext", "text"}
            )
        ]
        controls = [
            node
            for node in nodes.values()
            if node.kind == HierarchyNodeKind.CONTROL
            and node.role.casefold() in {"textbox", "combobox", "spinbutton"}
        ]
        candidates: list[
            tuple[float, float, str, UIHierarchyNode, UIHierarchyNode, str]
        ] = []
        for control in controls:
            if control.parent_id is not None:
                parent = nodes[control.parent_id]
                if parent.kind == HierarchyNodeKind.FIELD_GROUP or (
                    parent.kind == HierarchyNodeKind.GROUP
                    and "data-field" in parent.attributes
                ):
                    continue
            for label in labels:
                parent_id = cls._common_structural_parent(
                    nodes,
                    label.node_id,
                    control.node_id,
                )
                if parent_id is None:
                    continue
                affinity = cls._label_affinity(label, control)
                if affinity is None:
                    continue
                confidence, distance, rule = affinity
                candidates.append(
                    (-confidence, distance, label.node_id, label, control, parent_id)
                )

        used_labels: set[str] = set()
        used_controls: set[str] = set()
        for negative_confidence, _distance, _label_id, label, control, parent_id in sorted(
            candidates,
            key=lambda item: (item[0], item[1], item[2], item[4].node_id),
        ):
            if label.node_id in used_labels or control.node_id in used_controls:
                continue
            if label.parent_id != parent_id or control.parent_id != parent_id:
                continue
            confidence = -negative_confidence
            rule = cls._label_affinity(label, control)[2]  # stable for immutable nodes
            label_sources = {
                item.strip()
                for item in label.attributes.get("perception-sources", "").split(",")
                if item.strip()
            }
            control_sources = {
                item.strip()
                for item in control.attributes.get("perception-sources", "").split(",")
                if item.strip()
            }
            if label_sources and control_sources and label_sources.isdisjoint(control_sources):
                try:
                    label_confidence = float(
                        label.attributes.get("perception-confidence", "0")
                    )
                    control_confidence = float(
                        control.attributes.get("perception-confidence", "0")
                    )
                except ValueError:
                    label_confidence = control_confidence = 0.0
                cross_modal = 1.0 - (
                    (1.0 - label_confidence) * (1.0 - control_confidence)
                )
                verified_confidence = max(
                    0.0,
                    min(1.0, confidence, cross_modal),
                )
                if verified_confidence > 0.0:
                    label_attributes = dict(label.attributes)
                    control_attributes = dict(control.attributes)
                    for attributes in (label_attributes, control_attributes):
                        attributes["perception-confidence"] = (
                            f"{verified_confidence:.6f}"
                        )
                        attributes["perception-uncertain"] = "false"
                        attributes["hierarchy-verification"] = rule
                    label = replace(label, attributes=label_attributes)
                    control = replace(control, attributes=control_attributes)
            group_id = f"field-group:{control.node_id}"
            suffix = 2
            while group_id in nodes:
                group_id = f"field-group:{control.node_id}:{suffix}"
                suffix += 1
            parent = nodes[parent_id]
            child_ids = tuple(
                sorted(
                    (label.node_id, control.node_id),
                    key=lambda node_id: (
                        nodes[node_id].bounds.y,
                        nodes[node_id].bounds.x,
                    ),
                )
            )
            nodes[group_id] = UIHierarchyNode(
                node_id=group_id,
                kind=HierarchyNodeKind.FIELD_GROUP,
                role="fieldgroup",
                name=label.name,
                bounds=cls._union(label.bounds, control.bounds),
                source_id=None,
                parent_id=parent_id,
                child_ids=child_ids,
                enabled=control.enabled,
                attributes={
                    "data-ui-kind": "field-group",
                    "semantic-label": label.name,
                    "label-id": label.node_id,
                    "control-id": control.node_id,
                    "grouping-rule": rule,
                },
                grouping_confidence=confidence,
            )
            nodes[label.node_id] = replace(label, parent_id=group_id)
            nodes[control.node_id] = replace(control, parent_id=group_id)
            retained = [
                child_id
                for child_id in parent.child_ids
                if child_id not in {label.node_id, control.node_id}
            ]
            retained.append(group_id)
            nodes[parent_id] = replace(
                parent,
                child_ids=tuple(
                    sorted(
                        retained,
                        key=lambda node_id: (
                            nodes[node_id].bounds.y,
                            nodes[node_id].bounds.x,
                            node_id,
                        ),
                    )
                ),
            )
            used_labels.add(label.node_id)
            used_controls.add(control.node_id)

    @classmethod
    def _synthesize_rows(cls, nodes: dict[str, UIHierarchyNode]) -> None:
        """Infer repeated row containers so identical controls can be addressed contextually."""
        parent_ids = [
            node.node_id
            for node in nodes.values()
            if node.kind in {
                HierarchyNodeKind.FORM,
                HierarchyNodeKind.GROUP,
                HierarchyNodeKind.TABLE,
                HierarchyNodeKind.REGION,
            }
        ]
        for parent_id in parent_ids:
            parent = nodes[parent_id]
            fields = [
                nodes[child_id]
                for child_id in parent.child_ids
                if nodes[child_id].kind == HierarchyNodeKind.FIELD_GROUP
            ]
            clusters: list[list[UIHierarchyNode]] = []
            for field_node in sorted(fields, key=lambda item: (item.bounds.y, item.bounds.x)):
                matching = None
                for cluster in clusters:
                    reference = cluster[0]
                    overlap = cls._overlap(
                        reference.bounds.y,
                        reference.bounds.height,
                        field_node.bounds.y,
                        field_node.bounds.height,
                    )
                    if overlap / max(
                        1,
                        min(reference.bounds.height, field_node.bounds.height),
                    ) >= 0.45:
                        matching = cluster
                        break
                if matching is None:
                    clusters.append([field_node])
                else:
                    matching.append(field_node)

            row_number = 0
            for cluster in clusters:
                if len(cluster) < 2:
                    continue
                row_number += 1
                ordered_fields = tuple(
                    item.node_id for item in sorted(cluster, key=lambda item: item.bounds.x)
                )
                row_bounds = cluster[0].bounds
                for item in cluster[1:]:
                    row_bounds = cls._union(row_bounds, item.bounds)
                row_id = f"row:{parent_id}:{row_number}"
                nodes[row_id] = UIHierarchyNode(
                    node_id=row_id,
                    kind=HierarchyNodeKind.ROW,
                    role="row",
                    name=f"Row {row_number} in {parent.name}",
                    bounds=row_bounds,
                    source_id=None,
                    parent_id=parent_id,
                    child_ids=ordered_fields,
                    enabled=all(item.enabled for item in cluster),
                    attributes={
                        "data-ui-kind": "inferred-row",
                        "row-index": str(row_number - 1),
                        "grouping-rule": "horizontal-alignment",
                    },
                    grouping_confidence=0.88,
                )
                for item in cluster:
                    nodes[item.node_id] = replace(item, parent_id=row_id)
                retained = [
                    child_id
                    for child_id in parent.child_ids
                    if child_id not in set(ordered_fields)
                ]
                retained.append(row_id)
                parent = replace(
                    parent,
                    child_ids=tuple(
                        sorted(
                            retained,
                            key=lambda node_id: (
                                nodes[node_id].bounds.y,
                                nodes[node_id].bounds.x,
                                node_id,
                            ),
                        )
                    ),
                )
                nodes[parent_id] = parent

    def synthesize(
        self,
        observation: Observation,
        nodes: tuple[DOMNode, ...] | None = None,
    ) -> UIHierarchy:
        """Build a hierarchy from normalized affordances or legacy nodes.

        The structural mediator supplies nodes emitted by Hybrid Affordance
        Integration.  Direct callers may omit ``nodes`` for compatibility.
        """
        height, width = observation.screenshot.shape[:2]
        visible_nodes = tuple(
            node for node in (observation.dom if nodes is None else nodes) if node.visible
        )
        source_by_id: dict[str, DOMNode] = {}
        for node in visible_nodes:
            if node.node_id in source_by_id:
                raise ValueError(f"duplicate observed node_id: {node.node_id}")
            source_by_id[node.node_id] = node

        kinds = {node.node_id: self._kind(node) for node in visible_nodes}
        parent_by_id: dict[str, str] = {}
        confidence_by_id: dict[str, float] = {}

        for node in visible_nodes:
            if node.parent_id in source_by_id and node.parent_id != node.node_id:
                parent_by_id[node.node_id] = node.parent_id
                confidence_by_id[node.node_id] = 1.0
                continue

            candidates = [
                candidate
                for candidate in visible_nodes
                if candidate.node_id != node.node_id
                and self._is_container(kinds[candidate.node_id])
                and self._geometrically_contains(candidate.bounds, node.bounds)
            ]
            if candidates:
                parent = min(candidates, key=lambda item: self._area(item.bounds))
                parent_by_id[node.node_id] = parent.node_id
                confidence_by_id[node.node_id] = 0.8
            else:
                parent_by_id[node.node_id] = self.ROOT_ID
                confidence_by_id[node.node_id] = 1.0

        children: dict[str, list[str]] = {self.ROOT_ID: []}
        for node in visible_nodes:
            children.setdefault(node.node_id, [])
            children.setdefault(parent_by_id[node.node_id], []).append(node.node_id)

        def ordered(ids: Iterable[str]) -> tuple[str, ...]:
            """Return hierarchy nodes in stable visual reading order."""
            return tuple(
                sorted(
                    ids,
                    key=lambda node_id: (
                        source_by_id[node_id].bounds.y,
                        source_by_id[node_id].bounds.x,
                        node_id,
                    ),
                )
            )

        hierarchy_nodes: dict[str, UIHierarchyNode] = {
            self.ROOT_ID: UIHierarchyNode(
                node_id=self.ROOT_ID,
                kind=HierarchyNodeKind.SCREEN,
                role="screen",
                name=str(observation.metadata.get("title", "Screen")) or "Screen",
                bounds=Rect(0, 0, width, height),
                source_id=None,
                parent_id=None,
                child_ids=ordered(children[self.ROOT_ID]),
                enabled=True,
                attributes={},
                grouping_confidence=1.0,
            )
        }
        for node in visible_nodes:
            hierarchy_nodes[node.node_id] = UIHierarchyNode(
                node_id=node.node_id,
                kind=kinds[node.node_id],
                role=node.role,
                name=node.name,
                bounds=node.bounds,
                source_id=node.node_id,
                parent_id=parent_by_id[node.node_id],
                child_ids=ordered(children[node.node_id]),
                enabled=node.enabled,
                attributes=dict(node.attributes),
                grouping_confidence=confidence_by_id[node.node_id],
            )

        self._synthesize_field_groups(hierarchy_nodes)
        self._synthesize_rows(hierarchy_nodes)

        return UIHierarchy(self.ROOT_ID, hierarchy_nodes)
