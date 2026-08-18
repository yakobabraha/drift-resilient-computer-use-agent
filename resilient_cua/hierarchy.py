"""Visual Hierarchy Synthesis pattern.

a structural adapter between flat
perceptual outputs and planning.  This module deliberately does not plan or
execute actions: it only groups observed UI entities into a queryable tree.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Mapping

from .models import DOMNode, Observation, Rect


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


class HierarchyNodeKind(str, Enum):
    SCREEN = "screen"
    REGION = "region"
    FORM = "form"
    DIALOG = "dialog"
    GROUP = "group"
    TABLE = "table"
    ROW = "row"
    CONTROL = "control"
    LABEL = "label"
    STATUS = "status"


@dataclass(frozen=True)
class UIHierarchyNode:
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
        return kind in {
            HierarchyNodeKind.REGION,
            HierarchyNodeKind.FORM,
            HierarchyNodeKind.DIALOG,
            HierarchyNodeKind.GROUP,
            HierarchyNodeKind.TABLE,
            HierarchyNodeKind.ROW,
        }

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

        return UIHierarchy(self.ROOT_ID, hierarchy_nodes)
