from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .config import AgentConfig
from .models import Affordance, Anchor, AnchorMatch, DOMNode, FusedTarget, Observation, Rect


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


class DOMTransducer:
    """Distils raw structural nodes into a task-relevant Page Affordance Model."""

    INTERACTIVE_ROLES = {
        "button",
        "checkbox",
        "combobox",
        "link",
        "menuitem",
        "option",
        "radio",
        "textbox",
    }

    def transduce(self, nodes: tuple[DOMNode, ...], target: str) -> tuple[Affordance, ...]:
        target_tokens = set(_normalise(target).split())
        affordances: list[Affordance] = []
        for node in nodes:
            if not node.visible or node.role not in self.INTERACTIVE_ROLES:
                continue
            name_tokens = set(_normalise(node.name).split())
            overlap = len(target_tokens & name_tokens) / max(1, len(target_tokens | name_tokens))
            exact = float(_normalise(target) in {_normalise(node.name), _normalise(node.node_id)})
            confidence = min(1.0, 0.25 + 0.5 * exact + 0.25 * overlap)
            affordances.append(
                Affordance(
                    semantic_id=_normalise(node.name) or node.node_id,
                    role=node.role,
                    name=node.name,
                    bounds=node.bounds,
                    enabled=node.enabled,
                    source_id=node.node_id,
                    structural_confidence=confidence if node.enabled else 0.0,
                )
            )
        return tuple(sorted(affordances, key=lambda item: item.structural_confidence, reverse=True))


class AnchorCache:
    """Fast visual memory using zero-normalised template matching."""

    def __init__(self, config: AgentConfig):
        self.config = config
        self._anchors: dict[str, Anchor] = {}

    def __contains__(self, semantic_id: str) -> bool:
        return semantic_id in self._anchors

    def learn(self, semantic_id: str, screenshot: np.ndarray, bounds: Rect) -> None:
        crop = self._crop(screenshot, bounds, self.config.template_padding)
        if crop.size == 0 or float(crop.std()) < self.config.min_template_variance:
            return
        anchor = self._anchors.get(semantic_id)
        if anchor is None or anchor.template.shape != crop.shape:
            self._anchors[semantic_id] = Anchor(semantic_id, crop.copy(), bounds)
            return
        anchor.template = (0.8 * anchor.template + 0.2 * crop).astype(np.uint8)
        anchor.last_bounds = bounds
        anchor.observations += 1

    def locate(self, semantic_id: str, screenshot: np.ndarray) -> AnchorMatch:
        anchor = self._anchors.get(semantic_id)
        if anchor is None:
            return AnchorMatch(semantic_id, None, 0.0, "cache-miss")
        template = anchor.template
        height, width = screenshot.shape[:2]
        radius = self.config.template_search_radius
        expected = anchor.last_bounds
        search = Rect(
            expected.x - radius,
            expected.y - radius,
            expected.width + 2 * radius,
            expected.height + 2 * radius,
        ).clamp(width, height)
        region = screenshot[search.y : search.y + search.height, search.x : search.x + search.width]
        score, offset = self._match(region, template)
        if offset is None:
            return AnchorMatch(semantic_id, None, 0.0, "template-too-large")
        x, y = offset
        bounds = Rect(search.x + x, search.y + y, template.shape[1], template.shape[0])
        return AnchorMatch(semantic_id, bounds, score, "cached-template")

    @staticmethod
    def _crop(image: np.ndarray, bounds: Rect, padding: int) -> np.ndarray:
        height, width = image.shape[:2]
        rect = Rect(
            bounds.x - padding,
            bounds.y - padding,
            bounds.width + 2 * padding,
            bounds.height + 2 * padding,
        ).clamp(width, height)
        return image[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width]

    @staticmethod
    def _match(region: np.ndarray, template: np.ndarray) -> tuple[float, tuple[int, int] | None]:
        if region.ndim == 3:
            region = region.mean(axis=2)
        if template.ndim == 3:
            template = template.mean(axis=2)
        rh, rw = region.shape
        th, tw = template.shape
        if th > rh or tw > rw:
            return 0.0, None
        template_f = template.astype(np.float32)
        template_f -= template_f.mean()
        template_norm = float(np.linalg.norm(template_f))
        if template_norm < 1e-6:
            return 0.0, None
        best_score = -1.0
        best_offset = (0, 0)
        # UI elements are small in the simulator; exhaustive matching keeps the
        # implementation dependency-free and deterministic.
        for y in range(rh - th + 1):
            for x in range(rw - tw + 1):
                patch = region[y : y + th, x : x + tw].astype(np.float32)
                patch -= patch.mean()
                denom = float(np.linalg.norm(patch)) * template_norm
                score = float(np.sum(patch * template_f) / denom) if denom > 1e-6 else -1.0
                if score > best_score:
                    best_score, best_offset = score, (x, y)
        return max(0.0, min(1.0, (best_score + 1.0) / 2.0)), best_offset


@dataclass(frozen=True)
class HybridPerception:
    transducer: DOMTransducer
    anchors: AnchorCache
    config: AgentConfig

    def resolve(
        self,
        observation: Observation,
        target: str,
        *,
        observed_target: str | None = None,
    ) -> FusedTarget:
        """Ground a stable semantic target in the current observation.

        ``target`` remains the cache key used by the planner.  A separate
        ``observed_target`` lets the structural branch match a label that has
        drifted (for example, Vendor -> Supplier organisation) without
        teaching the visual cache a new task-level identity.
        """
        pam = self.transducer.transduce(
            observation.dom,
            observed_target or target,
        )
        structural = pam[0] if pam else None
        visual = self.anchors.locate(target, observation.screenshot)
        structural_confidence = structural.structural_confidence if structural else 0.0
        visual_confidence = visual.confidence

        if structural and visual.bounds:
            distance = np.linalg.norm(np.array(structural.bounds.center) - np.array(visual.bounds.center))
            scale = max(structural.bounds.width, structural.bounds.height, 1)
            agreement = float(np.exp(-distance / scale))
            confidence = (
                self.config.structural_weight * structural_confidence
                + self.config.visual_weight * visual_confidence
            ) * agreement
            bounds = visual.bounds if visual_confidence >= structural_confidence else structural.bounds
            reason = "visual-structural-fusion"
        elif visual.bounds:
            confidence = self.config.visual_weight * visual_confidence
            bounds = visual.bounds
            reason = "visual-only"
        elif structural:
            confidence = self.config.structural_weight * structural_confidence
            bounds = structural.bounds
            reason = "structural-only"
        else:
            confidence, bounds, reason = 0.0, None, "target-not-observed"

        return FusedTarget(
            semantic_id=target,
            bounds=bounds,
            confidence=float(confidence),
            structural_confidence=structural_confidence,
            visual_confidence=visual_confidence,
            reason=reason,
        )

    def reanchor(self, target: str, observation: Observation, bounds: Rect) -> None:
        self.anchors.learn(target, observation.screenshot, bounds)
