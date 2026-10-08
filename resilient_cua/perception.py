"""Maintain structural affordances and verified visual anchors for fast-path grounding."""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import AgentConfig
from .affordance_integration import HybridAffordanceIntegrator, IntegratedAffordance
from .models import Affordance, Anchor, AnchorMatch, DOMNode, FusedTarget, Observation, Rect


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


class DOMTransducer:
    """Rank normalized affordances for one semantic target.

    ``transduce`` remains as a compatibility adapter for older tests and the
    simulator.  Runtime grounding uses ``transduce_affordances`` so confidence
    and conflicts from Hybrid Affordance Integration are preserved.
    """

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

    @staticmethod
    def _semantic_confidence(target: str, name: str, source_id: str) -> float:
        """Estimate label agreement between a target hint and a structural node."""
        target_tokens = set(_normalise(target).split())
        name_tokens = set(_normalise(name).split())
        overlap = len(target_tokens & name_tokens) / max(
            1,
            len(target_tokens | name_tokens),
        )
        exact = float(
            _normalise(target) in {_normalise(name), _normalise(source_id)}
        )
        return min(1.0, 0.25 + 0.5 * exact + 0.25 * overlap)

    def transduce(self, nodes: tuple[DOMNode, ...], target: str) -> tuple[Affordance, ...]:
        """Prune raw structural nodes into compact planner-facing affordances."""
        affordances: list[Affordance] = []
        for node in nodes:
            if not node.visible or node.role not in self.INTERACTIVE_ROLES:
                continue
            confidence = self._semantic_confidence(target, node.name, node.node_id)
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

    def transduce_affordances(
        self,
        affordances: tuple[IntegratedAffordance, ...],
        target: str,
    ) -> tuple[Affordance, ...]:
        """Convert fused affordances into the planner-facing structural representation."""
        ranked: list[Affordance] = []
        for item in affordances:
            if item.role not in self.INTERACTIVE_ROLES or not item.enabled:
                continue
            semantic = self._semantic_confidence(
                target,
                item.name,
                item.affordance_id,
            )
            ranked.append(
                Affordance(
                    semantic_id=_normalise(item.name) or item.affordance_id,
                    role=item.role,
                    name=item.name,
                    bounds=item.bounds,
                    enabled=item.enabled,
                    source_id=item.affordance_id,
                    structural_confidence=semantic * item.confidence,
                    perception_sources=item.sources,
                    uncertain=item.uncertain,
                    conflicts=item.conflicts,
                )
            )
        return tuple(
            sorted(
                ranked,
                key=lambda item: item.structural_confidence,
                reverse=True,
            )
        )


class AnchorCache:
    """Versioned visual memory using zero-normalised template matching."""

    FORMAT_VERSION = 3

    def __init__(self, config: AgentConfig):
        self.config = config
        self._anchors: dict[str, Anchor] = {}
        self._versions: dict[str, int] = {}
        self._invalidation_reasons: dict[str, str] = {}

    def __contains__(self, semantic_id: str) -> bool:
        return semantic_id in self._anchors

    def get(self, semantic_id: str) -> Anchor | None:
        return self._anchors.get(semantic_id)

    def entries(self) -> tuple[Anchor, ...]:
        """Return a stable read-only snapshot for diagnostics and evaluation."""
        return tuple(self._anchors[key] for key in sorted(self._anchors))

    @property
    def invalidations(self) -> dict[str, str]:
        return dict(self._invalidation_reasons)

    def learn(
        self,
        semantic_id: str,
        screenshot: np.ndarray,
        bounds: Rect,
        *,
        confidence: float = 1.0,
        source: str = "verified-action",
        replace: bool = False,
        context_bounds: Rect | None = None,
        mask_action_interior: bool | None = None,
        require_semantic_context: bool | None = None,
    ) -> Anchor | None:
        """Crop and version a target template only after the corresponding action was verified."""
        existing = self._anchors.get(semantic_id)
        if mask_action_interior is None:
            mask_action_interior = bool(
                existing is not None and existing.mask_action_interior
            )
        if require_semantic_context is None:
            require_semantic_context = bool(
                existing is not None and existing.require_semantic_context
            )
        if context_bounds is None and existing is not None:
            # Focus-only warm perception may omit the original label/group.
            # Project the already learned contextual window around the newly
            # verified action rather than degrading back to a generic textbox
            # crop.
            reference_bounds = Rect(
                bounds.x - existing.action_offset_x,
                bounds.y - existing.action_offset_y,
                existing.template.shape[1],
                existing.template.shape[0],
            )
            padding = 0
        else:
            reference_bounds = context_bounds or bounds
            padding = self.config.template_padding
        crop, crop_bounds = self._crop_with_bounds(
            screenshot,
            reference_bounds,
            padding,
        )
        if crop.size == 0 or float(crop.std()) < self.config.min_template_variance:
            return None
        action_offset_x = bounds.x - crop_bounds.x
        action_offset_y = bounds.y - crop_bounds.y
        version = self._versions.get(semantic_id, 0) + 1
        anchor = existing
        if anchor is None or anchor.template.shape != crop.shape:
            anchor = Anchor(
                semantic_id=semantic_id,
                template=crop.copy(),
                last_bounds=bounds,
                action_offset_x=action_offset_x,
                action_offset_y=action_offset_y,
                mask_action_interior=mask_action_interior,
                require_semantic_context=require_semantic_context,
                observations=1,
                version=version,
                confidence=confidence,
                source=source,
                updated_at=time.time(),
            )
            self._anchors[semantic_id] = anchor
        elif replace:
            # A semantically verified supervisor repair is a regime change,
            # not another noisy sample of the old layout. Retaining 80% of a
            # stale template prevented the repaired anchor from qualifying on
            # the next unchanged episode.
            anchor = Anchor(
                semantic_id=semantic_id,
                template=crop.copy(),
                last_bounds=bounds,
                action_offset_x=action_offset_x,
                action_offset_y=action_offset_y,
                mask_action_interior=mask_action_interior,
                require_semantic_context=require_semantic_context,
                observations=anchor.observations + 1,
                version=version,
                confidence=confidence,
                source=source,
                updated_at=time.time(),
            )
            self._anchors[semantic_id] = anchor
        else:
            anchor = Anchor(
                semantic_id=semantic_id,
                template=(0.8 * anchor.template + 0.2 * crop).astype(np.uint8),
                last_bounds=bounds,
                action_offset_x=action_offset_x,
                action_offset_y=action_offset_y,
                mask_action_interior=mask_action_interior,
                require_semantic_context=require_semantic_context,
                observations=anchor.observations + 1,
                version=version,
                confidence=confidence,
                source=source,
                updated_at=time.time(),
            )
            self._anchors[semantic_id] = anchor
        self._versions[semantic_id] = version
        self._invalidation_reasons.pop(semantic_id, None)
        return anchor

    def invalidate(self, semantic_id: str, reason: str) -> bool:
        """Prevent an unreliable cached entry from driving the fast path."""
        anchor = self._anchors.pop(semantic_id, None)
        if anchor is None:
            return False
        self._versions[semantic_id] = max(
            self._versions.get(semantic_id, 0),
            anchor.version,
        )
        self._invalidation_reasons[semantic_id] = reason
        return True

    def save(self, path: str | Path) -> Path:
        """Atomically persist templates and non-pickle metadata to an NPZ."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        entries = []
        arrays: dict[str, np.ndarray] = {}
        for index, (semantic_id, anchor) in enumerate(sorted(self._anchors.items())):
            key = f"template_{index}"
            arrays[key] = anchor.template
            entries.append(
                {
                    "semantic_id": semantic_id,
                    "template_key": key,
                    "last_bounds": [
                        anchor.last_bounds.x,
                        anchor.last_bounds.y,
                        anchor.last_bounds.width,
                        anchor.last_bounds.height,
                    ],
                    "action_offset": [
                        anchor.action_offset_x,
                        anchor.action_offset_y,
                    ],
                    "mask_action_interior": anchor.mask_action_interior,
                    "require_semantic_context": anchor.require_semantic_context,
                    "observations": anchor.observations,
                    "version": anchor.version,
                    "confidence": anchor.confidence,
                    "source": anchor.source,
                    "updated_at": anchor.updated_at,
                }
            )
        manifest = {
            "format_version": self.FORMAT_VERSION,
            "anchors": entries,
            "versions": self._versions,
            "invalidations": self._invalidation_reasons,
        }
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w+b",
                prefix=f".{destination.name}.",
                suffix=".tmp",
                dir=destination.parent,
                delete=False,
            ) as stream:
                temporary_path = Path(stream.name)
                np.savez_compressed(
                    stream,
                    manifest=np.asarray(json.dumps(manifest)),
                    **arrays,
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, destination)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
        return destination

    @classmethod
    def load(cls, config: AgentConfig, path: str | Path) -> "AnchorCache":
        """Restore previously serialized state after validating its structure."""
        source = Path(path)
        cache = cls(config)
        with np.load(source, allow_pickle=False) as payload:
            manifest = json.loads(str(payload["manifest"].item()))
            format_version = int(manifest.get("format_version", 1))
            if format_version not in {1, 2, cls.FORMAT_VERSION}:
                raise ValueError("unsupported anchor-cache format version")
            for entry in manifest.get("anchors", []):
                bounds = Rect(*(int(value) for value in entry["last_bounds"]))
                semantic_id = str(entry["semantic_id"])
                default_offset = [config.template_padding, config.template_padding]
                raw_offset = entry.get("action_offset", default_offset)
                anchor = Anchor(
                    semantic_id=semantic_id,
                    template=np.asarray(payload[entry["template_key"]]).copy(),
                    last_bounds=bounds,
                    action_offset_x=int(raw_offset[0]),
                    action_offset_y=int(raw_offset[1]),
                    mask_action_interior=bool(
                        entry.get("mask_action_interior", False)
                    ),
                    require_semantic_context=bool(
                        entry.get("require_semantic_context", False)
                    ),
                    observations=int(entry["observations"]),
                    version=int(entry["version"]),
                    confidence=float(entry["confidence"]),
                    source=str(entry["source"]),
                    updated_at=float(entry["updated_at"]),
                )
                cache._anchors[semantic_id] = anchor
            cache._versions = {
                str(key): int(value)
                for key, value in manifest.get("versions", {}).items()
            }
            cache._invalidation_reasons = {
                str(key): str(value)
                for key, value in manifest.get("invalidations", {}).items()
            }
        return cache

    def locate(
        self,
        semantic_id: str,
        screenshot: np.ndarray,
    ) -> AnchorMatch:
        """Search near the prior position and score the best visual template match."""
        anchor = self._anchors.get(semantic_id)
        if anchor is None:
            return AnchorMatch(semantic_id, None, 0.0, "cache-miss")
        template = anchor.template
        height, width = screenshot.shape[:2]
        radius = self.config.template_search_radius
        expected = anchor.last_bounds
        expected_template = Rect(
            expected.x - anchor.action_offset_x,
            expected.y - anchor.action_offset_y,
            template.shape[1],
            template.shape[0],
        ).clamp(width, height)
        # Most enterprise layouts remain stable between repeated runs. Check
        # the last verified location in O(template size) before paying for a
        # regional search. A low score still receives a bounded visual search;
        # a larger relocation is deliberately left to System 2 re-anchoring.
        direct = self._crop(screenshot, expected_template, 0)
        comparison_mask = self._comparison_mask(anchor)
        direct_score = self._similarity(
            direct,
            template,
            mask=comparison_mask,
        )
        if direct_score >= self.config.anchor_direct_match_threshold:
            return AnchorMatch(
                semantic_id,
                expected,
                direct_score,
                "cached-template-direct",
            )
        search = Rect(
            expected_template.x - radius,
            expected_template.y - radius,
            expected_template.width + 2 * radius,
            expected_template.height + 2 * radius,
        ).clamp(width, height)
        region = screenshot[search.y : search.y + search.height, search.x : search.x + search.width]
        score, offset = self._match(
            region,
            template,
            mask=comparison_mask,
        )
        if offset is None:
            return AnchorMatch(semantic_id, None, 0.0, "template-too-large")
        x, y = offset
        bounds = Rect(
            search.x + x + anchor.action_offset_x,
            search.y + y + anchor.action_offset_y,
            expected.width,
            expected.height,
        ).clamp(width, height)
        return AnchorMatch(semantic_id, bounds, score, "cached-template")

    @staticmethod
    def _crop(image: np.ndarray, bounds: Rect, padding: int) -> np.ndarray:
        crop, _rect = AnchorCache._crop_with_bounds(image, bounds, padding)
        return crop

    @staticmethod
    def _crop_with_bounds(
        image: np.ndarray,
        bounds: Rect,
        padding: int,
    ) -> tuple[np.ndarray, Rect]:
        """Crop an image and return the exact clamped rectangle used."""
        height, width = image.shape[:2]
        rect = Rect(
            bounds.x - padding,
            bounds.y - padding,
            bounds.width + 2 * padding,
            bounds.height + 2 * padding,
        ).clamp(width, height)
        return (
            image[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width],
            rect,
        )

    @staticmethod
    def _gray(image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            return image.mean(axis=2, dtype=np.float32)
        return image.astype(np.float32, copy=False)

    @staticmethod
    def _comparison_mask(anchor: Anchor) -> np.ndarray | None:
        """Suppress transient pixels such as carets and hover highlights during template comparison."""
        if not anchor.mask_action_interior:
            return None
        height, width = anchor.template.shape[:2]
        mask = np.ones((height, width), dtype=bool)
        # TYPE controls are visually interchangeable in screenshot-only forms.
        # In that mode mask the *whole* actionable control, including its
        # common border, so the match is earned by semantic context (label,
        # column header, row/container layout). A field-only crop then has no
        # discriminating pixels and safely escalates. Hybrid DOM/UIA runs keep
        # the border because their independent structural identity already
        # disambiguates the control and the border improves match stability.
        inset = 0 if anchor.require_semantic_context else 2
        left = max(0, anchor.action_offset_x + inset)
        top = max(0, anchor.action_offset_y + inset)
        right = min(
            width,
            anchor.action_offset_x + anchor.last_bounds.width - inset,
        )
        bottom = min(
            height,
            anchor.action_offset_y + anchor.last_bounds.height - inset,
        )
        if right > left and bottom > top:
            mask[top:bottom, left:right] = False
        return mask

    @classmethod
    def _similarity(
        cls,
        candidate: np.ndarray,
        template: np.ndarray,
        *,
        mask: np.ndarray | None = None,
    ) -> float:
        """Compare template and candidate pixels after transient masking."""
        if candidate.shape != template.shape or candidate.size == 0:
            return 0.0
        candidate_f = cls._gray(candidate).astype(np.float64, copy=False)
        template_f = cls._gray(template).astype(np.float64, copy=False)
        if mask is not None:
            if mask.shape != candidate_f.shape or not np.any(mask):
                return 0.0
            candidate_f = candidate_f[mask]
            template_f = template_f[mask]
        candidate_f = candidate_f - candidate_f.mean()
        template_f = template_f - template_f.mean()
        denominator = float(np.linalg.norm(candidate_f) * np.linalg.norm(template_f))
        if denominator < 1e-9:
            return 0.0
        correlation = float(np.sum(candidate_f * template_f) / denominator)
        return max(0.0, min(1.0, (correlation + 1.0) / 2.0))

    @classmethod
    def _match(
        cls,
        region: np.ndarray,
        template: np.ndarray,
        *,
        mask: np.ndarray | None = None,
    ) -> tuple[float, tuple[int, int] | None]:
        """Vectorized zero-normalized cross-correlation over a search region."""
        region = cls._gray(region).astype(np.float64, copy=False)
        template = cls._gray(template).astype(np.float64, copy=False)
        rh, rw = region.shape
        th, tw = template.shape
        if th > rh or tw > rw:
            return 0.0, None
        if mask is not None:
            if mask.shape != template.shape or not np.any(mask):
                return 0.0, None
            mask_f = mask.astype(np.float64)
            count = float(mask_f.sum())
            template_mean = float((template * mask_f).sum() / count)
            template_f = (template - template_mean) * mask_f
        else:
            mask_f = None
            count = float(th * tw)
            template_f = template - template.mean()
        template_norm = float(np.linalg.norm(template_f))
        if template_norm < 1e-6:
            return 0.0, None

        # FFT convolution calculates every numerator together. Integral images
        # calculate every patch variance together, avoiding thousands of
        # Python-level crop/mean/norm operations.
        shape = (rh + th - 1, rw + tw - 1)
        correlation = np.fft.irfft2(
            np.fft.rfft2(region, shape)
            * np.fft.rfft2(np.flip(template_f, axis=(0, 1)), shape),
            shape,
        )
        numerator = correlation[th - 1 : rh, tw - 1 : rw]

        if mask_f is None:
            integral = np.pad(region.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            squared = region * region
            integral_squared = np.pad(
                squared.cumsum(0).cumsum(1),
                ((1, 0), (1, 0)),
            )

            def window_sum(table: np.ndarray) -> np.ndarray:
                """Evaluate all template-sized sums from an integral image."""
                return (
                    table[th:, tw:]
                    - table[:-th, tw:]
                    - table[th:, :-tw]
                    + table[:-th, :-tw]
                )

            sums = window_sum(integral)
            sum_squares = window_sum(integral_squared)
        else:
            mask_fft = np.fft.rfft2(np.flip(mask_f, axis=(0, 1)), shape)
            sums_full = np.fft.irfft2(
                np.fft.rfft2(region, shape) * mask_fft,
                shape,
            )
            squared_sums_full = np.fft.irfft2(
                np.fft.rfft2(region * region, shape) * mask_fft,
                shape,
            )
            sums = sums_full[th - 1 : rh, tw - 1 : rw]
            sum_squares = squared_sums_full[th - 1 : rh, tw - 1 : rw]
        variance_sum = np.maximum(sum_squares - (sums * sums / count), 0.0)
        denominator = np.sqrt(variance_sum) * template_norm
        scores = np.full_like(numerator, -1.0, dtype=np.float64)
        np.divide(numerator, denominator, out=scores, where=denominator > 1e-9)
        best_flat = int(np.argmax(scores))
        best_y, best_x = np.unravel_index(best_flat, scores.shape)
        best_score = float(scores[best_y, best_x])
        return (
            max(0.0, min(1.0, (best_score + 1.0) / 2.0)),
            (int(best_x), int(best_y)),
        )


@dataclass(frozen=True)
class HybridPerception:
    """Fuse semantic graph grounding with cached visual-anchor evidence."""
    transducer: DOMTransducer
    anchors: AnchorCache
    config: AgentConfig
    integrator: HybridAffordanceIntegrator = field(
        default_factory=HybridAffordanceIntegrator
    )

    def resolve(
        self,
        observation: Observation,
        target: str,
        *,
        observed_target: str | None = None,
        semantic_confidence: float = 1.0,
        semantic_bounds: Rect | None = None,
        semantic_perception_confidence: float = 1.0,
        semantic_role: str = "control",
    ) -> FusedTarget:
        """Ground a stable semantic target in the current observation.

        ``target`` remains the cache key used by the planner.  A separate
        ``observed_target`` lets the structural branch match a label that has
        drifted (for example, Vendor -> Supplier organisation) without
        teaching the visual cache a new task-level identity.
        """
        integration = self.integrator.integrate(observation)
        pam = self.transducer.transduce_affordances(
            integration.affordances,
            observed_target or target,
        )
        structural = pam[0] if pam else None
        if semantic_bounds is not None:
            graph_structural = Affordance(
                semantic_id=target,
                role=semantic_role,
                name=observed_target or target,
                bounds=semantic_bounds,
                enabled=True,
                source_id="semantic-scene-graph",
                structural_confidence=(
                    semantic_confidence * semantic_perception_confidence
                ),
                perception_sources=("semantic-scene-graph",),
            )
            if (
                structural is None
                or graph_structural.structural_confidence
                >= structural.structural_confidence
            ):
                structural = graph_structural
        structural_confidence = structural.structural_confidence if structural else 0.0
        structural_is_meaningful = bool(
            structural
            and (
                structural.source_id == "semantic-scene-graph"
                or structural.structural_confidence
                >= self.config.min_structural_fusion_confidence
                or structural.uncertain
                or structural.conflicts
            )
        )
        visual = self.anchors.locate(
            target,
            observation.screenshot,
        )
        visual_confidence = visual.confidence

        if structural_is_meaningful and structural and visual.bounds:
            distance = np.linalg.norm(np.array(structural.bounds.center) - np.array(visual.bounds.center))
            scale = max(structural.bounds.width, structural.bounds.height, 1)
            # A semantic hierarchy node may represent the complete labelled
            # field group while its cached anchor represents only the input
            # rectangle.  Containment is corroboration, not spatial drift.
            # Apply the distance veto only when the rectangles genuinely
            # point to different regions.
            left = max(structural.bounds.x, visual.bounds.x)
            top = max(structural.bounds.y, visual.bounds.y)
            right = min(
                structural.bounds.x + structural.bounds.width,
                visual.bounds.x + visual.bounds.width,
            )
            bottom = min(
                structural.bounds.y + structural.bounds.height,
                visual.bounds.y + visual.bounds.height,
            )
            intersection = max(0, right - left) * max(0, bottom - top)
            smaller_area = min(
                structural.bounds.width * structural.bounds.height,
                visual.bounds.width * visual.bounds.height,
            )
            overlap_of_smaller = intersection / max(1, smaller_area)
            agreement = (
                1.0
                if overlap_of_smaller >= 0.75
                else float(np.exp(-distance / scale))
            )
            weighted_confidence = (
                self.config.structural_weight * structural_confidence
                + self.config.visual_weight * visual_confidence
            )
            # Corroborating evidence must not make a verified anchor less
            # trustworthy merely because OCR relation confidence is
            # numerically conservative. Spatial disagreement still applies
            # as a multiplicative veto, while a stronger structural modality
            # can improve a weaker visual match.
            confidence = max(
                visual_confidence,
                weighted_confidence,
            ) * agreement
            bounds = visual.bounds if visual_confidence >= structural_confidence else structural.bounds
            reason = "visual-structural-fusion"
        elif visual.bounds:
            # A verified cached anchor is the complete System-1 signal, not a
            # partially weighted multimodal vote. It must be able to cross τ
            # when DOM/UIA is absent or the only competing OCR/UI candidate is
            # too weak to carry semantic meaning. Strong disagreement still
            # takes the fusion branch above and therefore forces escalation.
            confidence = visual_confidence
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
            perception_sources=(
                structural.perception_sources if structural is not None else ()
            ),
            uncertain=structural.uncertain if structural is not None else False,
            conflicts=structural.conflicts if structural is not None else (),
        )

    def reanchor(
        self,
        target: str,
        observation: Observation,
        bounds: Rect,
        *,
        confidence: float = 1.0,
        source: str = "verified-action",
        replace: bool = False,
        context_bounds: Rect | None = None,
        mask_action_interior: bool | None = None,
        require_semantic_context: bool | None = None,
    ) -> Anchor | None:
        """Commit a supervisor repair as a new anchor only after monitored success."""
        return self.anchors.learn(
            target,
            observation.screenshot,
            bounds,
            confidence=confidence,
            source=source,
            replace=replace,
            context_bounds=context_bounds,
            mask_action_interior=mask_action_interior,
            require_semantic_context=require_semantic_context,
        )
