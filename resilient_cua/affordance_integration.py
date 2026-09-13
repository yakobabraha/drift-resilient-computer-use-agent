"""Hybrid Affordance Integration pattern from the reference architecture.

Independent sensors produce flat percepts.  The integrator aligns them in a
shared coordinate system, resolves semantic conflicts, and emits a normalized,
uncertainty-aware affordance interface for both reflex and structural loops.
"""

from __future__ import annotations

import ast
import csv
import importlib.util
import io
import json
import math
import shutil
import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Mapping, Protocol, Sequence

import numpy as np
from PIL import Image

from .models import DOMNode, Observation, Rect


def _normalise(text: str) -> str:
    return " ".join("".join(character if character.isalnum() else " " for character in text.casefold()).split())


def _area(rect: Rect) -> int:
    return max(0, rect.width) * max(0, rect.height)


def _intersection(first: Rect, second: Rect) -> int:
    left = max(first.x, second.x)
    top = max(first.y, second.y)
    right = min(first.x + first.width, second.x + second.width)
    bottom = min(first.y + first.height, second.y + second.height)
    return max(0, right - left) * max(0, bottom - top)


def _geometric_score(first: Rect, second: Rect) -> float:
    overlap = _intersection(first, second)
    if overlap == 0:
        return 0.0
    first_area = max(1, _area(first))
    second_area = max(1, _area(second))
    union = first_area + second_area - overlap
    iou = overlap / max(1, union)
    containment = overlap / min(first_area, second_area)
    size_similarity = min(first_area, second_area) / max(first_area, second_area)
    return max(iou, containment * (0.65 + 0.35 * size_similarity))


class PerceptModality(str, Enum):
    VISUAL = "visual"
    TEXT = "text"
    STRUCTURAL = "structural"


@dataclass(frozen=True)
class Percept:
    percept_id: str
    modality: PerceptModality
    bounds: Rect
    confidence: float
    source: str
    role: str = ""
    text: str = ""
    enabled: bool = True
    source_id: str | None = None
    parent_id: str | None = None
    attributes: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.percept_id:
            raise ValueError("percept_id must not be empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("percept confidence must be in [0, 1]")
        object.__setattr__(self, "attributes", dict(self.attributes))


class PerceptionSensor(Protocol):
    name: str
    modality: PerceptModality

    def detect(self, observation: Observation) -> tuple[Percept, ...]: ...


class SensorUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class SensorFailure:
    sensor: str
    error: str


@dataclass(frozen=True)
class IntegratedAffordance:
    affordance_id: str
    role: str
    name: str
    bounds: Rect
    enabled: bool
    confidence: float
    sources: tuple[str, ...]
    source_ids: tuple[str, ...]
    uncertain: bool
    conflicts: tuple[str, ...]
    parent_id: str | None = None
    attributes: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "attributes", dict(self.attributes))

    def to_dom_node(self) -> DOMNode:
        attributes = dict(self.attributes)
        attributes.update(
            {
                "perception-confidence": f"{self.confidence:.6f}",
                "perception-sources": ",".join(self.sources),
                "perception-uncertain": str(self.uncertain).lower(),
                "perception-conflicts": ",".join(self.conflicts),
            }
        )
        tag = attributes.pop("perception-tag", self.role or "region")
        return DOMNode(
            node_id=self.affordance_id,
            tag=tag,
            role=self.role or "generic",
            name=self.name,
            bounds=self.bounds,
            visible=True,
            enabled=self.enabled,
            attributes=attributes,
            parent_id=self.parent_id,
        )


@dataclass(frozen=True)
class AffordanceIntegrationResult:
    affordances: tuple[IntegratedAffordance, ...]
    percepts: tuple[Percept, ...]
    failures: tuple[SensorFailure, ...] = ()

    @property
    def nodes(self) -> tuple[DOMNode, ...]:
        return tuple(affordance.to_dom_node() for affordance in self.affordances)


class StructuralPerceptionSensor:
    """Adapter for DOM or UIA observations; optional, not authoritative."""

    name = "dom-uia"
    modality = PerceptModality.STRUCTURAL

    def detect(self, observation: Observation) -> tuple[Percept, ...]:
        return tuple(
            Percept(
                percept_id=f"structural:{node.node_id}",
                modality=self.modality,
                bounds=node.bounds,
                confidence=0.98 if node.enabled else 0.9,
                source=self.name,
                role=node.role,
                text=node.name,
                enabled=node.enabled,
                source_id=node.node_id,
                parent_id=node.parent_id,
                attributes={
                    **dict(node.attributes),
                    "perception-tag": node.tag,
                },
            )
            for node in observation.dom
            if node.visible and node.bounds.width > 0 and node.bounds.height > 0
        )


class EdgeBasedUIObjectDetector:
    """Dependency-free pixel detector for rectangular GUI object boundaries.

    This is deliberately a replaceable local sensor rather than a claim of
    model-level UI understanding.  It detects closed edge components from the
    screenshot only, producing geometry that must be verified by another
    modality before an unmatched object becomes an actionable affordance.
    """

    name = "edge-ui-detector"
    modality = PerceptModality.VISUAL

    def __init__(
        self,
        *,
        max_dimension: int = 640,
        min_width: int = 14,
        min_height: int = 10,
        min_gradient: float = 18.0,
        max_components: int = 256,
    ) -> None:
        self.max_dimension = max_dimension
        self.min_width = min_width
        self.min_height = min_height
        self.min_gradient = min_gradient
        self.max_components = max_components

    @staticmethod
    def _components(mask: np.ndarray) -> list[tuple[int, int, int, int, int]]:
        height, width = mask.shape
        visited = np.zeros_like(mask, dtype=bool)
        components: list[tuple[int, int, int, int, int]] = []
        for start_y, start_x in np.argwhere(mask):
            if visited[start_y, start_x]:
                continue
            pending = deque([(int(start_y), int(start_x))])
            visited[start_y, start_x] = True
            left = right = int(start_x)
            top = bottom = int(start_y)
            count = 0
            while pending:
                y, x = pending.popleft()
                count += 1
                left, right = min(left, x), max(right, x)
                top, bottom = min(top, y), max(bottom, y)
                for next_y in range(max(0, y - 1), min(height, y + 2)):
                    for next_x in range(max(0, x - 1), min(width, x + 2)):
                        if mask[next_y, next_x] and not visited[next_y, next_x]:
                            visited[next_y, next_x] = True
                            pending.append((next_y, next_x))
            components.append((left, top, right + 1, bottom + 1, count))
        return components

    @staticmethod
    def _runs(row: np.ndarray, minimum: int) -> list[tuple[int, int]]:
        """Return end-exclusive runs of true pixels in a one-dimensional mask."""

        padded = np.pad(row.astype(np.int8), (1, 1))
        transitions = np.diff(padded)
        starts = np.flatnonzero(transitions == 1)
        ends = np.flatnonzero(transitions == -1)
        return [
            (int(start), int(end))
            for start, end in zip(starts, ends)
            if end - start >= minimum
        ]

    def _thin_frame_candidates(self, gray: np.ndarray) -> list[tuple[Rect, float, str]]:
        """Find one-pixel input borders before screenshot down-sampling.

        Access and other native desktop toolkits often draw a textbox as four
        thin grey lines.  Component detection on a reduced screenshot can skip
        those lines entirely, so this pass pairs long parallel horizontal edges
        and verifies that vertical side edges connect them.  It is pixel-only:
        accessibility rectangles are not used as proposals.
        """

        height, width = gray.shape
        vertical_gradient = np.zeros_like(gray)
        horizontal_gradient = np.zeros_like(gray)
        vertical_gradient[1:, :] = np.abs(np.diff(gray, axis=0))
        horizontal_gradient[:, 1:] = np.abs(np.diff(gray, axis=1))
        threshold = self.min_gradient
        minimum_line = max(self.min_width, 24)
        lines_by_row: dict[int, list[tuple[int, int]]] = {}
        for y in range(height):
            runs = self._runs(vertical_gradient[y] >= threshold, minimum_line)
            if runs:
                lines_by_row[y] = runs

        candidates: list[tuple[Rect, float, str]] = []
        for top, top_lines in lines_by_row.items():
            for bottom in range(top + self.min_height, min(height, top + 79)):
                bottom_lines = lines_by_row.get(bottom, ())
                if not bottom_lines:
                    continue
                for left, right in top_lines:
                    frame_width = right - left
                    if frame_width / max(1, bottom - top) < 2.0:
                        continue
                    for other_left, other_right in bottom_lines:
                        overlap = max(0, min(right, other_right) - max(left, other_left))
                        if overlap / max(1, min(frame_width, other_right - other_left)) < 0.85:
                            continue
                        if abs(left - other_left) > 4 or abs(right - other_right) > 4:
                            continue
                        common_left = max(0, min(left, other_left) - 2)
                        common_right = min(width, max(right, other_right) + 2)
                        side_rows = horizontal_gradient[top : bottom + 1]
                        left_band = side_rows[:, common_left : min(width, common_left + 5)]
                        right_start = max(0, common_right - 5)
                        right_band = side_rows[:, right_start:common_right]
                        left_density = float(np.max(left_band, axis=1).mean() / 255.0)
                        right_density = float(np.max(right_band, axis=1).mean() / 255.0)
                        if min(left_density, right_density) < 0.18:
                            continue
                        side_strength = min(1.0, min(left_density, right_density) * 2.5)
                        confidence = 0.78 + 0.14 * side_strength
                        candidates.append(
                            (
                                Rect(
                                    min(left, other_left),
                                    top,
                                    max(right, other_right) - min(left, other_left),
                                    bottom - top + 1,
                                ),
                                confidence,
                                "input-frame",
                            )
                        )
        return candidates

    def detect(self, observation: Observation) -> tuple[Percept, ...]:
        screenshot = observation.screenshot
        if screenshot.size == 0:
            return ()
        gray = screenshot.astype(np.float32)
        if gray.ndim == 3:
            gray = gray.mean(axis=2)
        height, width = gray.shape
        scale = max(1, math.ceil(max(height, width) / self.max_dimension))
        reduced = gray[::scale, ::scale]

        horizontal = np.zeros_like(reduced)
        vertical = np.zeros_like(reduced)
        horizontal[:, 1:] = np.abs(np.diff(reduced, axis=1))
        vertical[1:, :] = np.abs(np.diff(reduced, axis=0))
        gradients = np.maximum(horizontal, vertical)
        nonzero = gradients[gradients > 0]
        if nonzero.size == 0:
            return ()
        threshold = max(self.min_gradient, float(np.percentile(nonzero, 70)))
        edge_mask = gradients >= threshold

        candidates: list[tuple[Rect, float, str]] = self._thin_frame_candidates(gray)
        screen_area = max(1, height * width)
        for left, top, right, bottom, edge_count in self._components(edge_mask):
            component_width = (right - left) * scale
            component_height = (bottom - top) * scale
            if component_width < self.min_width or component_height < self.min_height:
                continue
            bounds = Rect(
                left * scale,
                top * scale,
                min(width - left * scale, component_width),
                min(height - top * scale, component_height),
            )
            area = _area(bounds)
            if area <= 0 or area > screen_area * 0.85:
                continue
            perimeter = max(1, 2 * ((right - left) + (bottom - top)))
            closure = min(1.0, edge_count / perimeter)
            if closure < 0.28:
                continue
            confidence = min(0.92, 0.5 + 0.42 * closure)
            component = edge_mask[top:bottom, left:right]
            border = np.zeros_like(component, dtype=bool)
            border[: min(2, component.shape[0]), :] = True
            border[max(0, component.shape[0] - 2) :, :] = True
            border[:, : min(2, component.shape[1])] = True
            border[:, max(0, component.shape[1] - 2) :] = True
            border_density = float(component[border].mean()) if border.any() else 0.0
            interior = component[2:-2, 2:-2]
            interior_density = float(interior.mean()) if interior.size else 1.0
            aspect_ratio = component_width / max(1, component_height)
            input_frame = (
                18 <= component_height <= 78
                and aspect_ratio >= 2.0
                and border_density >= 0.18
                and interior_density <= 0.18
            )
            role = "input-frame" if input_frame else "control"
            if input_frame:
                confidence = min(0.94, confidence + 0.04)
            candidates.append((bounds, confidence, role))

        # Prefer compact, high-confidence rectangles and suppress near-duplicates.
        selected: list[tuple[Rect, float, str]] = []
        for bounds, confidence, role in sorted(
            candidates,
            key=lambda item: (
                item[2] != "input-frame",
                -item[1],
                _area(item[0]),
                item[0].y,
                item[0].x,
            ),
        ):
            if any(
                _geometric_score(bounds, existing) >= 0.92
                for existing, _confidence, _role in selected
            ):
                continue
            selected.append((bounds, confidence, role))
            if len(selected) >= self.max_components:
                break

        return tuple(
            Percept(
                percept_id=f"visual:{index}",
                modality=self.modality,
                bounds=bounds,
                confidence=confidence,
                source=self.name,
                role=role,
            )
            for index, (bounds, confidence, role) in enumerate(
                sorted(selected, key=lambda item: (item[0].y, item[0].x))
            )
        )


class OmniParserUIObjectDetector:
    """Optional learned UI-object detector backed by an OmniParser service.

    The service is invoked with its internal OCR disabled so this sensor stays
    independent from the OCR stream required by Hybrid Affordance Integration.
    It emits only screenshot-derived geometry and coarse widget roles. The
    arbiter must still fuse these proposals with OCR or structural evidence
    before they become trusted affordances.
    """

    name = "omniparser-ui-detector"
    modality = PerceptModality.VISUAL

    _ROLE_ALIASES = {
        "button": "button",
        "checkbox": "checkbox",
        "combo box": "combobox",
        "combobox": "combobox",
        "dropdown": "combobox",
        "input": "textbox",
        "input field": "textbox",
        "radio": "radio",
        "slider": "slider",
        "text box": "textbox",
        "textbox": "textbox",
        "toggle": "switch",
    }

    def __init__(
        self,
        endpoint: str,
        *,
        client: object | None = None,
        box_threshold: float = 0.05,
        iou_threshold: float = 0.1,
        image_size: int = 640,
    ) -> None:
        if not endpoint.strip() and client is None:
            raise ValueError("OmniParser endpoint must not be empty")
        self.endpoint = endpoint.strip()
        self._client = client
        self.box_threshold = box_threshold
        self.iou_threshold = iou_threshold
        self.image_size = image_size

    @property
    def available(self) -> bool:
        return self._client is not None or importlib.util.find_spec("gradio_client") is not None

    @classmethod
    def _records(cls, payload: object) -> tuple[Mapping[str, object], ...]:
        if (
            isinstance(payload, (tuple, list))
            and len(payload) >= 2
            and isinstance(payload[1], str)
        ):
            payload = payload[1]
        if isinstance(payload, list) and all(isinstance(item, Mapping) for item in payload):
            return tuple(payload)
        if not isinstance(payload, str):
            return ()
        try:
            decoded = json.loads(payload)
            if isinstance(decoded, list):
                return tuple(item for item in decoded if isinstance(item, Mapping))
            if isinstance(decoded, Mapping):
                return (decoded,)
        except json.JSONDecodeError:
            pass
        records: list[Mapping[str, object]] = []
        for line in payload.splitlines():
            if "{" not in line or "}" not in line:
                continue
            candidate = line[line.index("{") : line.rindex("}") + 1]
            try:
                item = json.loads(candidate)
            except json.JSONDecodeError:
                try:
                    item = ast.literal_eval(candidate)
                except (SyntaxError, ValueError):
                    continue
            if isinstance(item, Mapping):
                records.append(item)
        return tuple(records)

    @classmethod
    def parse_result(
        cls,
        payload: object,
        *,
        width: int,
        height: int,
    ) -> tuple[Percept, ...]:
        percepts: list[Percept] = []
        for index, item in enumerate(cls._records(payload)):
            if item.get("interactivity") is False:
                continue
            raw_box = item.get("bbox")
            if not isinstance(raw_box, (list, tuple)) or len(raw_box) < 4:
                continue
            try:
                left, top, right, bottom = (float(value) for value in raw_box[:4])
            except (TypeError, ValueError):
                continue
            if max(abs(left), abs(top), abs(right), abs(bottom)) <= 1.5:
                left, right = left * width, right * width
                top, bottom = top * height, bottom * height
            bounds = Rect(
                int(round(min(left, right))),
                int(round(min(top, bottom))),
                max(1, int(round(abs(right - left)))),
                max(1, int(round(abs(bottom - top)))),
            ).clamp(width, height)
            if bounds.width <= 0 or bounds.height <= 0:
                continue
            raw_type = _normalise(str(item.get("type", "")))
            role = cls._ROLE_ALIASES.get(raw_type, "control")
            try:
                confidence = float(item.get("confidence", item.get("score", 0.75)))
            except (TypeError, ValueError):
                confidence = 0.75
            percepts.append(
                Percept(
                    percept_id=f"omniparser:{index}",
                    modality=cls.modality,
                    bounds=bounds,
                    confidence=max(0.0, min(1.0, confidence)),
                    source=cls.name,
                    role=role,
                    attributes={"model-type": str(item.get("type", ""))},
                )
            )
        return tuple(percepts)

    def _get_client(self) -> object:
        if self._client is not None:
            return self._client
        try:
            from gradio_client import Client
        except ImportError as error:
            raise SensorUnavailable(
                "OmniParser detection requires: pip install -e .[omniparser]"
            ) from error
        self._client = Client(self.endpoint)
        return self._client

    def detect(self, observation: Observation) -> tuple[Percept, ...]:
        if not self.available:
            raise SensorUnavailable(
                "OmniParser detection requires: pip install -e .[omniparser]"
            )
        try:
            from gradio_client import handle_file
        except ImportError as error:
            raise SensorUnavailable(
                "OmniParser detection requires: pip install -e .[omniparser]"
            ) from error
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as stream:
                temporary_path = Path(stream.name)
                Image.fromarray(observation.screenshot.astype("uint8")).convert("RGB").save(
                    stream, format="PNG"
                )
            result = self._get_client().predict(
                image_input=handle_file(str(temporary_path)),
                box_threshold=self.box_threshold,
                iou_threshold=self.iou_threshold,
                # OCR is deliberately a different parallel sensor.
                use_paddleocr=False,
                imgsz=self.image_size,
                api_name="/process",
            )
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        height, width = observation.screenshot.shape[:2]
        return self.parse_result(result, width=width, height=height)


class TesseractOCRSensor:
    """Real OCR adapter using Tesseract's word-level TSV output."""

    name = "tesseract-ocr"
    modality = PerceptModality.TEXT

    def __init__(
        self,
        executable: str | None = None,
        *,
        page_segmentation: int = 11,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.executable = executable or shutil.which("tesseract")
        self.page_segmentation = page_segmentation
        self.timeout_seconds = timeout_seconds

    @property
    def available(self) -> bool:
        return bool(self.executable)

    @classmethod
    def parse_tsv(cls, payload: str) -> tuple[Percept, ...]:
        percepts: list[Percept] = []
        for index, row in enumerate(csv.DictReader(io.StringIO(payload), delimiter="\t")):
            text = (row.get("text") or "").strip()
            try:
                confidence = float(row.get("conf", "-1"))
                left = int(row.get("left", "0"))
                top = int(row.get("top", "0"))
                width = int(row.get("width", "0"))
                height = int(row.get("height", "0"))
            except (TypeError, ValueError):
                continue
            if not text or confidence < 0 or width <= 0 or height <= 0:
                continue
            percepts.append(
                Percept(
                    percept_id=f"ocr:{index}",
                    modality=PerceptModality.TEXT,
                    bounds=Rect(left, top, width, height),
                    confidence=max(0.0, min(1.0, confidence / 100.0)),
                    source=cls.name,
                    role="text",
                    text=text,
                )
            )
        return tuple(percepts)

    def detect(self, observation: Observation) -> tuple[Percept, ...]:
        if not self.executable:
            raise SensorUnavailable(
                "Tesseract executable was not found; install Tesseract or inject another OCR sensor"
            )
        buffer = io.BytesIO()
        Image.fromarray(observation.screenshot.astype("uint8")).convert("RGB").save(
            buffer, format="PNG"
        )
        completed = subprocess.run(
            [
                self.executable,
                "stdin",
                "stdout",
                "--psm",
                str(self.page_segmentation),
                "tsv",
            ],
            input=buffer.getvalue(),
            capture_output=True,
            check=False,
            timeout=self.timeout_seconds,
        )
        if completed.returncode != 0:
            error = completed.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Tesseract failed: {error}")
        return self.parse_tsv(completed.stdout.decode("utf-8", errors="replace"))


class RapidOCRSensor:
    """Local neural OCR sensor using RapidOCR's bundled ONNX models.

    Unlike UIA names, its text and boxes come only from screenshot pixels. This
    makes it an independent evidence stream for detecting structural/OCR
    disagreement as required by the paper's perceptual arbiter.
    """

    name = "rapidocr"
    modality = PerceptModality.TEXT

    def __init__(
        self,
        *,
        engine: object | None = None,
        minimum_confidence: float = 0.5,
    ) -> None:
        if not 0.0 <= minimum_confidence <= 1.0:
            raise ValueError("minimum_confidence must be in [0, 1]")
        self._engine = engine
        self.minimum_confidence = minimum_confidence

    @property
    def available(self) -> bool:
        return self._engine is not None or (
            importlib.util.find_spec("rapidocr") is not None
            and importlib.util.find_spec("onnxruntime") is not None
        )

    def _get_engine(self) -> object:
        if self._engine is not None:
            return self._engine
        try:
            from rapidocr import RapidOCR
        except ImportError as error:
            raise SensorUnavailable(
                "RapidOCR requires: pip install -e .[perception]"
            ) from error
        self._engine = RapidOCR()
        return self._engine

    @classmethod
    def parse_result(
        cls,
        result: object,
        *,
        width: int,
        height: int,
        minimum_confidence: float = 0.5,
    ) -> tuple[Percept, ...]:
        boxes = getattr(result, "boxes", None)
        texts = getattr(result, "txts", None)
        scores = getattr(result, "scores", None)
        if boxes is None or texts is None or scores is None:
            return ()
        percepts: list[Percept] = []
        for index, (box, text, raw_confidence) in enumerate(zip(boxes, texts, scores)):
            text = str(text).strip()
            try:
                points = np.asarray(box, dtype=np.float32).reshape(-1, 2)
                confidence = float(raw_confidence)
            except (TypeError, ValueError):
                continue
            if not text or confidence < minimum_confidence or points.size == 0:
                continue
            left = int(math.floor(float(points[:, 0].min())))
            top = int(math.floor(float(points[:, 1].min())))
            right = int(math.ceil(float(points[:, 0].max())))
            bottom = int(math.ceil(float(points[:, 1].max())))
            bounds = Rect(left, top, max(1, right - left), max(1, bottom - top)).clamp(
                width, height
            )
            if bounds.width <= 0 or bounds.height <= 0:
                continue
            percepts.append(
                Percept(
                    percept_id=f"rapidocr:{index}",
                    modality=cls.modality,
                    bounds=bounds,
                    confidence=max(0.0, min(1.0, confidence)),
                    source=cls.name,
                    role="text",
                    text=text,
                )
            )
        return tuple(percepts)

    def detect(self, observation: Observation) -> tuple[Percept, ...]:
        if not self.available:
            raise SensorUnavailable(
                "RapidOCR requires: pip install -e .[perception]"
            )
        screenshot = observation.screenshot.astype("uint8")
        # RapidOCR follows OpenCV's BGR convention for ndarray input.
        model_input = screenshot[:, :, ::-1] if screenshot.ndim == 3 else screenshot
        result = self._get_engine()(model_input)
        height, width = screenshot.shape[:2]
        return self.parse_result(
            result,
            width=width,
            height=height,
            minimum_confidence=self.minimum_confidence,
        )


def build_hybrid_sensor_suite(
    *,
    structural_only: bool = False,
    ui_detector: str = "edge",
    ocr_backend: str = "rapidocr",
    omniparser_endpoint: str = "",
) -> tuple[PerceptionSensor, ...]:
    """Build independent structural, screenshot-object, and OCR streams."""

    structural = StructuralPerceptionSensor()
    if structural_only:
        return (structural,)

    if ui_detector == "edge":
        visual: PerceptionSensor = EdgeBasedUIObjectDetector()
    elif ui_detector == "omniparser":
        if not omniparser_endpoint.strip():
            raise SensorUnavailable(
                "OmniParser detection requires a non-empty service endpoint"
            )
        candidate = OmniParserUIObjectDetector(omniparser_endpoint)
        if not candidate.available:
            raise SensorUnavailable(
                "OmniParser detection requires: pip install -e .[omniparser]"
            )
        visual = candidate
    else:
        raise ValueError(f"unsupported UI detector: {ui_detector}")

    if ocr_backend == "rapidocr":
        ocr: PerceptionSensor = RapidOCRSensor()
        install_hint = "pip install -e .[perception]"
    elif ocr_backend == "tesseract":
        ocr = TesseractOCRSensor()
        install_hint = "install the Tesseract executable and add it to PATH"
    else:
        raise ValueError(f"unsupported OCR backend: {ocr_backend}")
    if not getattr(ocr, "available", False):
        raise SensorUnavailable(
            f"The requested OCR backend {ocr_backend!r} is unavailable; {install_hint}"
        )
    return (structural, visual, ocr)


class HybridAffordanceIntegrator:
    """Parallel perceptual arbiter with geometric fusion and conflict routing."""

    _GENERIC_ROLES = {
        "",
        "generic",
        "control",
        "input frame",
        "text",
        "unknown",
    }

    def __init__(
        self,
        sensors: Sequence[PerceptionSensor] | None = None,
        *,
        geometric_threshold: float = 0.45,
        conflict_penalty: float = 0.35,
        parallel: bool = True,
        prefer_structural_fast_path: bool = False,
    ) -> None:
        if sensors is None:
            configured: list[PerceptionSensor] = [
                StructuralPerceptionSensor(),
                EdgeBasedUIObjectDetector(),
            ]
            ocr = TesseractOCRSensor()
            if ocr.available:
                configured.append(ocr)
            sensors = configured
        if not sensors:
            raise ValueError("at least one perception sensor is required")
        names = [sensor.name for sensor in sensors]
        if len(names) != len(set(names)):
            raise ValueError("perception sensor names must be unique")
        self.sensors = tuple(sensors)
        self.geometric_threshold = geometric_threshold
        self.conflict_penalty = conflict_penalty
        self.parallel = parallel
        self.prefer_structural_fast_path = prefer_structural_fast_path
        # Runtime scheduling is independent of the static ablation/default.
        # A coordinator may enable it after a successful cache-learning run
        # and disable it again when a visual anchor reports drift.
        self.runtime_structural_fast_path = False
        self._cached_observation: Observation | None = None
        self._cached_result: AffordanceIntegrationResult | None = None

    @property
    def structural_fast_path_active(self) -> bool:
        return bool(
            self.prefer_structural_fast_path
            or self.runtime_structural_fast_path
        )

    def set_runtime_structural_fast_path(self, enabled: bool) -> None:
        """Switch local sensor cost without changing the configured baseline."""
        enabled = bool(enabled)
        if enabled == self.runtime_structural_fast_path:
            return
        self.runtime_structural_fast_path = enabled
        # The same immutable observation may need to be re-analysed with the
        # full sensor ensemble after a cache miss. Do not return a result made
        # under the previous schedule.
        self._cached_observation = None
        self._cached_result = None

    def _sense(
        self,
        observation: Observation,
    ) -> tuple[tuple[Percept, ...], tuple[SensorFailure, ...]]:
        sensors = self.sensors
        if (
            self.structural_fast_path_active
            and (
                observation.metadata.get("backend") == "playwright"
                or observation.metadata.get("structural_fast_path") is True
            )
            and observation.dom
        ):
            structural = tuple(
                sensor
                for sensor in sensors
                if sensor.modality == PerceptModality.STRUCTURAL
            )
            if structural:
                sensors = structural
        detected: dict[str, tuple[Percept, ...]] = {}
        failures: list[SensorFailure] = []

        def record(sensor: PerceptionSensor, percepts: tuple[Percept, ...]) -> None:
            for percept in percepts:
                if percept.modality != sensor.modality:
                    raise ValueError(
                        f"sensor {sensor.name!r} emitted {percept.modality.value} percept"
                    )
            detected[sensor.name] = tuple(percepts)

        if self.parallel and len(sensors) > 1:
            with ThreadPoolExecutor(max_workers=len(sensors)) as executor:
                futures = {
                    executor.submit(sensor.detect, observation): sensor
                    for sensor in sensors
                }
                for future in as_completed(futures):
                    sensor = futures[future]
                    try:
                        record(sensor, future.result())
                    except Exception as exc:
                        failures.append(SensorFailure(sensor.name, str(exc)))
        else:
            for sensor in sensors:
                try:
                    record(sensor, sensor.detect(observation))
                except Exception as exc:
                    failures.append(SensorFailure(sensor.name, str(exc)))

        percepts = tuple(
            percept
            for sensor_name in sorted(detected)
            for percept in sorted(
                detected[sensor_name],
                key=lambda item: (item.bounds.y, item.bounds.x, item.percept_id),
            )
        )
        return percepts, tuple(sorted(failures, key=lambda item: item.sensor))

    @staticmethod
    def _best_geometry(
        candidate: Percept,
        bases: Sequence[Percept],
    ) -> tuple[int | None, float]:
        scored = [
            (_geometric_score(candidate.bounds, base.bounds), -_area(base.bounds), index)
            for index, base in enumerate(bases)
        ]
        if not scored:
            return None, 0.0
        score, _, index = max(scored)
        return index, score

    @classmethod
    def _integrate_group(
        cls,
        group: Sequence[Percept],
        affordance_id: str,
        conflict_penalty: float,
    ) -> IntegratedAffordance:
        structural = next(
            (item for item in group if item.modality == PerceptModality.STRUCTURAL),
            None,
        )
        visual = next(
            (item for item in group if item.modality == PerceptModality.VISUAL),
            None,
        )
        texts = [item for item in group if item.modality == PerceptModality.TEXT]
        primary = structural or visual or texts[0]
        observed_text = " ".join(item.text for item in texts if item.text).strip()
        name = structural.text if structural and structural.text else observed_text
        role = (structural.role if structural else (visual.role if visual else "text")) or "generic"
        if structural is None and visual is not None and visual.role == "input-frame":
            role = "textbox"
        if structural is None and visual is not None and texts and _normalise(role) == "control":
            # A closed UI-object region independently containing OCR text is
            # the minimum evidence required for a visual-only button proposal.
            role = "button"

        conflicts: list[str] = []
        specific_roles = {
            _normalise(item.role)
            for item in group
            if _normalise(item.role) not in cls._GENERIC_ROLES
        }
        if len(specific_roles) > 1:
            conflicts.append("role-disagreement")

        comparable_text_role = _normalise(role) in {
            "button",
            "link",
            "menuitem",
            "option",
            "tab",
            "label",
        }
        if structural and structural.text and observed_text and comparable_text_role:
            expected = _normalise(structural.text)
            observed = _normalise(observed_text)
            if expected and observed and expected not in observed and observed not in expected:
                conflicts.append("text-disagreement")

        confidence = 1.0
        for percept in group:
            confidence *= 1.0 - percept.confidence
        confidence = 1.0 - confidence
        if conflicts:
            confidence *= conflict_penalty

        modalities = {item.modality for item in group}
        multi_verified_visual = {
            PerceptModality.VISUAL,
            PerceptModality.TEXT,
        }.issubset(modalities)
        uncertain = bool(conflicts) or (
            PerceptModality.STRUCTURAL not in modalities and not multi_verified_visual
        )
        if uncertain and not conflicts:
            confidence *= 0.6

        attributes = dict(structural.attributes) if structural else {}
        if observed_text:
            attributes["observed-text"] = observed_text
        sources = tuple(sorted({item.source for item in group}))
        source_ids = tuple(
            sorted(
                {
                    item.source_id or item.percept_id
                    for item in group
                }
            )
        )
        return IntegratedAffordance(
            affordance_id=affordance_id,
            role=role,
            name=name,
            bounds=(structural.bounds if structural else primary.bounds),
            enabled=all(item.enabled for item in group),
            confidence=max(0.0, min(1.0, confidence)),
            sources=sources,
            source_ids=source_ids,
            uncertain=uncertain,
            conflicts=tuple(conflicts),
            parent_id=structural.parent_id if structural else None,
            attributes=attributes,
        )

    def _fuse(self, percepts: tuple[Percept, ...]) -> tuple[IntegratedAffordance, ...]:
        structural = [
            item for item in percepts if item.modality == PerceptModality.STRUCTURAL
        ]
        visual = [item for item in percepts if item.modality == PerceptModality.VISUAL]
        text = [item for item in percepts if item.modality == PerceptModality.TEXT]
        groups: list[list[Percept]] = [[item] for item in structural]
        used_visual: set[int] = set()
        used_text: set[int] = set()

        for visual_index, percept in enumerate(visual):
            group_index, score = self._best_geometry(percept, structural)
            if group_index is not None and score >= self.geometric_threshold:
                groups[group_index].append(percept)
                used_visual.add(visual_index)

        for text_index, percept in enumerate(text):
            group_index, score = self._best_geometry(percept, structural)
            if group_index is not None and score >= self.geometric_threshold:
                groups[group_index].append(percept)
                used_text.add(text_index)

        # Generic visual-only objects still require independent OCR evidence.
        # A closed, low-interior-density input frame is admitted as an uncertain
        # textbox candidate so hierarchy-level label/context evidence can verify
        # it without pretending the pixel heuristic is authoritative.
        for visual_index, visual_percept in enumerate(visual):
            if visual_index in used_visual:
                continue
            matches = [
                (index, candidate)
                for index, candidate in enumerate(text)
                if index not in used_text
                and _geometric_score(candidate.bounds, visual_percept.bounds)
                >= self.geometric_threshold
            ]
            if not matches:
                if visual_percept.role == "input-frame":
                    groups.append([visual_percept])
                    used_visual.add(visual_index)
                continue
            group = [visual_percept, *(candidate for _, candidate in matches)]
            groups.append(group)
            used_text.update(index for index, _ in matches)

        # Unmatched OCR remains available to hierarchy construction as an
        # uncertain label, but cannot enter the reflex path as a control.
        groups.extend([[candidate] for index, candidate in enumerate(text) if index not in used_text])

        integrated: list[IntegratedAffordance] = []
        for index, group in enumerate(groups):
            structural_item = next(
                (item for item in group if item.modality == PerceptModality.STRUCTURAL),
                None,
            )
            affordance_id = (
                structural_item.source_id
                if structural_item and structural_item.source_id
                else f"perceptual-affordance-{index}"
            )
            integrated.append(
                self._integrate_group(
                    group,
                    affordance_id,
                    self.conflict_penalty,
                )
            )
        return tuple(
            sorted(
                integrated,
                key=lambda item: (item.bounds.y, item.bounds.x, item.affordance_id),
            )
        )

    def integrate(self, observation: Observation) -> AffordanceIntegrationResult:
        if observation is self._cached_observation and self._cached_result is not None:
            return self._cached_result
        percepts, failures = self._sense(observation)
        result = AffordanceIntegrationResult(
            affordances=self._fuse(percepts),
            percepts=percepts,
            failures=failures,
        )
        self._cached_observation = observation
        self._cached_result = result
        return result
