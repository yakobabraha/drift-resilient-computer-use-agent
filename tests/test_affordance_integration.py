from __future__ import annotations

from dataclasses import dataclass
from threading import Barrier
from types import SimpleNamespace

import numpy as np

from resilient_cua.affordance_integration import (
    EdgeBasedUIObjectDetector,
    HybridAffordanceIntegrator,
    OmniParserUIObjectDetector,
    Percept,
    PerceptModality,
    RapidOCRSensor,
    StructuralPerceptionSensor,
    TesseractOCRSensor,
)
from resilient_cua.config import AgentConfig
from resilient_cua.hierarchy import HierarchyNodeKind
from resilient_cua.models import DOMNode, Observation, Rect
from resilient_cua.perception import AnchorCache, DOMTransducer, HybridPerception
from resilient_cua.planning import EntityQuery
from resilient_cua.world_model import StructuralMediator


def _observation(
    nodes: tuple[DOMNode, ...] = (),
    screenshot: np.ndarray | None = None,
) -> Observation:
    return Observation(
        screenshot=(
            screenshot
            if screenshot is not None
            else np.full((120, 180, 3), 255, dtype=np.uint8)
        ),
        dom=nodes,
        timestamp=10.0,
        step_index=2,
        metadata={"title": "Perception test"},
    )


@dataclass
class _StaticSensor:
    name: str
    modality: PerceptModality
    percepts: tuple[Percept, ...]
    calls: int = 0

    def detect(self, observation: Observation) -> tuple[Percept, ...]:
        del observation
        self.calls += 1
        return self.percepts


def _percept(
    percept_id: str,
    modality: PerceptModality,
    bounds: Rect,
    *,
    source: str,
    role: str = "",
    text: str = "",
    source_id: str | None = None,
) -> Percept:
    return Percept(
        percept_id,
        modality,
        bounds,
        0.9,
        source,
        role,
        text,
        source_id=source_id,
    )


def test_parallel_modalities_fuse_into_normalized_affordance() -> None:
    structural = _StaticSensor(
        "structure",
        PerceptModality.STRUCTURAL,
        (
            _percept(
                "s-submit",
                PerceptModality.STRUCTURAL,
                Rect(20, 30, 100, 36),
                source="structure",
                role="button",
                text="Submit invoice",
                source_id="submit",
            ),
        ),
    )
    visual = _StaticSensor(
        "visual",
        PerceptModality.VISUAL,
        (
            _percept(
                "v-submit",
                PerceptModality.VISUAL,
                Rect(18, 28, 104, 40),
                source="visual",
                role="control",
            ),
        ),
    )
    ocr = _StaticSensor(
        "ocr",
        PerceptModality.TEXT,
        (
            _percept(
                "t-submit",
                PerceptModality.TEXT,
                Rect(40, 38, 60, 15),
                source="ocr",
                role="text",
                text="Submit invoice",
            ),
        ),
    )

    result = HybridAffordanceIntegrator((structural, visual, ocr)).integrate(
        _observation()
    )

    assert not result.failures
    assert len(result.affordances) == 1
    submit = result.affordances[0]
    assert submit.affordance_id == "submit"
    assert submit.role == "button"
    assert submit.name == "Submit invoice"
    assert submit.sources == ("ocr", "structure", "visual")
    assert submit.confidence > 0.99
    assert not submit.uncertain
    assert not submit.conflicts


def test_semantic_conflict_downgrades_confidence_and_marks_uncertain() -> None:
    bounds = Rect(20, 30, 100, 36)
    structural = _StaticSensor(
        "structure",
        PerceptModality.STRUCTURAL,
        (
            _percept(
                "s-submit",
                PerceptModality.STRUCTURAL,
                bounds,
                source="structure",
                role="button",
                text="Submit invoice",
                source_id="submit",
            ),
        ),
    )
    ocr = _StaticSensor(
        "ocr",
        PerceptModality.TEXT,
        (
            _percept(
                "t-delete",
                PerceptModality.TEXT,
                Rect(35, 39, 50, 14),
                source="ocr",
                role="text",
                text="Delete",
            ),
        ),
    )
    integrator = HybridAffordanceIntegrator((structural, ocr))

    result = integrator.integrate(_observation())
    submit = result.affordances[0]

    assert submit.uncertain
    assert submit.conflicts == ("text-disagreement",)
    assert submit.confidence < 0.5

    config = AgentConfig(confidence_threshold=0.25)
    perception = HybridPerception(
        DOMTransducer(),
        AnchorCache(config),
        config,
        integrator,
    )
    target = perception.resolve(_observation(), "Submit invoice")
    assert target.uncertain
    assert target.conflicts == ("text-disagreement",)
    assert target.confidence < config.confidence_threshold


def test_verified_anchor_ignores_weak_unmatched_structural_candidate() -> None:
    image = np.full((100, 220, 3), 255, dtype=np.uint8)
    anchor_bounds = Rect(120, 30, 70, 24)
    image[30:54, 120:190] = 170
    image[37:47, 150:158] = 20
    observation = _observation(screenshot=image)
    weak = _StaticSensor(
        "weak-ocr-ui",
        PerceptModality.STRUCTURAL,
        (
            _percept(
                "unrelated-input",
                PerceptModality.STRUCTURAL,
                Rect(15, 65, 80, 24),
                source="weak-ocr-ui",
                role="textbox",
                text="Unrelated field",
            ),
        ),
    )
    config = AgentConfig(confidence_threshold=0.9)
    cache = AnchorCache(config)
    assert cache.learn("order.customer", image, anchor_bounds) is not None
    perception = HybridPerception(
        DOMTransducer(),
        cache,
        config,
        HybridAffordanceIntegrator((weak,)),
    )

    target = perception.resolve(observation, "order.customer")

    assert target.reason == "visual-only"
    assert target.bounds == anchor_bounds
    assert target.visual_confidence == 1.0
    assert target.confidence == 1.0


def test_strong_structural_disagreement_still_vetoes_verified_anchor() -> None:
    image = np.full((100, 240, 3), 255, dtype=np.uint8)
    anchor_bounds = Rect(145, 30, 70, 24)
    image[30:54, 145:215] = 170
    image[37:47, 175:183] = 20
    observation = _observation(screenshot=image)
    strong = _StaticSensor(
        "semantic-structure",
        PerceptModality.STRUCTURAL,
        (
            _percept(
                "order.customer",
                PerceptModality.STRUCTURAL,
                Rect(10, 30, 70, 24),
                source="semantic-structure",
                role="textbox",
                text="order.customer",
            ),
        ),
    )
    config = AgentConfig(confidence_threshold=0.9)
    cache = AnchorCache(config)
    assert cache.learn("order.customer", image, anchor_bounds) is not None
    perception = HybridPerception(
        DOMTransducer(),
        cache,
        config,
        HybridAffordanceIntegrator((strong,)),
    )

    target = perception.resolve(observation, "order.customer")

    assert target.reason == "visual-structural-fusion"
    assert target.confidence < config.confidence_threshold


def test_aligned_conservative_graph_evidence_does_not_lower_verified_anchor() -> None:
    image = np.full((100, 220, 3), 255, dtype=np.uint8)
    anchor_bounds = Rect(120, 30, 70, 24)
    image[30:54, 120:190] = 170
    image[37:47, 150:158] = 20
    observation = _observation(screenshot=image)
    config = AgentConfig(confidence_threshold=0.9)
    cache = AnchorCache(config)
    assert cache.learn("order.customer", image, anchor_bounds) is not None
    perception = HybridPerception(
        DOMTransducer(),
        cache,
        config,
        HybridAffordanceIntegrator(
            (_StaticSensor("empty", PerceptModality.TEXT, ()),)
        ),
    )

    target = perception.resolve(
        observation,
        "order.customer",
        observed_target="Customer ID",
        semantic_confidence=0.8,
        semantic_bounds=anchor_bounds,
        semantic_perception_confidence=0.8,
        semantic_role="textbox",
    )

    assert target.reason == "visual-structural-fusion"
    assert abs(target.structural_confidence - 0.64) < 1e-9
    assert target.visual_confidence == 1.0
    assert target.confidence == 1.0


def test_containing_field_group_does_not_veto_verified_input_anchor() -> None:
    image = np.full((100, 240, 3), 255, dtype=np.uint8)
    anchor_bounds = Rect(130, 32, 70, 24)
    image[32:56, 130:200] = 170
    image[39:49, 160:168] = 20
    observation = _observation(screenshot=image)
    config = AgentConfig(confidence_threshold=0.9)
    cache = AnchorCache(config)
    assert cache.learn("order.customer", image, anchor_bounds) is not None
    perception = HybridPerception(
        DOMTransducer(),
        cache,
        config,
        HybridAffordanceIntegrator(
            (_StaticSensor("empty", PerceptModality.TEXT, ()),)
        ),
    )

    target = perception.resolve(
        observation,
        "order.customer",
        observed_target="Customer ID",
        semantic_confidence=0.8,
        # Visual Hierarchy Synthesis represents label + input as one group.
        semantic_bounds=Rect(70, 20, 140, 48),
        semantic_perception_confidence=0.8,
        semantic_role="field-group",
    )

    assert target.reason == "visual-structural-fusion"
    assert target.bounds == anchor_bounds
    assert target.confidence == 1.0


def test_visual_object_requires_text_verification_without_structure() -> None:
    visual = _StaticSensor(
        "visual",
        PerceptModality.VISUAL,
        (
            _percept(
                "v-save",
                PerceptModality.VISUAL,
                Rect(10, 10, 80, 30),
                source="visual",
                role="control",
            ),
            _percept(
                "v-unverified",
                PerceptModality.VISUAL,
                Rect(100, 70, 60, 25),
                source="visual",
                role="control",
            ),
        ),
    )
    ocr = _StaticSensor(
        "ocr",
        PerceptModality.TEXT,
        (
            _percept(
                "t-save",
                PerceptModality.TEXT,
                Rect(25, 17, 40, 12),
                source="ocr",
                role="text",
                text="Save",
            ),
        ),
    )

    result = HybridAffordanceIntegrator((visual, ocr)).integrate(_observation())

    assert len(result.affordances) == 1
    assert result.affordances[0].name == "Save"
    assert result.affordances[0].role == "button"
    assert not result.affordances[0].uncertain
    assert "v-unverified" not in {
        source_id
        for affordance in result.affordances
        for source_id in affordance.source_ids
    }


def test_visual_input_frame_is_admitted_as_uncertain_without_uia_or_ocr() -> None:
    visual = _StaticSensor(
        "visual",
        PerceptModality.VISUAL,
        (
            _percept(
                "v-input",
                PerceptModality.VISUAL,
                Rect(20, 30, 180, 32),
                source="visual",
                role="input-frame",
            ),
        ),
    )

    result = HybridAffordanceIntegrator((visual,)).integrate(_observation())

    assert len(result.affordances) == 1
    assert result.affordances[0].role == "textbox"
    assert result.affordances[0].uncertain
    assert result.affordances[0].confidence < 0.9


def test_fused_visual_only_affordance_feeds_hierarchy_and_scene_graph() -> None:
    visual = _StaticSensor(
        "visual",
        PerceptModality.VISUAL,
        (
            _percept(
                "v-save",
                PerceptModality.VISUAL,
                Rect(10, 10, 80, 30),
                source="visual",
                role="control",
            ),
        ),
    )
    ocr = _StaticSensor(
        "ocr",
        PerceptModality.TEXT,
        (
            _percept(
                "t-save",
                PerceptModality.TEXT,
                Rect(25, 17, 40, 12),
                source="ocr",
                role="text",
                text="Save",
            ),
        ),
    )
    mediator = StructuralMediator(
        affordance_integrator=HybridAffordanceIntegrator((visual, ocr))
    )

    world = mediator.analyze(_observation())

    assert [entity.name for entity in world.scene_graph.find(role="button")] == [
        "Save"
    ]
    assert world.affordances[0].sources == ("ocr", "visual")


def test_sensor_failure_isolated_and_reported() -> None:
    class BrokenSensor:
        name = "broken-ocr"
        modality = PerceptModality.TEXT

        def detect(self, observation: Observation):
            del observation
            raise RuntimeError("model unavailable")

    node = DOMNode("save", "button", "button", "Save", Rect(10, 10, 80, 30))
    result = HybridAffordanceIntegrator(
        (StructuralPerceptionSensor(), BrokenSensor())
    ).integrate(_observation((node,)))

    assert [item.affordance_id for item in result.affordances] == ["save"]
    assert [(failure.sensor, failure.error) for failure in result.failures] == [
        ("broken-ocr", "model unavailable")
    ]


def test_sensors_really_run_in_parallel_and_result_is_cached() -> None:
    barrier = Barrier(2)

    class BarrierSensor(_StaticSensor):
        def detect(self, observation: Observation) -> tuple[Percept, ...]:
            barrier.wait(timeout=2.0)
            return super().detect(observation)

    first = BarrierSensor("first", PerceptModality.VISUAL, ())
    second = BarrierSensor("second", PerceptModality.TEXT, ())
    integrator = HybridAffordanceIntegrator((first, second), parallel=True)
    observation = _observation()

    first_result = integrator.integrate(observation)
    second_result = integrator.integrate(observation)

    assert first_result is second_result
    assert first.calls == second.calls == 1


def test_structural_fast_path_skips_expensive_visual_sensor_when_dom_is_healthy() -> None:
    bounds = Rect(10, 10, 80, 30)
    structural = _StaticSensor(
        "structure",
        PerceptModality.STRUCTURAL,
        (
            _percept(
                "s-save",
                PerceptModality.STRUCTURAL,
                bounds,
                source="structure",
                role="button",
                text="Save",
                source_id="save",
            ),
        ),
    )
    visual = _StaticSensor("visual", PerceptModality.VISUAL, ())
    integrator = HybridAffordanceIntegrator(
        (structural, visual),
        prefer_structural_fast_path=True,
    )
    observation = Observation(
        np.full((80, 120, 3), 255, dtype=np.uint8),
        (DOMNode("save", "button", "button", "Save", bounds),),
        1.0,
        0,
        {"backend": "playwright"},
    )

    integration = integrator.integrate(observation)

    assert [item.name for item in integration.affordances] == ["Save"]
    assert structural.calls == 1
    assert visual.calls == 0


def test_runtime_sensor_schedule_can_escalate_and_reuse_same_observation() -> None:
    bounds = Rect(10, 10, 80, 30)
    structural = _StaticSensor(
        "structure",
        PerceptModality.STRUCTURAL,
        (
            _percept(
                "s-save",
                PerceptModality.STRUCTURAL,
                bounds,
                source="structure",
                role="button",
                text="Save",
                source_id="save",
            ),
        ),
    )
    visual = _StaticSensor("visual", PerceptModality.VISUAL, ())
    integrator = HybridAffordanceIntegrator((structural, visual), parallel=False)
    observation = Observation(
        np.full((80, 120, 3), 255, dtype=np.uint8),
        (DOMNode("save", "button", "button", "Save", bounds),),
        1.0,
        0,
        {"backend": "access-uia", "structural_fast_path": True},
    )

    integrator.integrate(observation)
    assert structural.calls == visual.calls == 1

    integrator.set_runtime_structural_fast_path(True)
    integrator.integrate(observation)
    assert structural.calls == 2
    assert visual.calls == 1

    integrator.set_runtime_structural_fast_path(False)
    integrator.integrate(observation)
    assert structural.calls == 3
    assert visual.calls == 2


def test_edge_detector_reads_rectangle_from_pixels() -> None:
    image = np.full((100, 160, 3), 255, dtype=np.uint8)
    image[25:27, 30:130] = 0
    image[65:67, 30:130] = 0
    image[25:67, 30:32] = 0
    image[25:67, 128:130] = 0

    percepts = EdgeBasedUIObjectDetector(max_dimension=200).detect(
        _observation(screenshot=image)
    )

    assert percepts
    assert any(percept.role == "input-frame" for percept in percepts)
    assert any(
        percept.bounds.x <= 32
        and percept.bounds.y <= 27
        and percept.bounds.x + percept.bounds.width >= 128
        and percept.bounds.y + percept.bounds.height >= 65
        for percept in percepts
    )


def test_edge_detector_keeps_thin_native_textbox_frame_before_downsampling() -> None:
    image = np.full((180, 720, 3), 255, dtype=np.uint8)
    image[62, 210:411] = 166
    image[84, 210:411] = 166
    image[62:85, 210] = 166
    image[62:85, 410] = 166

    percepts = EdgeBasedUIObjectDetector(max_dimension=200).detect(
        _observation(screenshot=image)
    )

    frames = [percept for percept in percepts if percept.role == "input-frame"]
    assert any(
        percept.bounds.x <= 211
        and percept.bounds.y <= 63
        and percept.bounds.x + percept.bounds.width >= 410
        and percept.bounds.y + percept.bounds.height >= 84
        for percept in frames
    )


def test_rapidocr_sensor_converts_neural_line_boxes_to_text_percepts() -> None:
    result = SimpleNamespace(
        boxes=np.asarray(
            [
                [[12, 20], [92, 20], [92, 36], [12, 36]],
                [[10, 60], [55, 60], [55, 75], [10, 75]],
            ],
            dtype=np.float32,
        ),
        txts=("Client ID", "low confidence"),
        scores=(0.94, 0.2),
    )

    percepts = RapidOCRSensor.parse_result(
        result,
        width=180,
        height=120,
        minimum_confidence=0.5,
    )

    assert len(percepts) == 1
    assert percepts[0].modality == PerceptModality.TEXT
    assert percepts[0].text == "Client ID"
    assert percepts[0].bounds == Rect(12, 20, 80, 16)
    assert percepts[0].confidence == 0.94


def test_rapidocr_tiles_long_screenshot_and_restores_global_coordinates() -> None:
    class FakeRapidOCR:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, _image: np.ndarray) -> SimpleNamespace:
            self.calls += 1
            text = "LEFT" if self.calls == 1 else "RIGHT"
            return SimpleNamespace(
                boxes=np.asarray(
                    [[[10, 20], [50, 20], [50, 35], [10, 35]]],
                    dtype=np.float32,
                ),
                txts=(text,),
                scores=(0.95,),
            )

    engine = FakeRapidOCR()
    sensor = RapidOCRSensor(
        engine=engine,
        max_tile_dimension=200,
        tile_overlap=20,
    )
    observation = _observation(
        screenshot=np.full((100, 300, 3), 255, dtype=np.uint8)
    )

    percepts = sensor.detect(observation)

    assert engine.calls == 2
    assert [(item.text, item.bounds) for item in percepts] == [
        ("LEFT", Rect(10, 20, 40, 15)),
        ("RIGHT", Rect(110, 20, 40, 15)),
    ]


def test_rapidocr_active_focus_upscales_action_region_and_restores_coordinates() -> None:
    class FakeRapidOCR:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, _image: np.ndarray) -> SimpleNamespace:
            self.calls += 1
            text = "SCREEN" if self.calls == 1 else "ALFKI"
            return SimpleNamespace(
                boxes=np.asarray(
                    [[[24, 10], [64, 10], [64, 30], [24, 30]]],
                    dtype=np.float32,
                ),
                txts=(text,),
                scores=(0.95,),
            )

    engine = FakeRapidOCR()
    sensor = RapidOCRSensor(engine=engine, max_tile_dimension=1000)
    sensor.set_focus_bounds(Rect(100, 20, 80, 30))

    percepts = sensor.detect(
        _observation(screenshot=np.full((100, 300, 3), 255, dtype=np.uint8))
    )

    assert engine.calls == 2
    focused = next(item for item in percepts if item.text == "ALFKI")
    assert focused.bounds == Rect(100, 13, 20, 10)
    assert focused.attributes["active-perception-bounds"] == "100,20,80,30"


def test_rapidocr_focus_recognizes_single_character_when_detector_misses_it() -> None:
    class FakeRapidOCR:
        def __init__(self) -> None:
            self.calls: list[dict[str, bool]] = []

        def __call__(self, _image: np.ndarray, **options: bool) -> SimpleNamespace:
            self.calls.append(options)
            if options.get("use_det") is False:
                return SimpleNamespace(txts=("1",), scores=(0.97,))
            return SimpleNamespace(boxes=None, txts=None, scores=None)

    engine = FakeRapidOCR()
    sensor = RapidOCRSensor(engine=engine, max_tile_dimension=1000)
    sensor.set_focus_bounds(Rect(100, 20, 80, 30))

    percepts = sensor.detect(
        _observation(screenshot=np.full((100, 300, 3), 255, dtype=np.uint8))
    )

    focused = next(item for item in percepts if item.text == "1")
    assert focused.bounds == Rect(100, 20, 80, 30)
    assert focused.attributes == {
        "active-perception-bounds": "100,20,80,30",
        "recognition-mode": "focused-field",
    }
    assert engine.calls[-1] == {
        "use_det": False,
        "use_cls": False,
        "use_rec": True,
    }


def test_text_sized_edge_contour_remains_a_hierarchy_label() -> None:
    visual = _StaticSensor(
        "edge-ui-detector",
        PerceptModality.VISUAL,
        (
            _percept(
                "text-contour",
                PerceptModality.VISUAL,
                Rect(20, 30, 70, 16),
                source="edge-ui-detector",
                role="control",
            ),
        ),
    )
    ocr = _StaticSensor(
        "rapidocr",
        PerceptModality.TEXT,
        (
            _percept(
                "employee-label",
                PerceptModality.TEXT,
                Rect(20, 30, 70, 16),
                source="rapidocr",
                role="text",
                text="Employee ID",
            ),
        ),
    )

    result = HybridAffordanceIntegrator((visual, ocr)).integrate(_observation())

    assert [(item.name, item.role) for item in result.affordances] == [
        ("Employee ID", "text")
    ]


def test_focused_ocr_binds_to_best_changed_input_frame_globally() -> None:
    visual = _StaticSensor(
        "edge-ui-detector",
        PerceptModality.VISUAL,
        (
            _percept(
                "broad-frame",
                PerceptModality.VISUAL,
                Rect(90, 10, 120, 70),
                source="edge-ui-detector",
                role="input-frame",
            ),
            _percept(
                "changed-frame",
                PerceptModality.VISUAL,
                Rect(102, 22, 78, 32),
                source="edge-ui-detector",
                role="input-frame",
            ),
        ),
    )
    focused = _StaticSensor(
        "rapidocr",
        PerceptModality.TEXT,
        (
            Percept(
                "focused-value",
                PerceptModality.TEXT,
                Rect(100, 20, 80, 30),
                0.97,
                "rapidocr",
                role="text",
                text="1",
                attributes={"active-perception-bounds": "100,20,80,30"},
            ),
        ),
    )

    result = HybridAffordanceIntegrator((visual, focused)).integrate(_observation())

    changed = next(
        item for item in result.affordances if item.bounds == Rect(102, 22, 78, 32)
    )
    broad = next(
        item for item in result.affordances if item.bounds == Rect(90, 10, 120, 70)
    )
    assert changed.attributes["value-candidates"] == '["1"]'
    assert "value-candidates" not in broad.attributes


def test_text_sized_input_frame_does_not_consume_its_ocr_label() -> None:
    visual = _StaticSensor(
        "edge-ui-detector",
        PerceptModality.VISUAL,
        (
            _percept(
                "false-frame",
                PerceptModality.VISUAL,
                Rect(20, 30, 70, 16),
                source="edge-ui-detector",
                role="input-frame",
            ),
        ),
    )
    ocr = _StaticSensor(
        "rapidocr",
        PerceptModality.TEXT,
        (
            _percept(
                "price-label",
                PerceptModality.TEXT,
                Rect(20, 30, 70, 16),
                source="rapidocr",
                role="text",
                text="Unit price",
            ),
        ),
    )

    result = HybridAffordanceIntegrator((visual, ocr)).integrate(_observation())

    assert any(item.name == "Unit price" and item.role == "text" for item in result.affordances)
    assert not any(item.name == "Unit price" and item.role == "textbox" for item in result.affordances)


def test_rapidocr_focus_limits_recognition_crop_for_oversized_input_frame() -> None:
    class FakeRapidOCR:
        def __init__(self) -> None:
            self.recognition_shapes: list[tuple[int, ...]] = []

        def __call__(self, image: np.ndarray, **options: bool) -> SimpleNamespace:
            if options.get("use_det") is False:
                self.recognition_shapes.append(image.shape)
                return SimpleNamespace(txts=("ALFKI",), scores=(0.99,))
            return SimpleNamespace(boxes=None, txts=None, scores=None)

    engine = FakeRapidOCR()
    sensor = RapidOCRSensor(engine=engine, max_tile_dimension=1000)
    sensor.set_focus_bounds(Rect(100, 20, 200, 60))

    percepts = sensor.detect(
        _observation(screenshot=np.full((120, 360, 3), 255, dtype=np.uint8))
    )

    focused = next(item for item in percepts if item.text == "ALFKI")
    assert focused.bounds == Rect(100, 20, 200, 60)
    # 26 px visual row, inset by 3 px vertically, then upscaled by two.
    assert engine.recognition_shapes == [(40, 388, 3)]


def test_rapidocr_focus_tightens_wide_field_around_single_digit_ink() -> None:
    class FakeRapidOCR:
        def __init__(self) -> None:
            self.recognition_shapes: list[tuple[int, ...]] = []

        def __call__(self, image: np.ndarray, **options: bool) -> SimpleNamespace:
            if options.get("use_det") is False:
                self.recognition_shapes.append(image.shape)
                return SimpleNamespace(txts=("1",), scores=(0.96,))
            return SimpleNamespace(boxes=None, txts=None, scores=None)

    screenshot = np.full((80, 260, 3), 255, dtype=np.uint8)
    screenshot[31:43, 210:214] = 20
    engine = FakeRapidOCR()
    sensor = RapidOCRSensor(engine=engine, max_tile_dimension=1000)
    sensor.set_focus_bounds(Rect(20, 24, 200, 26))

    percepts = sensor.detect(_observation(screenshot=screenshot))

    assert next(item.text for item in percepts if item.text == "1") == "1"
    assert len(engine.recognition_shapes) == 1
    assert engine.recognition_shapes[0][1] < 40


def test_rapidocr_corrects_non_ascii_misread_of_narrow_digit_one() -> None:
    class FakeRapidOCR:
        def __call__(self, _image: np.ndarray, **options: bool) -> SimpleNamespace:
            if options.get("use_det") is False:
                return SimpleNamespace(txts=("中",), scores=(0.68,))
            return SimpleNamespace(boxes=None, txts=None, scores=None)

    screenshot = np.full((80, 260, 3), 255, dtype=np.uint8)
    screenshot[31:46, 210:215] = 20
    sensor = RapidOCRSensor(engine=FakeRapidOCR(), max_tile_dimension=1000)
    sensor.set_focus_bounds(Rect(20, 24, 200, 28))

    percepts = sensor.detect(_observation(screenshot=screenshot))

    corrected = next(
        item
        for item in percepts
        if item.attributes.get("recognition-mode") == "focused-field"
    )
    assert corrected.text == "1"
    assert corrected.confidence == 0.72


def test_rapidocr_normalizes_selected_native_text_before_recognition() -> None:
    class FakeRapidOCR:
        def __init__(self) -> None:
            self.recognition_mean = 0.0

        def __call__(self, image: np.ndarray, **options: bool) -> SimpleNamespace:
            if options.get("use_det") is False:
                self.recognition_mean = float(image.mean())
                # A normalized selection has a light background. Returning 5
                # models the recognizer reading the restored glyph polarity.
                if self.recognition_mean > 127.0:
                    return SimpleNamespace(txts=("5",), scores=(0.98,))
                return SimpleNamespace(txts=None, scores=None)
            return SimpleNamespace(boxes=None, txts=None, scores=None)

    screenshot = np.full((80, 260, 3), 255, dtype=np.uint8)
    # Full-height dark Windows selection with light pixels representing the
    # selected glyph. Its outer component touches both ROI vertical edges.
    screenshot[27:49, 210:218] = 20
    screenshot[31:34, 212:216] = 245
    screenshot[36:39, 212:216] = 245
    screenshot[42:45, 212:216] = 245
    engine = FakeRapidOCR()
    sensor = RapidOCRSensor(engine=engine, max_tile_dimension=1000)
    sensor.set_focus_bounds(Rect(20, 24, 200, 28))

    percepts = sensor.detect(_observation(screenshot=screenshot))

    selected = next(
        item
        for item in percepts
        if item.attributes.get("recognition-mode")
        == "focused-field-selection-normalized"
    )
    assert selected.text == "5"
    assert engine.recognition_mean > 127.0


def test_rapidocr_fast_path_skips_full_frame_but_keeps_focused_read() -> None:
    class RecordingRapidOCR:
        def __init__(self) -> None:
            self.calls: list[tuple[tuple[int, ...], dict[str, bool]]] = []

        def __call__(self, image: np.ndarray, **options: bool) -> SimpleNamespace:
            self.calls.append((image.shape, dict(options)))
            return SimpleNamespace(boxes=None, txts=None, scores=None)

    screenshot = np.full((80, 260, 3), 255, dtype=np.uint8)
    engine = RecordingRapidOCR()
    sensor = RapidOCRSensor(engine=engine, max_tile_dimension=1000)
    sensor.set_focus_bounds(Rect(120, 24, 80, 28))
    sensor.set_runtime_fast_path(True)

    sensor.detect(_observation(screenshot=screenshot))

    assert engine.calls
    assert all(shape[:2] != screenshot.shape[:2] for shape, _options in engine.calls)
    assert all(options.get("use_det") is False for _shape, options in engine.calls)


def test_rapidocr_focused_read_removes_blinking_native_caret() -> None:
    class RecordingRapidOCR:
        def __init__(self) -> None:
            self.recognition_shapes: list[tuple[int, ...]] = []

        def __call__(self, image: np.ndarray, **options: bool) -> SimpleNamespace:
            assert options.get("use_det") is False
            self.recognition_shapes.append(image.shape)
            return SimpleNamespace(txts=("5",), scores=(0.98,))

    screenshot = np.full((80, 260, 3), 255, dtype=np.uint8)
    # Full-height thin edit caret far from the actual glyph.
    screenshot[27:49, 30:32] = 10
    screenshot[32:44, 200:206] = 20
    engine = RecordingRapidOCR()
    sensor = RapidOCRSensor(engine=engine, max_tile_dimension=1000)
    sensor.set_focus_bounds(Rect(20, 24, 200, 28))
    sensor.set_runtime_fast_path(True)

    percepts = sensor.detect(_observation(screenshot=screenshot))

    assert next(item.text for item in percepts if item.text == "5") == "5"
    # If the caret were retained, tightening would span almost the full field.
    assert engine.recognition_shapes[0][1] < 40


def test_rapidocr_removes_caret_touching_the_last_glyph() -> None:
    class RecordingRapidOCR:
        def __init__(self) -> None:
            self.recognition_shapes: list[tuple[int, ...]] = []

        def __call__(self, image: np.ndarray, **options: bool) -> SimpleNamespace:
            assert options.get("use_det") is False
            self.recognition_shapes.append(image.shape)
            return SimpleNamespace(txts=("5",), scores=(0.98,))

    screenshot = np.full((80, 260, 3), 255, dtype=np.uint8)
    # The last glyph column touches a full-height two-pixel caret, producing
    # one connected component rather than the isolated-caret case above.
    screenshot[32:44, 200:207] = 20
    screenshot[27:49, 206:208] = 10
    engine = RecordingRapidOCR()
    sensor = RapidOCRSensor(engine=engine, max_tile_dimension=1000)
    sensor.set_focus_bounds(Rect(20, 24, 200, 28))
    sensor.set_runtime_fast_path(True)

    percepts = sensor.detect(_observation(screenshot=screenshot))

    assert next(item.text for item in percepts if item.text == "5") == "5"
    assert engine.recognition_shapes[0][1] < 40


def test_focused_ocr_value_fuses_with_acted_on_frame_not_broad_container() -> None:
    visual = _StaticSensor(
        "ui-object-model",
        PerceptModality.VISUAL,
        (
            _percept(
                "broad-container",
                PerceptModality.VISUAL,
                Rect(90, 10, 120, 70),
                source="ui-object-model",
                role="input-frame",
            ),
            _percept(
                "actual-input",
                PerceptModality.VISUAL,
                Rect(100, 20, 80, 30),
                source="ui-object-model",
                role="input-frame",
            ),
        ),
    )
    focused_ocr = _StaticSensor(
        "neural-ocr",
        PerceptModality.TEXT,
        (
            Percept(
                "focused-value",
                PerceptModality.TEXT,
                Rect(110, 27, 30, 12),
                0.99,
                "neural-ocr",
                role="text",
                text="ALFKI",
                attributes={"active-perception-bounds": "100,20,80,30"},
            ),
        ),
    )

    result = HybridAffordanceIntegrator((visual, focused_ocr)).integrate(
        _observation()
    )

    actual = next(
        item for item in result.affordances if item.bounds == Rect(100, 20, 80, 30)
    )
    broad = next(
        item for item in result.affordances if item.bounds == Rect(90, 10, 120, 70)
    )
    assert actual.attributes["value"] == "ALFKI"
    assert actual.attributes["value-candidates"] == '["ALFKI"]'
    assert "value" not in broad.attributes


def test_omniparser_detector_parses_normalized_interactive_boxes() -> None:
    payload = (
        "ignored annotation\n"
        "icon 0: {'type': 'input field', 'bbox': [0.25, 0.2, 0.75, 0.4], "
        "'interactivity': True, 'confidence': 0.88}\n"
        "icon 1: {'type': 'text', 'bbox': [0.1, 0.7, 0.3, 0.8], "
        "'interactivity': False}"
    )

    percepts = OmniParserUIObjectDetector.parse_result(
        payload,
        width=200,
        height=100,
    )

    assert len(percepts) == 1
    assert percepts[0].role == "textbox"
    assert percepts[0].bounds == Rect(50, 20, 100, 20)
    assert percepts[0].confidence == 0.88


def test_visual_frame_and_independent_ocr_label_form_contextual_field_group() -> None:
    visual = _StaticSensor(
        "ui-object-model",
        PerceptModality.VISUAL,
        (
            _percept(
                "visual-client-input",
                PerceptModality.VISUAL,
                Rect(150, 30, 100, 28),
                source="ui-object-model",
                role="input-frame",
            ),
        ),
    )
    ocr = _StaticSensor(
        "neural-ocr",
        PerceptModality.TEXT,
        (
            _percept(
                "ocr-client-label",
                PerceptModality.TEXT,
                Rect(50, 35, 70, 18),
                source="neural-ocr",
                role="text",
                text="Client ID",
            ),
        ),
    )
    mediator = StructuralMediator(
        affordance_integrator=HybridAffordanceIntegrator(
            (visual, ocr),
            parallel=True,
        )
    )

    world = mediator.analyze(
        _observation(screenshot=np.full((100, 300, 3), 255, dtype=np.uint8))
    )

    fields = world.hierarchy.find(kind=HierarchyNodeKind.FIELD_GROUP)
    assert len(fields) == 1
    assert fields[0].name == "Client ID"
    assert fields[0].attributes["grouping-rule"] == "same-row-proximity"
    assert len(fields[0].child_ids) == 2
    matched = EntityQuery(
        "order.customer",
        role="textbox",
        observed_name="Client ID",
        enabled=True,
        description="Client ID field",
    ).resolve_matches(world.scene_graph)
    assert len(matched) == 1
    # With one textbox the resolver can safely use uniqueness; in a real
    # multi-field Access form the same upgraded relation is used as
    # graph-label evidence.
    assert matched[0].source in {"graph-label", "unique-structural-candidate"}
    assert world.scene_graph.get(matched[0].entity.entity_id).confidence >= 0.58


def test_compact_tooltip_border_is_not_promoted_to_input_control() -> None:
    visual = _StaticSensor(
        "ui-object-model",
        PerceptModality.VISUAL,
        (
            _percept(
                "tooltip-border",
                PerceptModality.VISUAL,
                Rect(509, 391, 65, 17),
                source="ui-object-model",
                role="input-frame",
            ),
        ),
    )
    ocr = _StaticSensor(
        "neural-ocr",
        PerceptModality.TEXT,
        (
            _percept(
                "tooltip-text",
                PerceptModality.TEXT,
                Rect(507, 386, 69, 24),
                source="neural-ocr",
                role="text",
                text="Shipper ID",
            ),
        ),
    )

    result = HybridAffordanceIntegrator((visual, ocr)).integrate(
        _observation(screenshot=np.full((450, 700, 3), 255, dtype=np.uint8))
    )

    assert len(result.affordances) == 1
    assert result.affordances[0].role == "text"
    assert result.affordances[0].name == "Shipper ID"


def test_hierarchy_prefers_compact_same_row_field_over_multirow_frame() -> None:
    visual = _StaticSensor(
        "ui-object-model",
        PerceptModality.VISUAL,
        (
            _percept(
                "oversized-frame",
                PerceptModality.VISUAL,
                Rect(150, 10, 100, 76),
                source="ui-object-model",
                role="input-frame",
            ),
            _percept(
                "compact-frame",
                PerceptModality.VISUAL,
                Rect(150, 35, 100, 39),
                source="ui-object-model",
                role="input-frame",
            ),
        ),
    )
    ocr = _StaticSensor(
        "neural-ocr",
        PerceptModality.TEXT,
        (
            _percept(
                "employee-label",
                PerceptModality.TEXT,
                Rect(50, 40, 70, 21),
                source="neural-ocr",
                role="text",
                text="Employee ID",
            ),
        ),
    )
    world = StructuralMediator(
        affordance_integrator=HybridAffordanceIntegrator((visual, ocr))
    ).analyze(_observation(screenshot=np.full((110, 300, 3), 255, dtype=np.uint8)))

    labelled = EntityQuery(
        "order.employee",
        role="textbox",
        observed_name="Employee ID",
        description="Employee ID field",
    ).resolve(world.scene_graph)

    assert len(labelled) == 1
    assert labelled[0].bounds == Rect(150, 35, 100, 39)


def test_ocr_text_inside_visual_input_becomes_agent_visible_value() -> None:
    visual = _StaticSensor(
        "ui-object-model",
        PerceptModality.VISUAL,
        (
            _percept(
                "visual-client-input",
                PerceptModality.VISUAL,
                Rect(150, 30, 100, 28),
                source="ui-object-model",
                role="input-frame",
            ),
        ),
    )
    ocr = _StaticSensor(
        "neural-ocr",
        PerceptModality.TEXT,
        (
            _percept(
                "ocr-client-value",
                PerceptModality.TEXT,
                Rect(165, 35, 45, 18),
                source="neural-ocr",
                role="text",
                text="ALFKI",
            ),
        ),
    )

    result = HybridAffordanceIntegrator((visual, ocr)).integrate(_observation())

    assert len(result.affordances) == 1
    assert result.affordances[0].role == "textbox"
    assert result.affordances[0].attributes["value"] == "ALFKI"


def test_coarse_visual_field_separates_left_label_from_right_value() -> None:
    visual = _StaticSensor(
        "ui-object-model",
        PerceptModality.VISUAL,
        (
            _percept(
                "visual-client-row",
                PerceptModality.VISUAL,
                Rect(40, 30, 230, 28),
                source="ui-object-model",
                role="input-frame",
            ),
        ),
    )
    ocr = _StaticSensor(
        "neural-ocr",
        PerceptModality.TEXT,
        (
            _percept(
                "ocr-client-label",
                PerceptModality.TEXT,
                Rect(50, 35, 70, 18),
                source="neural-ocr",
                role="text",
                text="Customer ID",
            ),
            _percept(
                "ocr-client-value",
                PerceptModality.TEXT,
                Rect(180, 35, 45, 18),
                source="neural-ocr",
                role="text",
                text="ALFKI",
            ),
        ),
    )

    result = HybridAffordanceIntegrator((visual, ocr)).integrate(_observation())

    assert len(result.affordances) == 1
    field = result.affordances[0]
    assert field.name == "Customer ID"
    assert field.attributes["value"] == "ALFKI"
    assert field.attributes["observed-text"] == "Customer ID ALFKI"


def test_tesseract_tsv_parser_produces_word_percepts() -> None:
    payload = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
        "5\t1\t1\t1\t1\t1\t12\t20\t44\t13\t92.5\tSubmit\n"
        "5\t1\t1\t1\t1\t2\t60\t20\t30\t13\t-1\t\n"
    )

    percepts = TesseractOCRSensor.parse_tsv(payload)

    assert len(percepts) == 1
    assert percepts[0].text == "Submit"
    assert percepts[0].bounds == Rect(12, 20, 44, 13)
    assert percepts[0].confidence == 0.925
