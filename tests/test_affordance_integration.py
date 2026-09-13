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
