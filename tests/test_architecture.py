import unittest

import numpy as np

from resilient_cua.agent import HierarchicalHybridAgent
from resilient_cua.config import AgentConfig
from resilient_cua.evaluation import aggregate
from resilient_cua.models import ActionType, DOMNode, Rect, Task, TaskStep
from resilient_cua.perception import AnchorCache, DOMTransducer
from resilient_cua.reasoning import OracleVLM
from resilient_cua.simulator import DriftSchedule, DriftType, EnterpriseUISimulator


class ArchitectureTests(unittest.TestCase):
    def test_deliberative_recovery_receives_current_world_model(self):
        class RecordingReasoner:
            last_latency_ms = 1.0

            def __init__(self):
                self.world_model = None

            def reason(self, observation, step, *, world_model=None):
                self.world_model = world_model
                return OracleVLM().reason(
                    observation,
                    step,
                    world_model=world_model,
                )

        reasoner = RecordingReasoner()
        task = Task("one", (TaskStep("submit", ActionType.CLICK),))
        result = HierarchicalHybridAgent(reasoner=reasoner).run(
            EnterpriseUISimulator(DriftSchedule(probability=0.0)),
            task,
        )

        self.assertTrue(result.success)
        self.assertIsNotNone(reasoner.world_model)
        self.assertTrue(reasoner.world_model.scene_graph.entities)

    def test_visual_anchor_is_required_by_default(self):
        config = AgentConfig()
        self.assertTrue(config.require_visual_anchor_for_fast_path)

        task = Task("one", (TaskStep("submit", ActionType.CLICK),))
        result = HierarchicalHybridAgent(config).run(
            EnterpriseUISimulator(DriftSchedule(probability=0.0)),
            task,
        )

        self.assertTrue(result.success)
        self.assertEqual(result.traces[0].path, "deliberate")

    def test_structural_only_reflex_requires_explicit_ablation(self):
        config = AgentConfig(
            confidence_threshold=0.25,
            require_visual_anchor_for_fast_path=False,
        )
        task = Task("one", (TaskStep("submit", ActionType.CLICK),))
        result = HierarchicalHybridAgent(config).run(
            EnterpriseUISimulator(DriftSchedule(probability=0.0)),
            task,
        )

        self.assertTrue(result.success)
        self.assertEqual(result.traces[0].path, "fast_path")

    def test_dom_transduction_prunes_noninteractive_nodes(self):
        nodes = (
            DOMNode("x", "div", "generic", "Noise", Rect(0, 0, 10, 10)),
            DOMNode("submit-v2", "button", "button", "Submit", Rect(10, 10, 50, 20)),
        )
        pam = DOMTransducer().transduce(nodes, "submit")
        self.assertEqual(len(pam), 1)
        self.assertEqual(pam[0].name, "Submit")
        self.assertGreaterEqual(pam[0].structural_confidence, 0.9)

    def test_template_cache_tracks_relocation(self):
        cache = AnchorCache(AgentConfig(template_search_radius=30))
        image = np.zeros((80, 100, 3), dtype=np.uint8)
        image[20:35, 30:50] = 180
        image[24:31, 37:41] = 255
        cache.learn("target", image, Rect(30, 20, 20, 15))
        moved = np.zeros_like(image)
        moved[27:42, 39:59] = 180
        moved[31:38, 46:50] = 255
        match = cache.locate("target", moved)
        self.assertGreater(match.confidence, 0.95)
        self.assertAlmostEqual(match.bounds.center[0], 49, delta=2)
        self.assertAlmostEqual(match.bounds.center[1], 34, delta=2)

    def test_contextual_anchor_distinguishes_identical_reordered_fields(self):
        config = AgentConfig(template_search_radius=55, template_padding=0)
        cache = AnchorCache(config)
        image = np.full((100, 180, 3), 255, dtype=np.uint8)
        target = Rect(90, 18, 55, 18)
        # Two identical textbox bodies with different label-like pixel marks.
        image[18:36, 90:145] = 180
        image[56:74, 90:145] = 180
        image[22:31, 20:28] = 20
        image[22:25, 28:52] = 20
        image[60:69, 20:28] = 20
        image[66:69, 28:58] = 20
        learned = cache.learn(
            "order.customer",
            image,
            target,
            context_bounds=Rect(15, 14, 130, 26),
            mask_action_interior=True,
        )
        self.assertIsNotNone(learned)

        swapped = np.full_like(image, 255)
        swapped[18:36, 90:145] = 180
        swapped[56:74, 90:145] = 180
        # The target's label/context moves to the second row while the old
        # position remains occupied by a visually identical textbox.
        swapped[60:69, 20:28] = 20
        swapped[60:63, 28:52] = 20
        swapped[22:31, 20:28] = 20
        swapped[28:31, 28:58] = 20

        match = cache.locate("order.customer", swapped)

        self.assertGreater(match.confidence, 0.95)
        self.assertEqual(match.bounds, Rect(90, 56, 55, 18))

    def test_large_relocation_exceeds_bounded_anchor_search(self):
        config = AgentConfig(
            confidence_threshold=0.9,
            template_search_radius=20,
            template_padding=0,
        )
        cache = AnchorCache(config)
        original = np.full((130, 260, 3), 250, dtype=np.uint8)
        field = Rect(70, 20, 80, 22)
        original[20:42, 70:150] = 170
        original[22:40, 72:148] = 245
        original[24:34, 20:28] = 20
        original[24:27, 28:55] = 20
        cache.learn(
            "invoice.vendor",
            original,
            field,
            context_bounds=Rect(15, 16, 135, 30),
            mask_action_interior=True,
        )

        moved = np.full_like(original, 250)
        moved_field = Rect(155, 88, 80, 22)
        moved[88:110, 155:235] = 170
        moved[90:108, 157:233] = 245
        moved[92:102, 105:113] = 20
        moved[92:95, 113:140] = 20

        without_hint = cache.locate("invoice.vendor", moved)
        self.assertLess(without_hint.confidence, config.confidence_threshold)

    def test_type_anchor_ignores_blinking_content_inside_contextual_field(self):
        config = AgentConfig(template_padding=0)
        cache = AnchorCache(config)
        field = Rect(80, 20, 70, 22)
        learned_image = np.full((70, 180, 3), 250, dtype=np.uint8)
        learned_image[20:42, 80:150] = 170
        learned_image[22:40, 82:148] = 245
        learned_image[24:38, 140:142] = 10  # focused caret
        learned_image[25:35, 20:28] = 20   # stable label context
        learned = cache.learn(
            "order.customer",
            learned_image,
            field,
            context_bounds=Rect(15, 16, 135, 30),
            mask_action_interior=True,
            require_semantic_context=True,
        )
        self.assertIsNotNone(learned)

        replay = learned_image.copy()
        replay[22:40, 82:148] = 245
        replay[27:35, 110:132] = 30  # different rendered value, no caret

        match = cache.locate("order.customer", replay)

        self.assertEqual(match.bounds, field)
        self.assertGreater(match.confidence, 0.99)

    def test_type_anchor_rejects_identical_field_when_label_context_changes(self):
        config = AgentConfig(confidence_threshold=0.9, template_padding=0)
        cache = AnchorCache(config)
        field = Rect(80, 20, 70, 22)
        learned_image = np.full((70, 180, 3), 250, dtype=np.uint8)
        learned_image[20:42, 80:150] = 170
        learned_image[22:40, 82:148] = 245
        # First label has a top horizontal stroke.
        learned_image[24:34, 20:28] = 20
        learned_image[24:27, 28:54] = 20
        learned = cache.learn(
            "order.line.quantity",
            learned_image,
            field,
            context_bounds=Rect(15, 16, 135, 30),
            mask_action_interior=True,
            require_semantic_context=True,
        )
        self.assertIsNotNone(learned)

        changed = learned_image.copy()
        changed[20:38, 15:60] = 250
        # Same textbox, but a materially different label glyph pattern.
        changed[24:34, 46:54] = 20
        changed[31:34, 20:46] = 20

        match = cache.locate("order.line.quantity", changed)

        self.assertLess(match.confidence, config.confidence_threshold)

    def test_type_anchor_without_context_cannot_use_identical_textbox_frame(self):
        config = AgentConfig(template_padding=8)
        cache = AnchorCache(config)
        image = np.full((70, 180, 3), 250, dtype=np.uint8)
        field = Rect(80, 20, 70, 22)
        image[20:42, 80:150] = 170
        image[22:40, 82:148] = 245
        learned = cache.learn(
            "order.line.quantity",
            image,
            field,
            mask_action_interior=True,
            require_semantic_context=True,
        )
        self.assertIsNotNone(learned)

        match = cache.locate("order.line.quantity", image)

        self.assertEqual(match.confidence, 0.0)

    def test_template_cache_checks_last_verified_location_before_search(self):
        class DirectOnlyCache(AnchorCache):
            @classmethod
            def _match(cls, region, template):
                raise AssertionError("regional search should not run")

        cache = DirectOnlyCache(AgentConfig())
        image = np.zeros((80, 100, 3), dtype=np.uint8)
        image[20:35, 30:50] = 180
        image[24:31, 37:41] = 255
        expected = Rect(30, 20, 20, 15)
        cache.learn("target", image, expected)

        match = cache.locate("target", image.copy())

        self.assertEqual(match.bounds, expected)
        self.assertGreater(match.confidence, 0.99)
        self.assertEqual(match.method, "cached-template-direct")

    def test_hybrid_recovers_from_popup(self):
        task = Task(
            "test",
            (TaskStep("vendor", ActionType.TYPE, "ACME"), TaskStep("submit", ActionType.CLICK)),
        )
        environment = EnterpriseUISimulator(
            DriftSchedule(probability=0.5, types=(DriftType.POPUP,))
        )
        result = HierarchicalHybridAgent(AgentConfig(max_steps=12)).run(environment, task, seed=1)
        self.assertTrue(result.success)
        self.assertTrue(any(trace.action.target_id == "dismiss popup" for trace in result.traces))

    def test_metrics_match_definitions(self):
        task = Task("one", (TaskStep("submit", ActionType.CLICK),))
        result = HierarchicalHybridAgent().run(
            EnterpriseUISimulator(DriftSchedule(probability=0.0)), task
        )
        metrics = aggregate([result])
        self.assertEqual(metrics.episodes, 1)
        self.assertEqual(metrics.task_success_rate, 1.0)
        self.assertGreater(metrics.amortized_latency_ms, 0)


if __name__ == "__main__":
    unittest.main()
