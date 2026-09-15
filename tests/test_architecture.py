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
