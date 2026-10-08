"""Structural mediation boundary between perception and future planning."""

from __future__ import annotations

from dataclasses import dataclass

from .affordance_integration import (
    HybridAffordanceIntegrator,
    IntegratedAffordance,
    SensorFailure,
)
from .hierarchy import UIHierarchy, VisualHierarchySynthesizer
from .models import Observation
from .scene_graph import SemanticSceneGraph, SemanticSceneGraphBuilder


@dataclass(frozen=True)
class StructuralWorldModel:
    """Bundle an observation with its hierarchy and semantic scene graph."""
    observation_step: int
    observation_timestamp: float
    hierarchy: UIHierarchy
    scene_graph: SemanticSceneGraph
    affordances: tuple[IntegratedAffordance, ...] = ()
    perception_failures: tuple[SensorFailure, ...] = ()


class StructuralMediator:
    """Run the structural loop for one immutable observation.

    Keeping this behind a separate component lets the synchronous prototype
    move to an asynchronous structural loop later without coupling hierarchy
    or graph construction to the reflex executor.
    """

    def __init__(
        self,
        hierarchy_synthesizer: VisualHierarchySynthesizer | None = None,
        scene_graph_builder: SemanticSceneGraphBuilder | None = None,
        affordance_integrator: HybridAffordanceIntegrator | None = None,
    ) -> None:
        self.hierarchy_synthesizer = (
            hierarchy_synthesizer or VisualHierarchySynthesizer()
        )
        self.scene_graph_builder = scene_graph_builder or SemanticSceneGraphBuilder()
        self.affordance_integrator = (
            affordance_integrator or HybridAffordanceIntegrator()
        )

    def analyze(self, observation: Observation) -> StructuralWorldModel:
        """Run affordance fusion, hierarchy synthesis, and scene-graph construction for one observation."""
        integration = self.affordance_integrator.integrate(observation)
        hierarchy = self.hierarchy_synthesizer.synthesize(
            observation,
            integration.nodes,
        )
        scene_graph = self.scene_graph_builder.build(hierarchy)
        return StructuralWorldModel(
            observation_step=observation.step_index,
            observation_timestamp=observation.timestamp,
            hierarchy=hierarchy,
            scene_graph=scene_graph,
            affordances=integration.affordances,
            perception_failures=integration.failures,
        )
