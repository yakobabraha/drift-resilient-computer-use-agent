"""Research prototype for resilient computer-use agents."""

from .affordance_integration import (
    AffordanceIntegrationResult,
    EdgeBasedUIObjectDetector,
    HybridAffordanceIntegrator,
    IntegratedAffordance,
    Percept,
    PerceptionSensor,
    PerceptModality,
    SensorFailure,
    StructuralPerceptionSensor,
    TesseractOCRSensor,
)
from .agent import ActionDecision, HierarchicalHybridAgent, PureVLMPolicy
from .config import AgentConfig
from .execution import ExecutionCoordinator, PlanExecutionResult, PlanExecutionTrace
from .hierarchy import HierarchyNodeKind, UIHierarchy, VisualHierarchySynthesizer
from .invoice_planner import InvoicePlanner
from .models import Action, ActionType, GroundingRepair, Rect, Task
from .planning import Condition, ConditionKind, EntityQuery, Goal, Plan, PlanStep, Planner
from .reasoning import OpenAIVisionReasoner
from .scene_graph import SemanticSceneGraph, SemanticSceneGraphBuilder
from .world_model import StructuralMediator, StructuralWorldModel

__all__ = [
    "Action",
    "ActionDecision",
    "ActionType",
    "AffordanceIntegrationResult",
    "AgentConfig",
    "EdgeBasedUIObjectDetector",
    "HierarchicalHybridAgent",
    "HierarchyNodeKind",
    "HybridAffordanceIntegrator",
    "InvoicePlanner",
    "IntegratedAffordance",
    "OpenAIVisionReasoner",
    "Condition",
    "ConditionKind",
    "EntityQuery",
    "ExecutionCoordinator",
    "Goal",
    "GroundingRepair",
    "Plan",
    "PlanExecutionResult",
    "PlanExecutionTrace",
    "PlanStep",
    "Planner",
    "Percept",
    "PerceptionSensor",
    "PerceptModality",
    "PureVLMPolicy",
    "Rect",
    "SemanticSceneGraph",
    "SemanticSceneGraphBuilder",
    "SensorFailure",
    "StructuralMediator",
    "StructuralPerceptionSensor",
    "StructuralWorldModel",
    "Task",
    "TesseractOCRSensor",
    "UIHierarchy",
    "VisualHierarchySynthesizer",
]
