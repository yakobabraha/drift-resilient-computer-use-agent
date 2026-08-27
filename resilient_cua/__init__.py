"""Research prototype for resilient computer-use agents."""

from .active_perception import (
    ActivePerceptionConfig,
    ActivePerceptionDecision,
    ActivePerceptionPolicy,
)
from .action_monitor import ActionEvidence, ActionMonitor, ActionMonitorConfig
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
from .batch_invoice import (
    InvoiceBatchEntryResult,
    InvoiceBatchInputError,
    InvoiceBatchItem,
    InvoiceBatchProcessor,
    InvoiceBatchResult,
    load_invoice_csv,
)
from .config import AgentConfig
from .execution import (
    ExecutionCoordinator,
    ExecutionObserver,
    PlanExecutionResult,
    PlanExecutionTrace,
)
from .goal_interpreter import (
    GoalInterpretationError,
    GoalInterpreter,
    InvoiceGoalSpec,
    OpenAIInvoiceGoalInterpreter,
    RuleBasedInvoiceGoalInterpreter,
)
from .general_planner import (
    GeneralPlanDecision,
    GeneralPlanStepSpec,
    GeneralPlannerConfig,
    GeneralPlanningError,
    GeneralPlanValidator,
    NaturalLanguageGoalInterpreter,
    OpenAIGeneralPlanner,
    PlannerConditionSpec,
)
from .hierarchy import HierarchyNodeKind, UIHierarchy, VisualHierarchySynthesizer
from .invoice_planner import InvoicePlanner
from .models import Action, ActionType, GroundingRepair, Rect, Task
from .planning import Condition, ConditionKind, EntityQuery, Goal, Plan, PlanStep, Planner
from .reasoning import OpenAIVisionReasoner
from .scene_graph import SemanticSceneGraph, SemanticSceneGraphBuilder
from .world_model import StructuralMediator, StructuralWorldModel

__all__ = [
    "GeneralPlanDecision",
    "GeneralPlanStepSpec",
    "GeneralPlannerConfig",
    "GeneralPlanningError",
    "GeneralPlanValidator",
    "NaturalLanguageGoalInterpreter",
    "OpenAIGeneralPlanner",
    "PlannerConditionSpec",
    "Action",
    "ActionDecision",
    "ActionEvidence",
    "ActionMonitor",
    "ActionMonitorConfig",
    "ActivePerceptionConfig",
    "ActivePerceptionDecision",
    "ActivePerceptionPolicy",
    "ActionType",
    "AffordanceIntegrationResult",
    "AgentConfig",
    "InvoiceBatchEntryResult",
    "InvoiceBatchInputError",
    "InvoiceBatchItem",
    "InvoiceBatchProcessor",
    "InvoiceBatchResult",
    "EdgeBasedUIObjectDetector",
    "HierarchicalHybridAgent",
    "HierarchyNodeKind",
    "HybridAffordanceIntegrator",
    "InvoiceGoalSpec",
    "InvoicePlanner",
    "IntegratedAffordance",
    "OpenAIInvoiceGoalInterpreter",
    "OpenAIVisionReasoner",
    "Condition",
    "ConditionKind",
    "EntityQuery",
    "ExecutionCoordinator",
    "ExecutionObserver",
    "Goal",
    "GoalInterpretationError",
    "GoalInterpreter",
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
    "RuleBasedInvoiceGoalInterpreter",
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
    "load_invoice_csv",
]
