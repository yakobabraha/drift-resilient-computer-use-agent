"""Research prototype for resilient computer-use agents."""

from .active_perception import (
    ActivePerceptionConfig,
    ActivePerceptionDecision,
    ActivePerceptionPolicy,
)
from .action_monitor import ActionEvidence, ActionMonitor, ActionMonitorConfig
from .access_environment import (
    AccessDatabaseReader,
    AccessDesktopEnvironment,
    NorthwindCustomerEnvironment,
    NorthwindCustomerPlanner,
)
from .access_drift import AccessDriftConfig, AccessDriftType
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
    PlannerContextSpec,
    PlannerConditionSpec,
)
from .hierarchy import HierarchyNodeKind, UIHierarchy, VisualHierarchySynthesizer
from .invoice_planner import InvoicePlanner
from .models import Action, ActionType, GroundingRepair, Rect, Task
from .northwind_order import (
    NorthwindOrderEnvironment,
    NorthwindOrderEvaluation,
    NorthwindOrderEvaluator,
    NorthwindOrderFieldLayout,
    NorthwindOrderPlanner,
    NorthwindOrderRequest,
)
from .planning import (
    Condition,
    ConditionKind,
    ContextQuery,
    EntityQuery,
    Goal,
    Plan,
    PlanStep,
    Planner,
)
from .reasoning import OpenAIVisionReasoner
from .scene_graph import SemanticSceneGraph, SemanticSceneGraphBuilder
from .semantic_grounding import SemanticEntityMatch, SemanticEntityResolver
from .world_model import StructuralMediator, StructuralWorldModel

__all__ = [
    "AccessDriftConfig",
    "AccessDriftType",
    "AccessDatabaseReader",
    "AccessDesktopEnvironment",
    "GeneralPlanDecision",
    "GeneralPlanStepSpec",
    "GeneralPlannerConfig",
    "GeneralPlanningError",
    "GeneralPlanValidator",
    "NaturalLanguageGoalInterpreter",
    "NorthwindCustomerEnvironment",
    "NorthwindCustomerPlanner",
    "NorthwindOrderEnvironment",
    "NorthwindOrderEvaluation",
    "NorthwindOrderEvaluator",
    "NorthwindOrderFieldLayout",
    "NorthwindOrderPlanner",
    "NorthwindOrderRequest",
    "OpenAIGeneralPlanner",
    "PlannerContextSpec",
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
    "ContextQuery",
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
    "SemanticEntityMatch",
    "SemanticEntityResolver",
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
