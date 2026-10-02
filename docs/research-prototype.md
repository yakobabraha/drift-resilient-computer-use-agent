# Resilient CUA research prototype

This repository implements the architecture proposed in the thesis
“Mitigating UI Drift: Implementing Hierarchical Hybrid Architectures for
Resilient Computer Use Agents.”

The implementation extends the structured-perception patterns in Gidey et al.
(2025), *Affordance Representation and Recognition for Autonomous Agents*:

- `HybridAffordanceIntegrator` runs visual, OCR, and optional DOM/UIA sensors
  behind a normalized uncertainty-aware affordance boundary.
- `DOMTransducer` ranks those normalized affordances for a semantic target.
- `AnchorCache` learns visual templates after successful deliberate actions and
  relocates them cheaply on later workflow runs; failed reflexes invalidate
  stale entries and verified supervisor repairs create a new version.
- `HybridPerception` fuses structural and visual confidence.
- `HierarchicalHybridAgent` uses the fast path above threshold τ, falls back to
  a deliberative VLM adapter below τ, and re-anchors after recovery.
- `EnterpriseUISimulator` injects relocation, style, DOM-ID, and popup drift.
- `evaluation` reports TSR, ASR under perturbation, amortized action latency,
  and fallback rate against a pure-VLM baseline.

## Run

The project requires Python 3.11+ and NumPy.

```powershell
python -m pytest tests -q
```

The synthetic simulator remains a deterministic unit-test fixture. The public
`resilient-cua` command runs the real general planning and execution pipeline.

## Real browser backend

`resilient_cua.playwright_environment.PlaywrightEnvironment` implements the
same synchronous `Environment` protocol as the simulator. Its observation is
grounded in a real Chromium viewport: a PNG screenshot and a compact set of
visible interactive DOM elements with accessible names and bounding boxes.
Actions are executed at viewport coordinates, and typing is verified against
the live control value. A task can configure a completion selector/text or a
custom completion callback for application-level validation.

```python
environment = PlaywrightEnvironment(
    "demos/test_page.html",
    headless=True,
    completion_selector="#status",
    completion_text="Success",
)
```

The environment intentionally does not expose simulator `ground_truth` in its
metadata. Until a real deliberative reasoner is added, the included smoke demo
uses a low bootstrap threshold so that an exact structural match can take the
first fast-path action.

### Controlled invoice application

`demos/invoice_app.html` is the first real-browser benchmark fixture. It is a
self-contained invoice-entry application with deterministic drift configured
through its URL:

```text
invoice_app.html?drift=relocation&seed=42&intensity=2
invoice_app.html?drift=popup,dom-id&seed=17&intensity=1
```

Relocation changes the grid order, style changes visual templates, DOM-ID drift
replaces identifiers while preserving accessible labels, popup adds a blocking
dialog, async delays the controls, and distractor adds a similar but incorrect
submission button. Label drift changes the accessible semantics and is kept as
a deliberate challenge for the real VLM fallback. The application exposes
only normal browser state plus a final submitted payload for evaluator tests;
the agent observation does not contain ground-truth target coordinates.

### Hybrid-agent connection

The historical `demos/archive/run_invoice_hybrid.py` runner connected the
`HierarchicalHybridAgent` against the real browser environment and printed the
standard `StepTrace` records. `OpenAIVisionReasoner` replaced the simulator
oracle on this real-browser path. It uses the Responses API with the viewport
screenshot and a compact DOM/accessibility summary, and requests a typed
`VisionDecision` rather than free-form text.

The decision contains an action, an observed node ID (or visual coordinate
fallback), whether the action advances the current task step, confidence, and
a short rationale. Local code resolves node IDs to coordinates, validates
coordinates, and always takes TYPE values from `TaskStep`. The probabilistic
model locates and interprets the control, while the deterministic controller
owns the workflow data.

Popup dismissal uses `advances_task=false`, async loading produces `WAIT`, and
renamed controls keep the stable task target while recording their
`observed_target`. Successful deliberate actions seed the visual anchor from
the actual selected DOM node, allowing subsequent episodes to return to the
fast path. Actual API latency and token totals are recorded. The old
`OracleVLM` remains only as a deterministic simulator fixture.

`--offline-bootstrap` retains the API-free milestone with threshold `0.25` and
stable-semantic drift modes. The online default uses the thesis threshold
`0.72` and requires `OPENAI_API_KEY`.

## Production integration

Two narrow interfaces isolate real systems:

1. Implement `Environment` with a browser/desktop backend that returns a
   screenshot and DOM or accessibility nodes and executes `Action` objects.
2. `OpenAIVisionReasoner` implements `DeliberativeReasoner` with an OpenAI
   image-capable model; alternative VLMs can implement the same boundary.

No policy code needs to change.

## Hybrid affordance integration

The perceptual-arbiter pattern is implemented in
`affordance_integration.py`. Every sensor emits the same `Percept` contract:
modality, bounds, confidence, source, optional role/text, enabled state, and
structural metadata. Sensor calls execute concurrently. A failing OCR or visual
sensor becomes a `SensorFailure` while healthy streams continue.

The default visual stream is `EdgeBasedUIObjectDetector`. It reads screenshot
pixels only and identifies closed rectangular edge components. A full-resolution
parallel-line pass preserves thin native textbox borders that would disappear
during screenshot down-sampling. It is a small, deterministic baseline whose
interface can later be replaced by a learned UI detector without changing
downstream components. `TesseractOCRSensor` consumes
real word-level TSV output when the Tesseract executable is installed.
`StructuralPerceptionSensor` adapts DOM or Windows UIA observations as an
optional third modality.

Fusion aligns percepts using overlap, containment, and relative size. Combined
affordances retain all contributing sources and source IDs. Contradictory
specific roles or contradictory OCR/accessibility text produce named conflict
flags and a confidence penalty, causing the existing threshold connector to
route uncertain actions to supervision. A generic visual rectangle without
structural evidence is actionable only when an independent OCR percept verifies
text in the same geometry. A visually verified input frame may enter the graph
as an uncertain textbox so that hierarchy synthesis can relate it to a nearby
label; its uncertainty prevents blind fast-path use. OCR without object evidence
remains an uncertain, non-interactive label.

The integration result is cached only for the exact immutable observation
instance. `HybridPerception` uses it for target grounding and
`StructuralMediator` uses the same result to build the hierarchy and Scene
Graph. This prevents the Reflex and Structural loops from reasoning over
different interpretations of one frame.

## VLM-to-anchor self-healing

`GroundingRepair` is the explicit hand-off contract from System 2 to System 1.
For an advancing action, `OpenAIVisionReasoner` records the stable target,
observed target, VLM confidence, source, and target bounds. Selecting a supplied
DOM/UIA node yields exact local bounds. A raw visual selection carries an
explicit bounding box; if one is unavailable, the adapter resolves the
smallest local element at the click point or creates a bounded local crop.

The repair is not trusted merely because the VLM returned it. The execution
coordinator first performs the action, rebuilds the world model, and evaluates
the step's postconditions. Only a verified state transition commits the crop
to the anchor cache. Because the grounding evidence is attached to the action,
this commit no longer depends on the original `EntityQuery` resolving before
execution.

Conversely, a fast cached action that fails or does not produce its declared
postcondition invalidates the stale entry before the next supervisory attempt.
The repaired entry retains a monotonically increasing per-target version and
records confidence, provenance, observation count, and update time. Execution
traces expose whether an attempt invalidated or updated an anchor and the
resulting version.

A high-confidence visual-only cache match is treated as the complete System-1
signal and can cross threshold tau without structural support. Structural-only
grounding remains conservatively weighted. Explicit NPZ save/load methods use
`allow_pickle=False` and preserve templates, metadata, version ledgers, and
outstanding invalidation reasons, enabling controlled cold-cache and warm-cache studies.

## Visual hierarchy and semantic scene graph

The structural mediation layer now implements the third and fourth pattern
boundaries from the reference architecture. Browser observations include both
interactive controls and compact structural nodes such as forms, field groups,
labels, dialogs, and status regions. `VisualHierarchySynthesizer` converts the
normalized affordance output into a parent-child tree. It uses explicit
ancestry when a structural sensor supplies it and geometric containment
otherwise. It then applies proximity, horizontal alignment, and common-parent
rules to synthesize `field_group` nodes from label/input pairs and indexed
`row` nodes from aligned field groups. These inferred nodes carry their
grouping rule and confidence as explicit evidence.

`SemanticSceneGraphBuilder` then creates a separate static world model for the
observation. Its entities preserve role, semantic name, bounds, enabled state,
and source attributes. Its relations currently cover hierarchy (`contains`),
semantics (`labels`), function (`submits`, `blocks`), and spatial constraints
(`above`, `left_of`). Queries support ordered contextual paths and row ordinals,
such as "Product ID textbox within row 1 of Order line," and propagate a modal
form blocker to contained controls.

`StructuralMediator` owns this analyze step, and `HierarchicalHybridAgent`
stores the latest immutable snapshot in `world_model`. A target with a modal
blocker is inhibited from entering the fast path and is routed to the
supervisor. The world model is deliberately planner-ready, not a hidden
planner. The explicit goal, planning, and execution layers are described below.

## Goal and application-independent planning model

The deliberative layer now has explicit, domain-neutral planning contracts:
`Goal`, `EntityQuery`, `Condition`, `PlanStep`, and `Plan`. An `EntityQuery`
separates stable semantic intent (for example, `Vendor`) from observable graph
constraints (for example, a textbox whose form name is `vendor` within
`invoice-form`). This allows UI labels to drift without rewriting the business
goal.

Preconditions and postconditions are executable predicates over the scene
graph. The initial condition vocabulary covers entity existence, absence,
enabled state, modal blocking, literal and localized-numeric property equality,
and semantic status text.
This makes the plan auditable and prepares the execution monitor to distinguish
grounding failure from failed state transition.

The main path no longer requires an application schema. A
`NaturalLanguageGoalInterpreter` preserves the user's exact instruction, and
`OpenAIGeneralPlanner` consumes that goal together with the current graph and
bounded execution evidence. It proposes a complete ordered sequence of
semantic `click` and `type` steps, or claims completion with explicit graph
conditions. Each step has a canonical semantic identity that remains stable
when the observed label or runtime element ID drifts.

The model output crosses a local `GeneralPlanValidator`. The validator rejects
invented entity IDs, identity-masked Access IDs, disabled targets, typed values
absent from the authorized goal, actions without observable postconditions,
postconditions already true before execution, and unsupported completion
claims. Planner output can express semantic ancestor contexts and row ordinals,
which become `ContextQuery` constraints rather than transient coordinates.
Rejected proposals may be corrected, but cannot reach the controller. The
high-level planner never returns pixels, hover, scroll, or wait; grounding and
active perception remain independent architectural layers.

`InvoicePlanner` remains only as a deterministic experimental baseline. Given
`INVOICE_GOAL`, it omits already-satisfied fields and produces the remaining
entry steps plus submission. The legacy `INVOICE_TASK` path also remains for
regression compatibility. A real-browser integration test completes the same
fixture through the general planner without importing either invoice-specific
component.

The Access instruction-only experiment uses the same general path. The
Northwind module prepares a disposable visible form but supplies neither a
structured request nor an agent-visible database-state node. The agent receives
an empty-parameter natural-language `Goal` and the synthesized UI graph. A
separate evaluator reads the durable order only after the episode, maintaining
a strict separation between agent evidence and benchmark ground truth.

## Execution coordinator and state-transition verification

`ExecutionCoordinator` implements the closed control loop between planning and
the existing hybrid controller. It stores the initial whole plan and executes
its current first step. Preconditions are evaluated against the latest graph
before grounding.
If they fail, the supervisor may dismiss a blocker or wait for asynchronous UI
state without incorrectly advancing the plan.

After every action, `ActionMonitor` records three independent evidence
channels: command delivery from the environment, visible pixel response in a
padded target crop or the complete screenshot, and semantic postcondition
success in the rebuilt Scene Graph. Advancing actions are re-observed for a
bounded number of samples when rendering is delayed. Progress is accepted only
when all three channels agree, and only that accepted transition may update a
visual anchor.

Failures are classified as command delivery, missing visual response, or
wrong semantic effect. This distinguishes a frozen or incorrect remote session
from a click that changed the UI but produced the wrong result. A rejected
fast-path action is routed through recovery instead of being repeated
indefinitely.

Before supervisory escalation, `ActivePerceptionPolicy` may issue a bounded
epistemic action. An uncertain, conflicting, or semantically renamed
affordance is hovered once to reveal tooltips or hover state. A missing target
causes scrolling only when viewport metadata confirms additional content, and
an explicit loading state causes wait/re-observe. Modal blockers inhibit this
local policy and remain a supervisor responsibility.

Epistemic actions never advance the plan or modify visual anchors. Their new
observation is analyzed against the same stored semantic step.
`information_gain_observed` records whether command delivery produced a visible
change, independently of the still-unsatisfied business postcondition. The
attempt budget prevents unproductive hover, scroll, or wait loops and restores
the VLM fallback when uncertainty remains.

After a verified transition, the coordinator advances the stored plan locally;
it does not spend another System-2 call. The planner is called again only after
repeated execution failure or when all planned steps finish without satisfying
the declared goal conditions. The coordinator feeds accepted, rejected, and
epistemic evidence into that exception context and resets bounded history at
each episode. Preconditions and postconditions still prevent later actions
from being accepted against stale state. The resulting trace records plan
revision, precondition status, controller path, command delivery, target and
screen change scores, semantic effect, monitor sampling and latency, failure
category, and decision latency for every attempt.

## Batch invoice orchestration

Batch processing is implemented above the general execution architecture,
rather than inside perception or grounding. A validated CSV row becomes an
independent invoice `Goal`, `InvoicePlanner` creates one complete semantic plan
for it, and `ExecutionCoordinator` verifies every transition. The browser task
is reset between rows, while the controller and visual-anchor cache remain
alive for the entire batch. This preserves task isolation while amortizing
grounding across repeated workflows.

The batch boundary validates all rows before UI mutation, rejects duplicate
vendor/invoice-number pairs, and records a per-row result so one runtime
failure need not discard later work. Batch success rate, per-invoice wall-clock
latency, fallback calls, and warm-anchor versions are available as experimental
measurements. This domain adapter supplies structured business data; it does
not change the reusable hierarchy, scene graph, monitor, or reflex/supervisor
layers.

The optimized batch path implements confidence-directed sensing. A warm anchor
is compared once at its last verified location; only a mismatch triggers
vectorized regional normalized cross-correlation. When Playwright supplies a
healthy structural tree, expensive full-screen object detection is suspended,
but cached visual grounding remains fused with that structure. DOM/UIA absence
automatically restores the complete sensor set. The Action Monitor still uses
an exact target crop and semantic postcondition, while its secondary global
pixel signal is regularly sampled rather than converted at full resolution.
Fixed action delays are disabled for this synchronous controlled application;
bounded monitor observations remain responsible for delayed state changes.

This reduced the measured fixed-seed warm invoice time from approximately 6.2
seconds to 0.87--0.90 seconds on the development host without removing any of
the three acceptance signals. The cold first invoice still includes browser
startup and anchor acquisition and must be reported separately.

The in-memory cache persists across episodes when the same agent instance is
reused, and can now be explicitly saved and restored across processes. Episode
zero bootstraps anchors through the VLM; later episodes amortize that cost. Use
fixed seeds and report the drift distribution, threshold tau, warm-up count,
cache provenance, and confidence weights with every result.

The included deterministic `OracleVLM` is an experimental control, not a model
of real-world VLM accuracy. Replace it before drawing empirical conclusions
about model quality.
