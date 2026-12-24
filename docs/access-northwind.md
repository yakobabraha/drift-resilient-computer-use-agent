# Microsoft Access Northwind experiment

This experiment connects the resilient CUA architecture to the real Microsoft
Access desktop application and a user-supplied compatible Northwind database.
The original thesis database is not distributed with this release. The source
database is never edited in place.

## What is implemented

The implementation has three intentionally separate layers:

1. `AccessDesktopEnvironment` is application-independent. It launches Access
   on a disposable database copy, captures the Access window, converts UI
   Automation controls into normalized `DOMNode` observations, and executes
   coordinate-based mouse and keyboard actions.
2. `NorthwindOrderEnvironment` is a controlled UI fixture. It converts
   the legacy `.mdb` to a disposable `.accdb`, creates a bound `Orders` form
   containing a bound `Order Details` subform, and opens it. In the general
   experiment it receives no order request and publishes no database-state
   node to the agent.
3. The agent path uses `NaturalLanguageGoalInterpreter` and
   `OpenAIGeneralPlanner`. The planner receives only the instruction and the
   synthesized Semantic Scene Graph. `NorthwindOrderEvaluator` runs privately
   after execution and never contributes entities, conditions, or values to
   the agent.

The instruction-only demo is an **unknown-interface benchmark**. Before observations
reach the agent, Access input names, automation IDs, and parent hints are
masked (`Input 8`, `Input 9`, and so on). Local validation rejects attempts by
the model planner to use those opaque IDs. It must request a semantic role and
a context path, for example "Customer ID textbox within Order entry" or
"Product ID textbox within row 1 of Order line."

Perception now combines three independent streams in parallel. Windows UI
Automation contributes control roles and coarse bounds;
`EdgeBasedUIObjectDetector` finds thin rectangular input frames directly in
screenshot pixels; and the local neural `RapidOCRSensor` detects text lines,
their pixel boxes, and recognition confidence from the same screenshot without
reading UIA names. The arbiter geometrically aligns these percepts, retains
their source provenance, and lowers confidence when their roles or text
disagree. This is the paper's Hybrid Affordance Integration pattern;
`--structural-only` disables both pixel streams for an ablation run.

The local edge detector is the reproducible lightweight UI-object baseline.
For custom/icon-heavy applications, `OmniParserUIObjectDetector` implements an
optional learned detector client. It calls OmniParser with its internal OCR
disabled so UI-object localization and OCR remain independent evidence streams.

`VisualHierarchySynthesizer` then applies general Gestalt-style rules. A text
label and compatible input on the same horizontal band become a `field_group`;
labels just above an input are also supported. Horizontally aligned field
groups under a common container become an indexed `row`. Thus the real detail
controls are represented as `Product ID -> Row 1 -> Order line -> Order Entry`,
even though Access exposes the detail subform only as a generic group.
`SemanticEntityResolver` follows that ancestry, rejects close ambiguous
matches rather than choosing the first textbox, and records the grounding
source, evidence path, and confidence in every `PlanExecutionTrace`.

Every value is entered through the visible Access controls. `ActionMonitor`
uses new screenshots and Scene Graph properties to verify visible reaction and
semantic postconditions before a step is accepted or an anchor is learned.
Numeric postconditions tolerate localized formats such as `18,00 €`. Only
after the episode, the private evaluator reads the durable database row and
compares it with benchmark-owned expectations.

## Run it

Requirements:

- Windows with Microsoft Access installed;
- a compatible Northwind MDB database supplied via `--database`; and
- the optional desktop and local perception dependencies.

Install them into the repository virtual environment:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[access,perception,test]"
```

Set `OPENAI_API_KEY` for the general planner and vision recovery controller.
The instruction and synthesized UI representation are sent to the configured
OpenAI model by the instruction-only demo.

### Instruction-only general agent

This is the primary architecture experiment. There is no `NorthwindOrderRequest`
or `NorthwindOrderPlanner` in the agent path:

```powershell
.venv\Scripts\python.exe demos\run_general_access_agent.py `
  --database "C:\path\to\Northwind.MDB" `
  --customer ALFKI --employee 7 --shipper 3 `
  --product 42 --quantity 27 --unit-price 37
```

These parameters generate both the natural-language instruction and a separate
private oracle. The oracle is deliberately not included in the `Goal`, planner
context, environment observations, or action monitor. `--instruction` and
`--expected-order-json` remain available as explicit overrides.

### Deterministic Access drift

The same controlled form can be perturbed without changing the agent:

```powershell
.venv\Scripts\python.exe demos\run_general_access_agent.py `
  --database "C:\path\to\Northwind.MDB" `
  --visual-only `
  --episodes 4 `
  --drift relocation,label,column-reorder `
  --drift-from-episode 3 `
  --drift-seed 17 `
  --drift-intensity 1 `
  --customer ALFKI --employee 7 --shipper 3 `
  --product 42 --quantity 27 --unit-price 37
```

This is the recommended four-episode Adaptive Visual Anchoring experiment. One
controller, validated plan, and anchor cache are retained while the disposable
Access application is reset for each order:

1. Episode 1 is stable and starts with a cold cache. Every task action must use
   the supervisor, and only verified actions create version-1 anchors.
2. Episode 2 repeats the stable layout and demonstrates plan/anchor fast-path
   reuse without VLM action grounding.
3. Episode 3 applies the configured drift. A cached match below `tau = 0.90`
   cannot enter the reflex path; the supervisor repairs the grounding and the
   accepted action writes the next anchor version.
4. Episode 4 repeats the drifted layout. The repaired anchors should now enter
   the fast path without new VLM action-grounding calls.

The trace prints fused confidence, visual-anchor confidence, grounding path,
monitor latency, total VLM supervisor calls, and the subset caused by a
rejected action. Initial deliberate grounding is therefore no longer
mislabelled as recovery. A `fast_path` line is valid in this experiment only
when `anchor-confidence >= 0.900`.

At startup the runner prints the active sensor ensemble. The normal local mode
must show:

```text
Perception sensors: dom-uia + edge-ui-detector + rapidocr (parallel)
```

To use a separately deployed learned OmniParser service instead of the edge
baseline, install the client extra and provide its endpoint:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[omniparser]"
.venv\Scripts\python.exe demos\run_general_access_agent.py `
  --database "C:\path\to\Northwind.MDB" `
  --ui-detector omniparser `
  --omniparser-endpoint "http://127.0.0.1:7861" `
  --drift relocation,label,column-reorder
```

The supported modes are:

- `relocation`: shifts complete label/editor groups to new coordinates;
- `label`: changes both visible labels and accessible control descriptions;
- `column-reorder`: deterministically permutes the detail-field columns;
- `extra-row`: adds a disabled historical line with the same field semantics;
- `resize`: changes editor widths while retaining their semantic bindings; and
- `all`: enables every mode.

Modes can be comma-separated. A seed and intensity reproduce exactly the same
field positions, labels, and column order. The environment includes
`perturbed`, `drift_modes`, `drift_seed`, and `drift_intensity` in observation
metadata so the evaluator can calculate perturbation-specific action success.

### Deterministic comparison baseline

The older runner retains `NorthwindOrderPlanner` and an agent-visible database
state node for a reproducible non-LLM planning baseline:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[access,test]"
.venv\Scripts\python.exe demos\run_access_northwind_order.py `
  --database "C:\path\to\Northwind.MDB" `
  --customer-id ALFKI `
  --employee-id 1 `
  --shipper-id 1 `
  --product-id 1 `
  --quantity 5 `
  --unit-price 18
```

Unknown-interface and multimodal modes are defaults in both runners. For controlled
comparison, `--expose-control-identity` reveals Access identifiers and
`--structural-only` disables visual frame detection.

Pass a different compatible Northwind database explicitly when needed:

```powershell
.venv\Scripts\python.exe demos\run_access_northwind_order.py `
  --database "C:\path\to\Northwind.MDB"
```

By default the working database lives in a temporary directory and is removed
when the demo closes. To retain the result for inspection, provide an explicit
disposable output path:

```powershell
.venv\Scripts\python.exe demos\run_access_northwind_order.py `
  --database "C:\path\to\Northwind.MDB" `
  --working-copy "C:\temp\northwind-agent-run.accdb"
```

That output file is overwritten from the source on every reset. Never point
`--working-copy` at an important database.

## Current scope

The contextual perception, hierarchy, general planner, executor, monitor, and
anchor cache are application-independent. Form creation and the private durable
database evaluator remain Northwind benchmark infrastructure. The controlled
task creates one order with one order line across the `Orders`
and `Order Details` tables. It validates desktop perception, hierarchy and
scene-graph grounding, whole-plan execution, resume-aware replanning, action
monitoring, database postconditions, and anchor learning in a real application.
The older one-field customer-city workflow remains available as a smaller
diagnostic baseline. Batch orders and systematic drift-matrix evaluation remain later experiments.
