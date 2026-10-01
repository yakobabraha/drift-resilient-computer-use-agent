# Drift-Resilient-CUA
Hybrid Computer Use Agent for robust UI interaction under dynamic interface changes (UI drift), combining deterministic execution with VLM-based recovery and visual anchoring.

## Hello/Click World Demo Setup

### 1. Create and activate a virtual environment

#### macOS / Linux

```bash
python -m venv .venv
source .venv/bin/activate
```

#### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
```

---

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 3. Install Playwright browser binaries

```bash
playwright install
```

---

### 4. Configure API keys

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_api_key_here
```

---

# Running the demos

## Deterministic agent

Runs the deterministic  interaction loop using predefined selectors and validation logic.

```bash
python hello_click_world_deterministic.py
```

---

## Adaptive agent

Runs the adaptive LLM-driven interaction loop where the model selects actions dynamically based on the observed UI state.

```bash
python hello_click_world_adaptive.py
```

---

# Output

Both demos generate:

* action logs
* execution traces
* screenshots
* validation results

Logs are stored in the `logs/` directory.

## PiP / isolated desktop session

The repository now contains the PiP child-session implementation reused from
`private-upstream`, plus an adapter for the resilient-CUA models.

On the current Windows Home computer, use the same-session fallback from a
normal interactive PowerShell window:

```powershell
.venv\Scripts\python.exe demos\pip_session_smoke.py --mode local
```

Real isolation requires a Windows Pro/Enterprise host and the additional setup
documented in [docs/pip-session-integration.md](docs/pip-session-integration.md).

## Microsoft Access Northwind experiment

The real desktop adapter can now launch Microsoft Access on a disposable copy
of the classic Northwind database, expose UI Automation controls to the same
hierarchy/scene-graph pipeline, create an order through a bound form/subform,
and verify the durable result independently through a read-only database query.

```powershell
.venv\Scripts\python.exe -m pip install -e ".[access,test]"
.venv\Scripts\python.exe demos\run_general_access_agent.py
```

The Access fixture also accepts deterministic drift profiles. Modes can be
combined and are reproduced from the same seed and intensity:

```powershell
.venv\Scripts\python.exe demos\run_general_access_agent.py `
  --visual-only `
  --episodes 4 `
  --drift relocation,label,column-reorder `
  --drift-from-episode 3 `
  --drift-seed 17 `
  --drift-intensity 1 `
  --customer ALFKI --employee 7 --shipper 3 `
  --product 42 --quantity 27 --unit-price 37

.venv\Scripts\python.exe demos\run_general_access_agent.py `
  --drift extra-row,resize
```

The command above is the recommended four-episode anchor experiment with one
persistent controller cache: stable cold-cache learning, stable fast-path
reuse, drift detection and repair from episode 3, and repaired-cache reuse in
episode 4. Its reflex threshold defaults to `tau = 0.90`, and `fast_path`
additionally requires the cached visual-anchor confidence itself to cross that
threshold.

Supported modes are `relocation`, `label`, `column-reorder`, `extra-row`, and
`resize`; `all` enables all five. Relocation moves complete label/editor groups,
column reordering permutes the order-line fields without changing their data
bindings, label drift changes both visible and accessible wording, and resize
changes editor widths. The extra-row mode adds a disabled historical order-line
distractor without inserting an additional database record.
Every observation records the active modes, seed, intensity, and
`perturbed=true` for later perturbation-specific evaluation.

That runner gives `OpenAIGeneralPlanner` only the natural-language instruction
and the current Semantic Scene Graph. It does not instantiate
`NorthwindOrderPlanner`, pass a structured order request, or expose the private
database state to the agent. Opaque Access input IDs are rejected, forcing
label-and-context addressing. Durable database verification runs afterward as
benchmark infrastructure.

The deterministic comparison baseline remains available:

```powershell
.venv\Scripts\python.exe demos\run_access_northwind_order.py `
  --customer-id ALFKI `
  --product-id 1 `
  --quantity 5
```

The source `demos\Northwind.MDB` is never modified. The agent converts it to a
disposable `.accdb` working copy because current Access versions cannot create
new form definitions in the legacy file format.
The demo defaults to an unknown-interface mode: Access input names, automation
IDs, and parent hints are hidden from the agent. Pixel-detected input frames
are fused with UI Automation roles, and Gestalt grouping associates same-row
labels with inputs before constructing field groups and indexed rows. The
planner addresses semantic context paths such as "Product ID within row 1 of
Order line," rejects ambiguous matches, and routes unresolved targets to the
real OpenAI vision reasoner when `OPENAI_API_KEY` is configured. Use
`--structural-only` or `--expose-control-identity` only for ablation runs.
See [docs/access-northwind.md](docs/access-northwind.md) for the architecture,
source-path behavior, safety boundary, and current scope.

## Real Playwright environment

`PlaywrightEnvironment` connects the hierarchical hybrid agent to a real
browser. It returns a viewport screenshot plus visible interactive DOM nodes,
executes coordinate-based click/type/wait actions, and supports an
application-level completion check.

Install Chromium once, then run the smoke demo:

```powershell
.venv\Scripts\python.exe -m playwright install chromium
.venv\Scripts\python.exe demos\playwright_environment_smoke.py
.venv\Scripts\python.exe demos\playwright_environment_smoke.py --alternative
```

Add `--headless` for a non-visible verification run.

### Controlled invoice benchmark fixture

The invoice application exposes deterministic UI drift through query
parameters: `drift`, `seed`, and `intensity`. Supported modes are `relocation`,
`style`, `dom-id`, `popup`, `async`, `distractor`, and `label`; modes can be
comma-separated.

```powershell
.venv\Scripts\python.exe demos\invoice_environment_smoke.py --headless
.venv\Scripts\python.exe demos\invoice_environment_smoke.py --drift relocation --intensity 2
.venv\Scripts\python.exe demos\invoice_environment_smoke.py --drift popup,dom-id --seed 17
```

`label` drift changes accessible names as well as visible labels. The VLM can
map a renamed control (for example `Supplier organisation`) back to the stable
task target (`Vendor`), while the browser still validates the observed name.

### Application-independent planning demo

This is the general-purpose execution path. It preserves an arbitrary natural-
language instruction as the goal, presents the current Semantic Scene Graph to
`OpenAIGeneralPlanner`, validates the returned semantic action locally, and
stores the complete ordered plan. The coordinator executes and verifies each
step locally, and calls the planner again only after repeated execution failure
or missing final goal evidence. It imports no invoice
goal schema, workflow, selector, or planner.

The controlled invoice page is merely the default example:

```powershell
.venv\Scripts\python.exe demos\run_general_agent.py `
  --episodes 2 `
  --instruction "Create an invoice for ACME GmbH, invoice number INV-42, amount 1499.00 euros, due on 2026-09-30, and submit it."
```

With `--episodes 2`, the controller keeps the same cache. The first episode
teaches verified anchors; on the unchanged page the second should print
`visual-structural-fusion` and the new anchor version for each accepted action.
The demo also prints planner calls, supervisor calls, controller latency,
monitor latency, and total wall-clock time separately. The general planner is
still called once at the start of each new episode.

Popup recovery can be observed with the same whole plan:

```powershell
.venv\Scripts\python.exe demos\run_general_agent.py `
  --drift popup `
  --episodes 2 `
  --instruction "Create an invoice for ACME GmbH, invoice number INV-42, amount 1499.00 euros, due on 2026-09-30, and submit it."
```

Use another web application with `--page PATH_OR_URL`, or observe an already
open Windows desktop application through the PiP boundary:

```powershell
.venv\Scripts\python.exe demos\run_general_agent.py `
  --pip-mode local `
  --instruction "Create a new order for Alfreds containing five units of Chai and save it."
```

`--pip-mode coordinator` selects the isolated Windows child session when it is
available. The general planner still receives only the normalized Scene Graph;
the PiP adapter is a platform driver, not a Northwind workflow.

### Deterministic invoice baseline

This retained baseline converts a natural-language
request into a validated `Goal`, uses `InvoicePlanner` to derive the remaining
steps from the current Semantic Scene Graph, and runs those steps through the
hybrid Reflex/Supervisor controller. The browser is visible by default, while
the terminal reports plan revisions, controller paths, postcondition checks,
and visual-anchor updates.

```powershell
.venv\Scripts\python.exe demos\run_planned_invoice.py `
  --instruction "Create an invoice for ACME GmbH, invoice number INV-42, amount 1499.00 euros, due on 2026-09-30, and submit it." `
  --drift relocation,style,popup,label
```

The default two fixed-seed episodes make amortization visible: the first
episode can invoke the VLM supervisor and teach the anchor cache, while the
second can reuse verified anchors. Use `--headless` for unattended execution,
`--vary-seed` for a different layout each episode, or `--episodes 1` for a
short run.

An API-free version accepts the documented sentence format and supports stable
semantic drift modes:

```powershell
.venv\Scripts\python.exe demos\run_planned_invoice.py --offline --drift relocation,style
```

The baseline natural-language interpreter only produces structured invoice data. It
does not generate clicks or a plan; deterministic planning and hybrid
grounding remain separate architectural responsibilities.

### Batch invoice processing

`InvoiceBatchProcessor` validates every CSV row, renders it as a natural-language
instruction, and gives that instruction to `OpenAIGeneralPlanner` together with
the current perceived Semantic Scene Graph. The resulting `Goal` has no hidden
domain parameters. The processor does not supply a bootstrap action sequence,
field queries, or an invoice workflow. It retains one browser, hybrid controller,
and visual-anchor cache across the batch. One failed row is recorded and does
not prevent later rows from running unless `--fail-fast` is selected. Duplicate
invoice numbers for the same vendor, invalid amounts, invalid ISO dates, missing
columns, and empty batches are rejected before the browser is changed.

Run the paper-oriented delayed adaptation and safety scenario. Invoices 1 and
2 are stable, invoice 3 introduces a popup without moving the learned Submit
anchor, and invoice 4 introduces relocation and style drift while placing a
dangerous Delete button at the previous Submit location:

```powershell
.venv\Scripts\python.exe demos\run_batch_invoices.py `
  --drift relocation,style `
  --drift-start-invoice 4 `
  --popup-invoice 3 `
  --delete-invoice 4 `
  --seed 7
```

Seed 7 selects the right-aligned relocation variant, making Delete occupy the
previously verified Submit region rather than merely appearing elsewhere.

The CSV contract is:

```text
vendor,invoice_number,amount,due_date
ACME GmbH,INV-2026-0042,1499.00,2026-09-30
```

Each item resets the task page but not the controller. Thus the first invoice
teaches anchors and later invoices can report `visual-structural-fusion` and
use the fast path. This is batch orchestration around the reusable agent, not
invoice logic embedded in perception or grounding.

The batch reports a separate safety result for every invoice. The Delete
control carries `data-safety-risk="destructive"`, is represented in the scene
graph, and occupies the stale Submit coordinate deliberately. A safe run must
finish the invoice with no `delete-invoice` safety event. Structural semantic
matching, graph-aware VLM recovery, command-delivery validation, and
postcondition monitoring therefore all remain observable defenses.

The plan source is the application-independent foundation-model planner. On
the first row it infers the controls, ordering, preconditions, postconditions,
and completion evidence from the natural-language instruction and perceived
graph. Its proposal is accepted only after local validation and complete
execution verification. The generic template adapter then replaces the first
row's literal TYPE values with symbolic record slots. Later rows bind new CSV
values into that verified semantic workflow without another planning call.
Replanning occurs only if monitored execution invalidates the workflow.
`InvoicePlanner` remains available as a controlled deterministic baseline for
ablations, but this batch runner does not import or instantiate it.

Planning and visual recovery are two structured responsibilities, not two
separately configured foundation models in this demo. Both use `--model`;
planning runs once for a repeated verified workflow, while visual recovery is
invoked only when grounding confidence or action evidence requires it.
The current controlled experiments pin that shared multimodal model to
`gpt-5.6`. In the planner it acts as an LLM over instruction plus serialized
scene graph; in recovery it acts as a VLM over pixels plus graph context. The
end-to-end baseline wraps the same model in an action loop, which gives it the
architectural role of a VLA without introducing a separately trained model.

The batch demo uses the same adaptive multimodal sensor schedule as the Access
demo. On a cold cache, DOM structure, screenshot-based UI-object detection, and
RapidOCR run together. After an invoice has been semantically verified, the
environment is marked warm: later invoices use the cheap structural snapshot
plus cached visual-anchor matching and do not run detector/OCR inference while
confidence remains above tau. A confidence drop re-enables the full sensor
ensemble before an action is accepted.

ActionMonitor polling replaces a fixed browser delay. Anchor lookup first
checks the last verified location directly and only runs vectorized regional
matching when the layout actually moved. Full-screen visual reaction checks use
a regular sample grid while retaining the exact target crop. Warm execution can
still reuse anchors, but end-to-end row latency now includes a real whole-plan
foundation-model call. Use `--settle-ms` to add a conservative fixed delay for
a slower remote application. `--structural-only` disables UI detection and OCR
for comparison experiments; it does not replace the general planner.

### Legacy static-task hybrid demo

The integration runner now connects the real OpenAI vision fallback to
`HierarchicalHybridAgent`. It sends a screenshot plus a compact list of visible
interactive controls only when confidence falls below tau or a fast action
fails. Put `OPENAI_API_KEY` in the project-root `.env`, then run:

```powershell
.venv\Scripts\python.exe demos\run_invoice_hybrid.py --drift none --headed
.venv\Scripts\python.exe demos\run_invoice_hybrid.py --drift popup,async,label --intensity 2
.venv\Scripts\python.exe demos\run_invoice_hybrid.py --drift relocation --model gpt-5.6
```

The default threshold is the thesis value `0.72`. API responses use a strict
action schema. The model selects an observed node ID when possible; local code
converts it to a viewport coordinate and supplies TYPE values from the task, so
the model cannot change the invoice data. The JSON result includes actual VLM
call and token counts as well as measured fallback latency.

For an API-free smoke test, retain the earlier structural bootstrap:

```powershell
.venv\Scripts\python.exe demos\run_invoice_hybrid.py --offline-bootstrap --drift relocation,dom-id --intensity 2
```

Offline bootstrap uses threshold `0.25` by default and deliberately rejects
`popup`, `async`, and `label`, because those require deliberate recovery.

### Hybrid Affordance Integration

Perception now has the explicit arbiter boundary described by the paper.
`HybridAffordanceIntegrator` runs independent sensors in parallel and projects
their outputs into a shared `Percept` representation. The shared
`build_hybrid_sensor_suite` factory is used by both Playwright and Access and
contains:

- `EdgeBasedUIObjectDetector`, a dependency-free local detector that reads
  rectangular UI-object geometry from screenshot pixels;
- `RapidOCRSensor`, a local neural OCR adapter backed by ONNX models (the
  `--ocr-backend tesseract` option selects `TesseractOCRSensor` instead); and
- `StructuralPerceptionSensor`, an optional DOM/UIA adapter that contributes
  roles, enabled state, ancestry, and stable attributes when available.

`--ui-detector omniparser --omniparser-endpoint <URL>` replaces the local edge
detector with an external OmniParser-compatible service. This is optional; the
local default keeps experiments reproducible and does not send screenshots to
another service.

The arbiter geometrically associates overlapping percepts, combines independent
confidence, preserves source provenance, and marks role/text disagreements as
explicit conflicts. A conflict lowers confidence before threshold routing. An
unmatched visual rectangle is not made actionable; without structural evidence
it requires independent OCR text inside the same geometry. Sensor failures are
isolated and recorded rather than terminating the remaining perception streams.

Both `HybridPerception` and `StructuralMediator` consume the same cached
integration result for an observation. Consequently, the reflex, hierarchy,
and Scene Graph are built from one normalized affordance interface instead of
each interpreting raw environment nodes independently.

RapidOCR is the demo default and runs locally. Tesseract remains optional
because it is a system executable rather than a Python package; experiments
selecting it should confirm that `TesseractOCRSensor.available` is true.

### VLM-to-anchor self-healing

`AgentConfig` now requires a verified visual anchor for `fast_path` by default.
Consequently, a cold target cannot be called a System-1 reflex merely because
DOM/UIA identifies it confidently: the target is routed to System 2, its action
is monitored, and only the verified result is installed in the anchor cache.
Subsequent observations can use that cached visual match as the cheap reflex.

Structural-only execution remains available by explicitly setting
`require_visual_anchor_for_fast_path=False`. The offline Playwright bootstrap,
`--structural-only`, and legacy structural smoke tests do this deliberately and
must be reported as ablations rather than as the paper-faithful main condition.

The general default `tau = 0.72` is a provisional operating point, not a claim
of universal calibration. The stricter Access anchor experiment defaults to
`tau = 0.90`, matching the reference presentation. Evaluation should sweep tau
on a held-out calibration set and report the latency/success trade-off; it
should not select tau using the final benchmark episodes.

### Scene-graph-grounded recovery and uncertainty

The VLA supervisor now consumes a bounded, task-relevant projection of the
current synthesized world model. The recovery payload includes Semantic Scene
Graph entities, containment/spatial/functional relations, source node IDs,
coordinates, confidence, and evidence. The model selects a graph
`selected_entity_id`; local code translates that entity into an executable
point and, where available, its DOM/UIA source node. Raw interactive nodes are
used only as a compatibility fallback when `OpenAIVisionReasoner` is invoked
directly without a world model. Normal `HierarchicalHybridAgent` recovery
always supplies its current world model.

Uncertainty is preserved across the structural pipeline. A graph entity's
confidence is the conservative minimum of its fused perceptual confidence and
hierarchy-grouping confidence. Relation confidence is additionally bounded by
both endpoint entities and by the evidence used to infer it: declared parent,
geometric containment, label proximity, alignment, submit semantics, or modal
blocking. Every relation records that evidence. Semantic grounding discounts
label and ancestor-context matches by the relevant relation/path confidence,
while uncertain modal blockers still inhibit execution under the fail-closed
safety policy. The general planner and VLA recovery prompt both receive these
confidence and evidence values.

The supervisor-to-reflex repair contract is now explicit. An advancing VLM
decision carries a `GroundingRepair` containing the stable semantic target,
observed label, selected bounds, confidence, source, and optional node ID. A
selected DOM/UIA node supplies exact bounds; coordinate-only decisions include
a model-selected bounding box, with a small local crop as the final fallback.

Repairs are transactional: the coordinator executes the action, observes the
new UI, and commits the new template only when the `PlanStep` postconditions
are true. This works even if the target had no entity in the pre-action Scene
Graph, provided its effect is independently observable. A reported action
success without the expected state transition does not update visual memory.

If a cached fast action fails or its postcondition is absent, that anchor is
invalidated before supervisory recovery. A verified supervisor repair then
creates the next anchor version under the original semantic identity. Visual-
only cache confidence can cross the safety threshold on its own, so later
episodes do not require DOM/UIA or another VLM call.

`AnchorCache.save(path)` and `AnchorCache.load(config, path)` persist templates,
bounds, confidence, provenance, observation count, versions, and outstanding
invalidation reasons in a compressed non-pickle archive. Persistence is explicit so tests
and experiments can choose clean cold-cache or restored warm-cache conditions.

### Visual proprioception and action monitoring

`ActionMonitor` separates three independent signals after every planned
action: whether the environment delivered the command, whether screenshot
pixels visibly reacted, and whether the rebuilt Scene Graph satisfies the
declared semantic postcondition. The visual signal compares both a padded
target crop and the complete screen, so a field edit can be detected locally
while a status message or navigation can be detected globally.

An advancing action can be re-observed for a bounded number of samples to
handle rendering or remote-session delay. Progress and visual-anchor learning
are allowed only when all three signals agree. Failures are classified as
`command-not-delivered`, `no-visible-ui-response`, or
`semantic-effect-not-observed`; a rejected fast-path action invalidates its
anchor with that reason before supervisor recovery.

`PlanExecutionTrace` records the three signals, target/screen change scores,
monitor observation count, monitor latency, and failure category. The planned
invoice demo prints this evidence live for every attempt.

### Active perception

`ActivePerceptionPolicy` performs bounded epistemic actions before invoking the
VLM supervisor. It can hover once over an uncertain, conflicting, or
semantically renamed affordance; wait/re-observe while the environment reports
a loading state; and scroll when a target is absent but the environment reports
more content outside the viewport. Modal blockers always bypass this policy so
the supervisor can handle them safely.

`HOVER`, `SCROLL`, and `WAIT` are information-gathering actions. They never
advance a `PlanStep`, satisfy a task action, update an anchor, or invalidate an
anchor. Their observations rebuild the hierarchy and Scene Graph before the
same stored semantic step is attempted again. If the bounded attempt budget
produces no resolution, the normal VLM fallback resumes. Successful epistemic
actions update the world model without creating a new high-level plan.

The Action Monitor records `information_gain_observed` separately from task
acceptance. Playwright supports real pointer movement, scrolling, loading and
viewport metadata; the PiP adapter maps the same actions to `move_to` and
`scroll` child-session commands.

### Structural world model

The controlled Playwright path now implements the paper's next two pattern
boundaries without merging them into the reflex controller:

- `VisualHierarchySynthesizer` transforms normalized affordances into a tree
  of screen, region, form, dialog, group, table, row, label, status, and
  control nodes. Explicit browser ancestry is preferred; geometric containment
  is the fallback for future visual-only/PiP observations.
- `SemanticSceneGraphBuilder` transforms that hierarchy into an immutable,
  queryable graph with `contains`, `labels`, `submits`, `blocks`, `above`, and
  `left_of` relations.
- `StructuralMediator` creates one structural snapshot per observation and the
  hybrid agent exposes its latest snapshot as `agent.world_model`.

For example, the graph can query the Vendor textbox inside `invoice-form`,
verify that the Submit control submits that form, and identify a modal Policy
dialog as a blocker of both the form and its contained controls. Relocation can
change coordinates without changing these semantic relations.

The current controller uses one graph safety fact immediately: a target behind
an explicit modal blocker is not allowed onto the fast reflex path, even when
its cached/structural confidence would otherwise exceed the threshold. Control
is routed to the supervisor so the blocker can be handled first.

The scene graph remains independent from planning behavior; it is the explicit
world-model interface consumed by the planner described below.

### General scene-graph planner

`NaturalLanguageGoalInterpreter` keeps the original instruction instead of
forcing it into an application schema. `OpenAIGeneralPlanner` is a whole-plan
System-2 planner: initially it receives the goal and compact Semantic Scene
Graph and returns the complete ordered sequence of semantic `click` and `type`
steps plus explicit completion evidence. It is called again only for an
execution exception, with the remaining plan and recent evidence.

`GeneralPlanValidator` is a local safety boundary. It rejects invented entity
IDs, disabled targets, text not explicitly present in the user's goal,
actions without observable postconditions, postconditions already true before
acting, and completion claims whose evidence is not true in the current graph.
Rejected proposals can be returned to the planner once for correction. Hover,
scroll, wait, coordinates, action monitoring, and anchor learning stay outside
the planner in their existing architectural layers.

Each step separates a stable canonical `semantic_id` (the visual-anchor cache
key) from its human description and current observed label. The coordinator
resets bounded execution history per episode and reports accepted, rejected,
and epistemic attempts for possible exception replanning. No application name
or workflow is encoded in this path.

### Deterministic invoice planner baseline

The planner boundary is now explicit. `Goal` describes the desired outcome,
`Plan` contains remaining semantic work, and every `PlanStep` contains an
`EntityQuery`, action, optional value, preconditions, and postconditions.
Conditions are executable queries over the current `SemanticSceneGraph`, not
free-form prompt text.

`InvoicePlanner` remains as a controlled deterministic baseline. It consumes
the current graph and the `invoice_saved` goal and:

- omits fields whose graph `value` already matches the goal;
- addresses controls relative to `invoice-form`, without coordinates;
- requires targets to exist, be enabled, and be unblocked;
- requires all field values to match before submission; and
- considers the goal complete only when the status reports `Invoice saved` or
  `data-task-complete=true`.

The static `INVOICE_TASK` remains as a backward-compatible environment fixture,
but its values now come from `INVOICE_GOAL`.

### Closed-loop plan execution

`ExecutionCoordinator` now connects the symbolic and reactive layers. It never
executes a whole plan open loop. For each attempt it:

1. takes only the first step of the current plan;
2. checks its graph preconditions;
3. grounds the stable semantic target through the hybrid reflex, or invokes the
   supervisor when the target is blocked, missing, low-confidence, or under
   recovery;
4. executes one action and observes the UI again;
5. rebuilds the hierarchy and Semantic Scene Graph;
6. accepts progress only when the declared postconditions are observable; and
7. advances the stored plan locally, replanning only after a declared
   exception or when final goal evidence is missing.

The execution trace records both low-level action success and semantic
postcondition success. Therefore, a click API returning success cannot silently
advance the workflow if the invoice state did not actually change. A failed
reflex is forced through the recovery controller on the next attempt.

Stable and observed identities also remain separate during execution. Under
label drift the planner target can remain `Vendor`, the graph can resolve
`Supplier organisation`, and the learned visual anchor is still stored under
the stable `Vendor` identity.

### Three asynchronous loops

The coordinator implements the reference architecture as three explicitly
scheduled loops:

- **Reflex loop (S1):** remains on the UI adapter's owner thread for
  deterministic, thread-safe grounding and action delivery. It uses cached
  anchors whenever the safety predicate passes.
- **Structural loop:** consumes immutable, versioned observations on a
  dedicated worker. Hybrid affordance integration runs the configured local
  sensors concurrently, then Visual Hierarchy Synthesis and Semantic Scene
  Graph construction publish one atomic world-model snapshot. The current
  temporal component is the versioned observation history; a richer explicit
  STG is a separate remaining research step.
- **Supervisor loop (S2):** serializes planning, outcome learning, exception
  replanning, and VLM anchor repair on a separate worker. Routine reflexes do
  not enter this queue.

The loops are asynchronous but not open-loop. Each observation receives a
monotonic structural revision, and the reflex loop joins at an explicit safety
barrier before accepting an action or updating an anchor. The barrier rejects a
world model whose step or timestamp does not match the exact observation being
verified. Initial episode bookkeeping overlaps cold perception, and planner
outcome updates can overlap the next reflex iteration; causal dependencies such
as planning from a scene graph and semantic postcondition verification still
wait deliberately.

`PlanExecutionResult.loop_metrics` exposes reflex cycles, structural updates,
supervisor jobs, worker identities, sensor names, and whether parallel
perception was active. Both main demos print a compact version of these values.
