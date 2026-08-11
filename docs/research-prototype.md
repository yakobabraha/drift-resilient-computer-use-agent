# Resilient CUA research prototype

This repository implements the architecture proposed in the thesis
“Mitigating UI Drift: Implementing Hierarchical Hybrid Architectures for
Resilient Computer Use Agents.”

The implementation extends the structured-perception patterns in Gidey et al.
(2025), *Affordance Representation and Recognition for Autonomous Agents*:

- `DOMTransducer` converts a noisy DOM/accessibility observation into a compact
  Page Affordance Model.
- `AnchorCache` learns visual templates after successful deliberate actions and
  relocates them cheaply on later workflow runs.
- `HybridPerception` fuses structural and visual confidence.
- `HierarchicalHybridAgent` uses the fast path above threshold τ, falls back to
  a deliberative VLM adapter below τ, and re-anchors after recovery.
- `EnterpriseUISimulator` injects relocation, style, DOM-ID, and popup drift.
- `evaluation` reports TSR, ASR under perturbation, amortized action latency,
  and fallback rate against a pure-VLM baseline.

## Run

The project requires Python 3.11+ and NumPy.

```powershell
python -m unittest discover -s tests -v
python -m resilient_cua.cli --episodes 30 --drift-probability 0.45
```

The CLI prints machine-readable JSON for both policies.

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

`demos/run_invoice_hybrid.py` now runs the existing
`HierarchicalHybridAgent` against the real browser environment and prints the
standard `StepTrace` records. The first live episode has no visual anchors and
the simulator-only `OracleVLM` cannot recover without its synthetic
`ground_truth`. Until the real VLM adapter is implemented, the runner therefore
uses a documented bootstrap threshold of `0.25`; an exact structural match has
enough confidence to execute and seed the visual anchor cache.

The pre-VLM integration supports stable semantics (`none`, `relocation`,
`style`, `dom-id`, and `distractor`). It deliberately rejects `popup`, `async`,
and `label` modes, because reporting them as supported would hide the missing
recovery component. Wall-clock episode time is reported separately from the
architecture's configured latency model.

## Production integration

Two narrow interfaces isolate real systems:

1. Implement `Environment` with a browser/desktop backend that returns a
   screenshot and DOM or accessibility nodes and executes `Action` objects.
2. Implement `DeliberativeReasoner` with the selected VLM.

No policy code needs to change.

The cache persists across episodes because the target scenario is a repeated
enterprise workflow. Episode zero bootstraps anchors through the VLM; later
episodes amortize that cost. Use fixed seeds and report the drift distribution,
threshold τ, warm-up count, and confidence weights with every result.

The included deterministic `OracleVLM` is an experimental control, not a model
of real-world VLM accuracy. Replace it before drawing empirical conclusions
about model quality.
