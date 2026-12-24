# Drift-Resilient Computer-Use Agent

A hierarchical hybrid AI agent that adapts to changes in graphical user interfaces without asking a vision-language model to ground every action.

Developed as my bachelor's thesis implementation at the **Technical University of Munich (TUM)**. The project investigates how computer-use agents can recover from UI drift while retaining the speed of deterministic execution.

**Python · OpenAI API · Playwright · Windows UI Automation · RapidOCR · NumPy/FFT · Pydantic · pytest**

## Demo

![Computer-use agent demonstration](docs/assets/demo.gif)

## Why this project?

Traditional robotic process automation (RPA) is fast but brittle when controls move, change appearance, or become obstructed. Vision-language-model (VLM) agents can reason about unfamiliar screens, but repeated inference introduces latency and cost.

This prototype combines both approaches: a VLM generates a semantic plan, verified visual anchors support a deterministic fast path, and an adaptive recovery mechanism repairs grounding when the interface changes.

## Key results

In a controlled batch of 20 invoice-entry tasks, relocation and style drift were introduced at invoice 11.

| Metric | Recorded result |
| --- | ---: |
| Hybrid benchmark completion | **20/20** |
| Coordinate-replay RPA completion | 10/20 |
| Hybrid total wall-clock time | **198.348 s** |
| Warm median before drift | 0.800 s |
| Warm median after recovery | **0.793 s** |
| Planner calls across the batch | 1 |
| VLM grounding/recovery calls | 10 |

A VLA baseline projection, calculated from measured single-episode medians, yields 503.710 s for 20 invoices. The projected VLA total was **2.54x the measured hybrid total** (60.6% lower wall-clock time for the hybrid relative to the projection). This is not a measured 20-invoice VLA comparison. The hybrid paid a substantial initial learning and drift-repair cost before returning to sub-second warm execution.

In a separate destructive-control substitution benchmark, coordinate RPA triggered the simulated Delete control in 20/20 trials; the hybrid triggered it in 0/5 and the VLA baseline in 0/3. These are small, controlled samples, not a general safety guarantee.

Results use the original benchmark success predicates, rather than an independent comparison of every submitted invoice field. See [limitations](#limitations), the [full evaluation report](results/evaluation/evaluation_report.md), [aggregate metrics](results/evaluation/final_metrics.csv), and [evaluation protocol](docs/evaluation-protocol.md).

## Architecture

### 1. Observe, perceive and plan

![Architecture overview: environment observation, hybrid perception, semantic world model and planning](docs/assets/architecture-planning.png)

The agent combines screenshots with structured UI information (DOM or Windows UI Automation), visual object detection and OCR. The resulting hierarchy and semantic scene graph expose relative targets and relationships, allowing the foundation-model planner to produce semantic steps instead of fixed coordinates.

### 2. Ground, execute, monitor and recover

![Execution loop: cached anchors, confidence-based routing, active perception, action monitoring and recovery](docs/assets/architecture-execution.png)

For each plan step, the controller attempts a verified, confidence-gated visual-anchor match. If evidence becomes insufficient, it can gather more information through active perception or request VLM grounding. The monitor evaluates command delivery, visual reaction and semantic postconditions; accepted actions can update the anchor cache, while repeated failures trigger replanning. The diagrams describe the intended architecture; known edge cases are documented under [limitations](#limitations).

The design follows four architectural patterns described by Gidey et al.: Hybrid Affordance Integration, Visual Hierarchy Synthesis, Semantic Scene Graph, and Adaptive Visual Anchoring. The [research prototype documentation](docs/research-prototype.md) covers their implementation in more detail.

## Technical implementation

- **Hybrid perception:** parallel sensor adapters with uncertainty-aware fusion of structural, visual and OCR evidence.
- **Visual anchor memory:** FFT-based normalized template matching, confidence thresholds, contextual templates and cache repair.
- **Planning:** structured model outputs, local plan validation, reusable semantic plan templates, and exception-driven replanning.
- **Execution:** a coordinator with monitored action attempts, active perception and recovery; separate reflex, structural and supervisor scheduling boundaries.
- **Evaluation:** deterministic browser drift scenarios, coordinate RPA and screenshot-to-action VLA baselines, trace export, wall-clock metrics and reproducible evaluation commands.
- **Environment adapters:** Playwright for web experiments and Windows UI Automation / screenshot-based perception for the optional Microsoft Access case study.

## Quick start

Requirements: Python 3.11+, Chromium and an OpenAI API key for real planning and VLM recovery. The following commands assume a Windows PowerShell shell and a checkout of this repository.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[browser,perception,test]"
python -m playwright install chromium
```

Create a local `.env` file containing your own key (ignored by Git):

```env
OPENAI_API_KEY=your_api_key_here
```

Run the general agent on the included synthetic invoice application:

```powershell
resilient-cua --episodes 2 --threshold 0.90
```

For a short four-record experiment with a layout and appearance change at record 3:

```powershell
python demos/run_batch_invoices.py `
  --input demos/sample_invoices.csv `
  --drift relocation,style --drift-start-invoice 3 `
  --popup-invoice 0 --delete-invoice 0 `
  --seed 301 --threshold 0.90
```

Both agent commands can make billable API requests. Run only on the supplied test application or other interfaces you are authorized to automate.

### Tests and reproducibility

```powershell
python -m pytest tests -q
python tools/run_evaluation.py
```

The second command is a dry run: it prints the frozen experiment matrix without executing agents or making API requests. Real API-backed experiments require explicit cost authorization in the evaluation launcher. See the [run guide](docs/run-guide.md) for all commands, including the 20-invoice benchmark, baseline runners and optional Access setup.

## Project structure

| Path | Purpose |
| --- | --- |
| [`resilient_cua/`](resilient_cua/) | Core agent, perception, planning, grounding, monitoring and environment adapters |
| [`demos/`](demos/) | Synthetic invoice application and executable experiments |
| [`tests/`](tests/) | Unit and browser integration tests |
| [`tools/`](tools/) | Evaluation runner and analysis scripts |
| [`docs/`](docs/) | Architecture, run instructions and case-study documentation |
| [`results/evaluation/`](results/evaluation/) | Recorded aggregate results and evaluation report |

## Limitations

- This is a research prototype for controlled tasks, not production-ready or a general safety guarantee. Experiments use small samples and a single host; cold learning and recovery can be considerably slower than a direct VLA.
- Invoice completion was assessed with the original benchmark predicates and monitored evidence. Full field-by-field verification against submitted invoice data was not independent of those checks. Focused visual evidence and previously verified postconditions can produce false positives in edge cases.
- The 2.54x figure is based on a projected VLA total, not a direct measured batch baseline. Original aggregate results are retained; the portfolio release does not claim that later changes were evaluated under the full matrix.
- The optional [Microsoft Access case study](docs/access-northwind.md) requires Windows, Microsoft Access and a separately provided compatible Northwind database. The originally supplied database and optional third-party isolated-session integration are not distributed in this release.
- Screenshots and compact scene graphs may be sent to the configured model API during planning or recovery. Do not run this prototype on confidential or sensitive interfaces without an appropriate data policy.
