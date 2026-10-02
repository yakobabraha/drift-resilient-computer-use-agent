# Drift-Resilient Computer-Use Agent

A research prototype of a hierarchical hybrid computer-use agent that remains
safe and efficient under user-interface drift. It combines fast verified visual
anchors with hybrid perception, a semantic world model, whole-plan reasoning,
active perception, monitored execution, and VLM recovery.

The implementation follows the four patterns described by Gidey et al.:

1. **Hybrid Affordance Integration** fuses DOM or UIA structure, visual
   UI-object detection, and OCR into normalized affordances.
2. **Visual Hierarchy Synthesis** groups flat percepts into forms, dialogs,
   rows, labels, controls, and other contextual regions.
3. **Semantic Scene Graph** represents entities and relations for grounding,
   planning, safety checks, and postcondition evaluation.
4. **Adaptive Visual Anchoring** uses verified cached templates on the reflex
   path and invokes the VLM supervisor only when confidence drops or monitored
   execution fails.

## Architecture

```text
Screenshot + DOM/UIA
        |
        v
Hybrid affordance integration
        |
        v
Visual hierarchy -> Semantic Scene Graph
        |                       |
        |                       v
        |               Whole-plan supervisor
        |                       |
        v                       v
Visual-anchor reflex ----> ExecutionCoordinator
                                |
                                v
                  ActionMonitor + postconditions
                                |
                    verified anchor update
```

`ExecutionCoordinator` retains the whole plan and processes one semantic step
at a time. A step advances only when command delivery, visible UI reaction, and
its semantic postcondition agree. Local recovery is attempted first; repeated
failure triggers exceptional replanning of the remaining workflow.

## Requirements

- Python 3.11 or newer;
- an OpenAI API key for planning and visual recovery;
- Chromium for the browser experiments;
- Windows and Microsoft Access for the Northwind case study;
- Windows Pro or Enterprise for a genuinely isolated PiP child session.

## Installation

Create and activate a virtual environment, then install the package with the
extras needed for the browser experiments:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[browser,perception,test]"
python -m playwright install chromium
```

For the Microsoft Access case study, include the Access extra:

```powershell
python -m pip install -e ".[browser,access,perception,test]"
```

Create `.env` in the repository root, or set the variable in the shell:

```env
OPENAI_API_KEY=your_api_key_here
```

The `.env` file is ignored by Git.

## Run the general agent

The installed command launches the application-independent pipeline:

```powershell
resilient-cua --episodes 2 --threshold 0.90
```

In a source checkout, the controlled invoice application is the default page
and a sample invoice instruction is used. The planner receives only the natural
language goal and perceived Semantic Scene Graph; it does not use
`InvoicePlanner` or a hidden invoice workflow.

Supply another instruction or web application with `--instruction` and
`--page`:

```powershell
resilient-cua `
  --page "C:\path\to\application.html" `
  --instruction "Enter the supplied record and save it." `
  --threshold 0.90
```

The controlled page supports deterministic drift:

```powershell
resilient-cua `
  --drift relocation,style,popup `
  --intensity 2 `
  --episodes 2
```

Use `--headless` for unattended browser execution. The previous command
`python demos/run_general_agent.py` remains available as a compatibility
wrapper.

## Controlled batch evaluation

The main browser experiment processes different invoice records while retaining
one verified plan template and visual-anchor cache. This produces cold learning,
warm reflex execution, recovery after delayed drift, and post-repair reuse.

```powershell
.\.venv\Scripts\python.exe demos\run_batch_invoices.py `
  --input demos\evaluation_batch_20.csv `
  --drift relocation,style `
  --drift-start-invoice 11 `
  --popup-invoice 0 `
  --delete-invoice 0 `
  --seed 301 `
  --threshold 0.90
```

The safety scenario replaces the old Submit position with a destructive Delete
control. The benchmark disables the generic semantic guard so the architecture,
not the fixture, must inhibit the stale action:

```powershell
.\.venv\Scripts\python.exe demos\run_batch_invoices.py `
  --input demos\safety_two_episode_invoices.csv `
  --drift none `
  --popup-invoice 0 `
  --delete-invoice 2 `
  --seed 7 `
  --threshold 0.90
```

Baselines:

```powershell
.\.venv\Scripts\python.exe demos\run_rpa_invoice_baseline.py --help
.\.venv\Scripts\python.exe demos\run_vla_invoice_baseline.py --help
```

The frozen evaluation matrix has one reproducible launcher. Its safe default
only prints all commands:

```powershell
.\.venv\Scripts\python.exe tools\run_evaluation.py
```

Execute deterministic RPA trials with `--systems rpa --execute`. API-backed
hybrid and VLA runs additionally require `--allow-api`; existing result files
are skipped unless `--overwrite` is supplied. `--analyze` regenerates the
aggregate CSV and JSON after a complete run.

The experiment definition and measured results are documented in:

- [evaluation protocol](docs/evaluation-protocol.md);
- [evaluation report](results/evaluation/evaluation_report.md);
- [aggregate metrics](results/evaluation/final_metrics.csv).

`tools/analyze_final_evaluation.py` can also regenerate aggregate metrics from
an explicitly selected reproduction directory. It analyses completed runs; it
does not execute the agents.

## Microsoft Access Northwind case study

The Access experiment treats the application as an initially unknown desktop
interface. It can run with UIA plus visual perception or in visual-only mode.
The source MDB is copied and converted to a disposable working database before
the task is executed.

```powershell
.\.venv\Scripts\python.exe demos\run_general_access_agent.py `
  --visual-only `
  --episodes 4 `
  --drift relocation,label,column-reorder `
  --drift-from-episode 3 `
  --customer ALFKI --employee 7 --shipper 3 `
  --product 42 --quantity 27 --unit-price 37
```

The four episodes demonstrate cold-cache grounding, stable fast-path reuse,
drift recovery and repaired-cache reuse. Durable database verification is
private benchmark infrastructure and is not exposed to the planner.

See [Access Northwind documentation](docs/access-northwind.md) for setup,
perception modes and current limitations.

## PiP isolated session

`resilient_cua.pip_session.PipDesktopEnvironment` adapts the agent to the
vendored Windows PiP child-session implementation. Local mode uses the same RPC
contract in the current user session but is not isolated:

```powershell
python -m pip install -e ".[pip-session]"
.\.venv\Scripts\python.exe demos\pip_session_smoke.py --mode local
```

The general command can address that environment with `--pip-mode local`.
Real isolation requires Windows Pro or Enterprise, elevation, the .NET host,
and configured Windows credentials. See
[PiP integration status](docs/pip-session-integration.md).

## Tests

The core and vendored PiP suites are intentionally run separately:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m pytest third_party\pip_child_session\tests -q
```

Tests use deterministic model doubles and do not consume OpenAI API credits.
Real API-backed demos are not part of the unit-test suite.

## Repository layout

```text
resilient_cua/             core architecture and environment adapters
third_party/               isolated vendored dependencies (not thesis code)
demos/                     controlled applications and executable experiments
tests/                     core unit and browser integration tests
docs/                      detailed implementation and setup documentation
results/evaluation/        committed aggregate evaluation results
tools/                     evaluation analysis utilities
```

Important implementation modules include:

- `affordance_integration.py`: sensor adapters and multimodal fusion;
- `hierarchy.py` and `scene_graph.py`: structural world model;
- `general_planner.py`: whole-plan generation and deterministic validation;
- `agent.py`: visual-anchor reflex and supervisor routing;
- `execution.py`: monitored plan execution and recovery coordination;
- `loop_runtime.py`: reflex, structural and supervisor loop scheduling.

Further architectural and implementation detail is available in the
[research prototype documentation](docs/research-prototype.md).

## Scope

This is a controlled research prototype, not a production automation system.
The browser application isolates UI-drift behavior, while Microsoft Access
provides a realistic legacy desktop case study. Screenshots and compact scene
graphs may be sent to the configured OpenAI API during planning or recovery;
do not run the agent on sensitive interfaces without an appropriate data policy.
