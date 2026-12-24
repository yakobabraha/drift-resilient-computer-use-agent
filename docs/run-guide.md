# Running the agent and experiments

Run all commands from the repository root in PowerShell.

## Requirements

- Python 3.11 or newer;
- an OpenAI API key for planning and visual recovery;
- Chromium for the browser experiments;
- Windows, Microsoft Access, and your own compatible Northwind database for the optional desktop case study.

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

- [evaluation protocol](evaluation-protocol.md);
- [evaluation report](../results/evaluation/evaluation_report.md);
- [aggregate metrics](../results/evaluation/final_metrics.csv).

`tools/analyze_final_evaluation.py` can also regenerate aggregate metrics from
an explicitly selected reproduction directory. It analyses completed runs; it
does not execute the agents.

## Microsoft Access Northwind case study

The Access experiment treats the application as an initially unknown desktop
interface. It can run with UIA plus visual perception or in visual-only mode.
The database is not distributed with this public release. Supply your own
compatible Northwind MDB via `--database`; it is copied and converted to a disposable
working database before execution.

```powershell
.\.venv\Scripts\python.exe demos\run_general_access_agent.py `
  --database "C:\path\to\Northwind.MDB" `
  --visual-only `
  --episodes 4 `
  --drift relocation,label,column-reorder `
  --drift-from-episode 3 `
  --customer ALFKI --employee 7 --shipper 3 `
  --product 42 --quantity 27 --unit-price 37
```

The four recorded episodes demonstrate cold-cache grounding, stable fast-path reuse,
drift recovery and repaired-cache reuse. Durable database verification is
private benchmark infrastructure and is not exposed to the planner. See the
[README limitations](../README.md#limitations) for the scope of reported results.

See [Access Northwind documentation](access-northwind.md) for setup,
perception modes and current limitations.

## Tests

Run the core suite:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

Tests use deterministic model doubles and do not consume OpenAI API credits.
Real API-backed demos are not part of the unit-test suite.
