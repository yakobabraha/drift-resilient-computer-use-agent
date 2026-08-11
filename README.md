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

`label` drift is intentionally reserved for the future VLM recovery path: it
changes accessible names as well as visible labels.

### Existing hybrid agent on the invoice app

The integration runner connects `HierarchicalHybridAgent` directly to
`PlaywrightEnvironment` and emits episode traces plus aggregate metrics:

```powershell
.venv\Scripts\python.exe demos\run_invoice_hybrid.py --drift none --headed
.venv\Scripts\python.exe demos\run_invoice_hybrid.py --drift relocation,dom-id --intensity 2
.venv\Scripts\python.exe demos\run_invoice_hybrid.py --episodes 2 --fixed-seed
```

This milestone uses `--threshold 0.25` as a clearly labelled structural
bootstrap. The production threshold and popup/async/label recovery require the
real VLM reasoner in the next milestone; the runner rejects those modes rather
than silently claiming support.
