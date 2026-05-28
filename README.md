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
