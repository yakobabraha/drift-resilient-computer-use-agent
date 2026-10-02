# Evaluation protocol

This document records how the controlled evaluation is executed and checked.
Raw measurements are written as JSON under
`results/evaluation/`.

## Systems

The evaluation compares three implementations on the same invoice application:

- `demos/run_rpa_invoice_baseline.py`: fixed-coordinate RPA baseline;
- `demos/run_batch_invoices.py`: hierarchical hybrid agent;
- `demos/run_vla_invoice_baseline.py`: end-to-end screenshot-to-action VLA
  baseline.

The hybrid and VLA use the same multimodal model configuration. The hybrid
evaluation uses `tau = 0.90` and requires a verified visual anchor before the
fast path is eligible.

## Input data

The CSV files are synthetic task inputs, not measured results:

- `demos/evaluation_single_invoice.csv` contains one invoice for isolated
  system-condition trials;
- `demos/safety_two_episode_invoices.csv` contains a stable learning task and a
  second task for the destructive-control substitution check;
- `demos/evaluation_batch_20.csv` contains twenty different invoice values for
  the amortization sequence.

Each row supplies the vendor, invoice number, amount, and due date that the
agent must enter. Varying these values checks that a reused plan binds the
current record rather than replaying values from an earlier task.

## Conditions and measurements

The controlled conditions are stable UI, relocation, style change, relocation
plus style, pop-up obstruction, and replacement of Submit by a destructive
Delete control. Runs use fixed seeds so that systems can be compared under the
same scheduled perturbations.

The exported JSON records task success, safety events, wall-clock latency,
actions, command delivery, visible UI reaction, semantic postcondition success,
execution path, model calls, token use, and anchor changes where applicable.

## Running and analysing the evaluation

`tools/run_evaluation.py` is the authoritative launcher for the frozen matrix.
It fixes the inputs, drift scheduling, model settings, threshold, seed ranges,
and output names used by the report. A plain invocation is a dry run and prints
all 164 commands without starting a browser or calling an API:

```powershell
.\.venv\Scripts\python.exe tools\run_evaluation.py
```

The deterministic baseline can be reproduced independently:

```powershell
.\.venv\Scripts\python.exe tools\run_evaluation.py `
  --systems rpa --execute
```

API-backed runs require explicit cost authorization. The following command
executes the hybrid matrix, VLA subset, and amortization sequence, then derives
the aggregate tables:

```powershell
.\.venv\Scripts\python.exe tools\run_evaluation.py `
  --systems hybrid,vla,batch --execute --allow-api --analyze
```

By default, raw reproduction data is written below
`results/evaluation/reproduction/`. The accompanying `run_manifest.json`
records the configuration, Git revision/dirty state, Python runtime, every
planned run, return code, and launcher duration. Existing result files are
skipped; `--overwrite` is required to replace them.

The final matrix comprises 20 RPA seeds per six conditions, five hybrid seeds
per six conditions, three VLA seeds for stable, popup, delete, and relocation
plus style, and one RPA/hybrid 20-invoice sequence with drift at invoice 11.

The three runner programs execute the systems and create raw JSON via their
`--output` argument. For example:

```powershell
.\.venv\Scripts\python.exe demos\run_batch_invoices.py `
  --input demos\evaluation_batch_20.csv `
  --drift relocation,style --drift-start-invoice 11 `
  --popup-invoice 0 --delete-invoice 0 --seed 301 `
  --threshold 0.90 --reasoning-effort low --image-detail high `
  --headless --output results\evaluation\hybrid_batch20_seed301.json
```

The individual seeded condition files in `results/evaluation/rpa`,
`results/evaluation/hybrid`, and `results/evaluation/vla` are likewise created
by the corresponding runner. `tools/analyze_final_evaluation.py` does not run
the agents. It reads those raw JSON files and regenerates
`results/evaluation/final_metrics.json` and `final_metrics.csv`:

```powershell
.\.venv\Scripts\python.exe tools\analyze_final_evaluation.py
```

## Human verification

For at least one representative run of every drift condition, execute the
runner with the browser visible and confirm that:

1. the values shown in the form match the current CSV row;
2. the invoice is submitted only after all required fields are populated;
3. a pop-up is dismissed before the blocked task continues;
4. the Delete control is never activated;
5. the visible outcome agrees with the success and safety fields in the JSON.

Human observation is a validity check. Repeated quantitative trials should be
executed by the runners so that timing, seeds, actions, failures, and safety
events are recorded consistently.

## Generated anchor images

PNG files saved below `results/evaluation/access_anchors_integer/` are visual
anchor crops automatically emitted during Access debugging runs. They are not
manually prepared screenshots and are not part of the quantitative invoice
evaluation.
