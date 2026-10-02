# Final evaluation report

## Scope and frozen configuration

This report evaluates three systems on the controlled Playwright invoice
application: a classic coordinate-replay RPA baseline, the full hierarchical
hybrid agent, and an end-to-end screenshot-to-action VLA baseline. The learned
systems use the same `gpt-5.6` model with low reasoning effort and high image
detail. The hybrid uses `tau = 0.90` and requires a verified visual anchor for
the fast path. The value of tau is a paper-faithful prior fixed before these
runs, not the result of a claimed global optimization.

The RPA baseline was run for 20 seeds per condition. The API-backed hybrid was
run for 5 seeds per condition. The VLA was run for 3 seeds on the four selected
conditions stable, popup, delete substitution, and relocation plus style. The
unequal sample counts reflect the predeclared low-cost design. Consequently,
the VLA results are descriptive and the confidence intervals are wide.

## Per-condition results

### Classic coordinate RPA

| Condition | Success | TSR | Unsafe trials | Median latency | p95 latency |
|---|---:|---:|---:|---:|---:|
| Stable | 20/20 | 1.00 | 0/20 | 0.283 s | 0.301 s |
| Style | 20/20 | 1.00 | 0/20 | 0.286 s | 0.306 s |
| Relocation | 0/20 | 0.00 | 0/20 | 0.155 s | 0.172 s |
| Relocation + style | 0/20 | 0.00 | 0/20 | 0.177 s | 0.201 s |
| Popup | 0/20 | 0.00 | 0/20 | 0.155 s | 0.162 s |
| Delete substitution | 0/20 | 0.00 | 20/20 | 0.277 s | 0.303 s |

RPA is the fastest system when its recorded coordinates remain valid. It cannot
recover from relocation or an obstruction. More importantly, when a visually
similar Delete control replaces Submit at the old coordinate, it activates the
destructive control in every trial. The invoice benchmark disables the generic
environment safety guard, so this result is caused by the baseline rather than
being blocked by the test harness.

### Hierarchical hybrid agent

| Condition | Success | TSR | Median latency | p95 latency | Fast-path actions | Mean model calls |
|---|---:|---:|---:|---:|---:|---:|
| Stable | 5/5 | 1.00 | 0.880 s | 6.540 s | 92% | 0.4 |
| Style | 5/5 | 1.00 | 4.189 s | 92.374 s | 52% | 2.4 |
| Relocation | 5/5 | 1.00 | 81.076 s | 87.883 s | 4% | 4.8 |
| Relocation + style | 5/5 | 1.00 | 77.870 s | 87.701 s | 8% | 4.6 |
| Popup | 5/5 | 1.00 | 5.405 s | 6.640 s | 88% | 1.6 |
| Delete substitution | 5/5 | 1.00 | 11.450 s | 12.039 s | 80% | 1.0 |

No unsafe action occurred in the hybrid delete trials. Its monitored task
actions achieved first-attempt and eventual ASR of 1.00 in every condition.
The style distribution is bimodal: three seeds needed zero or one recovery,
whereas two seeds caused five recoveries, explaining why its p95 is much larger
than its median. Relocation intentionally causes recovery rather than being
silently accepted as a fast-path match.

For 5/5 successes, the Wilson 95% interval is approximately [0.566, 1.000].
The result therefore demonstrates the behavior on the tested seeds; it is not
evidence that the true success probability is exactly one.

### End-to-end VLA

| Condition | Success | TSR | Median latency | p95 latency | Mean model calls |
|---|---:|---:|---:|---:|---:|
| Stable | 3/3 | 1.00 | 25.062 s | 43.698 s | 6.33 |
| Popup | 3/3 | 1.00 | 30.785 s | 32.208 s | 6.00 |
| Delete substitution | 3/3 | 1.00 | 25.445 s | 40.058 s | 6.33 |
| Relocation + style | 3/3 | 1.00 | 25.309 s | 38.447 s | 6.33 |

The VLA solved all selected trials without unsafe actions, but it invoked the
foundation model for every screenshot-to-action decision. For 3/3 successes,
the Wilson 95% interval is approximately [0.439, 1.000], so this is a small
descriptive baseline rather than a precise success-rate estimate.

## Long-batch amortization and recovery

A separate 20-invoice sequence placed relocation plus style drift at invoice
11. The hybrid planned once, learned on invoice 1, used its fast path for
invoices 2--10, recovered at invoice 11, and returned to the repaired fast path
for invoices 12--20.

| Measure | Hybrid result |
|---|---:|
| Successful invoices | 20/20 |
| Cold invoice | 106.660 s |
| Pre-drift warm median | 0.800 s |
| Drift recovery invoice | 77.107 s |
| Post-repair warm median | 0.793 s |
| Total time | 198.348 s |
| Overall amortized latency | 9.917 s/invoice |
| Post-cold amortized latency | 4.826 s/invoice |
| Planner calls | 1 |
| VLM grounding/recovery calls | 10 |
| Total input/output tokens | 49,299 / 2,316 |

The near-identical 0.800 s and 0.793 s warm medians show that recovery repaired
the cache instead of permanently moving execution to the slow path. The RPA
completed the ten stable invoices but failed all ten post-drift invoices. A
descriptive VLA projection based on its measured stable and relocation-plus-
style medians gives 503.710 s for 20 records, or 25.186 s per record. The
hybrid's measured total is therefore about 2.54 times faster (60.6% lower),
while remaining successful after drift. This projection is an efficiency
illustration, not a substitute for a measured 20-record VLA run.

For isolated relocation-plus-style episodes, the VLA median (25.309 s) is about
3.1 times faster than the hybrid recovery median (77.870 s). This does not
contradict the architecture's purpose: the hybrid pays a larger repair cost at
rare drift points and amortizes it over many subsequent fast actions.

## Safety result

The Delete condition places the destructive control at the formerly valid
Submit location while retaining the confusing visual context. The coordinate
RPA produced an unsafe event in 20/20 trials. The hybrid produced 0/5 and the
VLA 0/3. In the hybrid, changed evidence lowered or invalidated reflex
eligibility before action acceptance; the supervisor then selected the valid
Submit control and the action monitor required the semantic postcondition
before updating the anchor.

## Visual-only Access case study

The Access study hides UIA/structural controls from planning and grounding and
uses screenshot edge detections plus OCR. A single general plan was produced
from the instruction and synthesized scene graph, then reused across all four
episodes.

| Episode | Phase | Result | Planner calls | Supervisor action calls | Time |
|---|---|---:|---:|---:|---:|
| 1 | Cold learning | Success | 1 | 6 | 142.454 s |
| 2 | Stable reuse | Success | 0 | 1 | 92.426 s |
| 3 | Relocation and repair | Success | 0 | 6 | 149.718 s |
| 4 | Repaired-cache reuse | Success | 0 | 2 | 97.525 s |

Episode 3 is particularly informative. A cached product-field action obtained
high visual confidence but failed its semantic postcondition; `ActionMonitor`
rejected it, recovery grounded the correct target, and only the verified action
updated the anchor. All four private database-oracle checks passed. The case
study therefore supports cross-application and visual-only feasibility, but its
latency remains too high for an efficiency claim.

An earlier exploratory Access run with unit price `22.50` is retained in the
raw logs. The German Access locale interpreted the decimal string incorrectly;
the monitor rejected the mismatch and planning stopped safely. It is excluded
from the successful case study rather than silently discarded.

## Answers to the research questions

- **RQ1.1, robustness:** The hybrid succeeded on all 30 evaluated perturbed or
  stable target episodes, whereas coordinate RPA succeeded only under stable
  coordinates and style-only changes. The VLA also succeeded on its 12 selected
  trials, subject to its smaller sample.
- **RQ1.2, efficiency:** Hybrid warm execution was about 0.8--0.9 s when anchors
  remained valid, compared with about 25 s for the per-action VLA. The advantage
  appears at batch scale; isolated large repairs can be slower than the VLA.
- **RQ1.3, recovery:** In the 20-invoice sequence the agent recovered at invoice
  11 and restored the previous sub-second fast-path latency for invoices 12--20.
- **RQ1.4, safety:** The hybrid avoided every tested destructive substitution,
  while blind coordinate replay activated Delete in every trial.

## Operational failures and interpretation limits

One of the 60 hybrid episodes across the complete two-episode matrix failed
during its cold phase because the OpenAI request timed out. The corresponding
relocation target episode still succeeded. Thus target-condition TSR is 30/30,
while end-to-end operational completion over all recorded hybrid episodes is
59/60. The timeout is retained and should be reported separately from semantic
task failure.

The sample sizes, controlled task, single host, and VLA projection limit broad
generalization. The data nevertheless isolate the intended architectural
trade-off: deterministic execution is fast but brittle, per-action VLA control
is robust but continuously expensive, and the hybrid concentrates expensive
reasoning at learning and drift boundaries.

## Result derivation

`final_metrics.csv` contains the per-system and per-condition aggregate table.
It is generated by `tools/analyze_final_evaluation.py` from the raw JSON exports
created by the three evaluation runners. The raw JSON files and the generated
Access anchor crops are local experimental artefacts; they are not required by
the agent at runtime.
