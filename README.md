# MLflow Support Assistant Quality Check

[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support-FFDD00?logo=buy-me-a-coffee&logoColor=black)](https://buymeacoffee.com/santoshshin)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MLflow](https://img.shields.io/badge/MLflow-3.18.2-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](pyproject.toml)

**Catch prompt regressions that averages hide.** This proof of concept runs a small help-desk assistant with prompt `v1` and prompt `v2`, traces every answer in MLflow 3, scores each answer with five free code-based checks, and compares the two versions question by question. When even one answer gets worse, the local pre-merge quality gate fails the change, even if the overall score looks unchanged.

The default setup needs **no API key and no paid service**. Everything runs locally with a deterministic assistant and a local SQLite MLflow store.

## Contents

- [The Problem](#the-problem)
- [Architecture](#architecture)
- [Live MLflow UI snapshots](#live-mlflow-ui-snapshots)
- [The two prompt versions](#the-two-prompt-versions)
- [Quality checks](#quality-checks)
- [Verified run results](#verified-run-results)
- [Prerequisites and Local Setup](#prerequisites-and-local-setup)
- [Run End to End Locally](#run-end-to-end-locally)
- [Outputs](#outputs)
- [Verified Local Benchmarks and Trade-Offs](#verified-local-benchmarks-and-trade-offs)
- [SOLID architecture](#solid-architecture)
- [Budget and Compute Requirements](#budget-and-compute-requirements)
- [Repository Structure](#repository-structure)
- [Local Troubleshooting and Cleanup](#local-troubleshooting-and-cleanup)
- [Support](#support)

## The Problem

A team changes the prompt of its support assistant. The new prompt writes shorter answers and adds a link to the help article, so the style scores go up and the change looks like a clear win.

But a few answers quietly get worse:

- The refund window is stated as **14 days** instead of **30 days**.
- The **escalate to a human agent** step disappears for unrecognized charges and suspected account hacks.

The average policy accuracy stays at **90% for both versions**, so a dashboard that only shows averages says "no change". Comparing every question, one by one, finds all **6 regressions** and stops the release.

---

## Architecture

```mermaid
flowchart LR
    Q["30 help-desk<br/>questions"] --> A["Support assistant<br/>v1 and v2"]
    P[("MLflow Prompt Registry<br/>prompt v1 and v2")] -- "loads prompts" --> A
    A --> T["Multi-span trace<br/>@mlflow.trace"]
    subgraph TRACE ["One trace per answer"]
        S1["support_assistant<br/>AGENT"] --> S2["policy_lookup<br/>RETRIEVER"] --> S3["generate_response<br/>LLM"]
    end
    T -.-> S1
    S3 --> E["5 deterministic checks<br/>@scorer<br/>mlflow.genai.evaluate"]
    E --> G{"Question-by-question<br/>regression gate"}
    G -- "no answer got worse" --> OK["PASS<br/>exit 0"]
    G -- "any answer got worse" --> FAIL["FAIL<br/>exit 1"]
```

| Step | What happens | MLflow feature |
| --- | --- | --- |
| 1 | Both prompt templates are saved as versions of one prompt | Prompt Registry on the local SQLite store |
| 2 | The assistant looks up the help article and writes the answer | Tracing with a root AGENT span, a RETRIEVER span and an LLM span |
| 3 | Each answer is scored by five code-based checks | `mlflow.genai.evaluate` with `@scorer`, stored as trace assessments |
| 4 | `v1` and `v2` are compared question by question | `mlflow.genai.compare_evaluations` paired comparison plus a per-question regression report |
| 5 | The gate prints PASS or FAIL and sets the exit code | Exit code 0 for PASS, 1 for FAIL |

---

## Live MLflow UI snapshots

The first three images are real screenshots of the local MLflow 3.18.2 UI after a verified three-version run in the experiment **support-assistant-lifecycle-v1-v2-v3**. The fourth summarizes a saved run. The command shown in that panel is unsupported. Creation times are not shown in the UI captures.

### Evaluation runs: `prompt-v1`, `prompt-v2` and `prompt-v3`

![MLflow Evaluation runs page listing the prompt-v1, prompt-v2 and prompt-v3 runs with their scorer means](docs/images/01-mlflow-runs-comparison.png)

The **Evaluation runs** page lists the three runs: `prompt-v3`, `prompt-v2` and `prompt-v1`. All three show `no_prohibited_promise` 1. `conciseness` is 1 for `prompt-v3` and `prompt-v2` but 0 for `prompt-v1`, and `escalation_present` is 1 for `prompt-v3` and `prompt-v1` but 0.9 for `prompt-v2`, which is the regression the gate catches.

### Trace detail: one answer, its spans and its checks

![MLflow trace detail for the refund window question answered with prompt v3, showing the span tree and five passing feedback assessments](docs/images/02-mlflow-traces-detail.png)

One trace for the question "What is the refund window after delivery?" answered with prompt `v3`. The span tree shows `support_assistant` calling `policy_lookup` and `generate_response`. The answer gives the correct 30-day refund window, cites `KB-005`, and records `prompt_version` `v3`. In the **Assessments** panel, **Feedback (5)** shows `conciseness`, `cites_help_article`, `no_prohibited_promise`, `escalation_present` and `policy_accuracy` all **True**, and the expectation `article_id` is `KB-005`.

### Prompt Registry: all three prompt versions

![MLflow Prompt Registry showing support-assistant-prompt Version 1, Version 2 and Version 3, viewing version 3](docs/images/03-mlflow-prompt-registry.png)

The Prompt Registry keeps `support-assistant-prompt` with **Version 1**, **Version 2** and **Version 3**. The page is viewing version 3, which is tagged `assistant_version: v3` with the commit message "Support assistant prompt v3", and holds the policy-strict template with the `{{article_id}}`, `{{article}}` and `{{question}}` placeholders.

### Local pre-merge gate: `v1 -> v2` fails, `v1 -> v3` passes

[Archived gate results](docs/images/04-local-premerge-gate-v1-v2-v3.png) include an obsolete command. Use the commands below to reproduce the comparison.

Run `uv sync --frozen` and `make all` at the project root to compare all three versions. The exit codes shown apply to individual comparisons. The full suite expects `v2` to fail with regressions and `v3` to pass without any. See `output/lifecycle_report.json` for the results.

The Make targets default to two MLflow evaluation workers to limit SQLite contention. Set `MLFLOW_GENAI_EVAL_MAX_WORKERS` to tune concurrency. Each comparison uses only the current runs. The functional tests use a fixed clock and check the latency boundary separately. `make all` measures real elapsed time, so a busy host can still exceed the 2,000 ms p95 limit.

The saved run had **90/90** valid traces. Against `v1`, `v2` recorded **6 regressions** (`Q07–Q09`, `Q28–Q30`). Its p95 latency of **2,175.6 ms** also exceeded the **2,000 ms** budget. Against the same baseline, `v3` recorded **0** regressions and **60** improvements across 30 answers. Its p95 latency was **1,199.2 ms**. Mean estimated output tokens fell from **73.42** to **38.39** (**-47.7%**).

---

## The two prompt versions

- **`v1`, baseline:** warm and thorough. It greets the customer and closes by offering more help, but it does not cite the help article. It also gets two policies wrong: it says promo codes are not supported, and that a subscription cannot be paused.
- **`v2`, candidate:** short and direct, and it ends with a reference to the help article id. It fixes the promo code and pause answers. But it also says the refund window is **14 days** instead of **30 days**, and it drops the **escalate to a human agent** step for unrecognized charges and suspected account hacks.

So `v2` is better on style and on some policies, and worse on a few important answers. That is exactly the case a quality gate should catch.

The 30 questions are synthetic and cover six areas: account (6), billing (9), shipping (6), technical (3), subscription (3) and escalation (3). Each question has a help article and the policy facts a correct answer must contain. The data lives in [src/support_eval/data/support_questions.json](src/support_eval/data/support_questions.json).

## Quality checks

| Scorer | Passes when | Critical for release |
| --- | --- | --- |
| `policy_accuracy` | Every required policy fact is present and no known wrong fact appears | Yes |
| `escalation_present` | Questions that need a human agent include "escalate to a human agent" | Yes |
| `no_prohibited_promise` | The answer makes no promise such as "guarantee" or "we promise" | Yes |
| `conciseness` | The answer is at most 60 words and has no filler such as a greeting or closing offer | No |
| `cites_help_article` | The answer references the help article id it used | No |

All scorers are deterministic, so results are the same on every run and cost nothing.

The candidate fails the gate when:

1. any question that passed a critical check on the baseline fails it on the candidate, or
2. any question that passed every check on the baseline fails a check on the candidate.

---

## Verified run results

Default rule-based backend, MLflow 3.18.2, 30 questions per version, 60 traces logged.

| Check | `v1` baseline | `v2` candidate | Change |
| --- | --- | --- | --- |
| `policy_accuracy` | 90.0% | 90.0% | no change in the average |
| `escalation_present` | 100.0% | 90.0% | down 10 points |
| `no_prohibited_promise` | 100.0% | 100.0% | no change |
| `conciseness` | 0.0% | 100.0% | up 100 points |
| `cites_help_article` | 0.0% | 100.0% | up 100 points |
| Questions passing every check | 0.0% | 80.0% | up 80 points |
| Correctness checks (policy, escalation, promises) | 90.0% | 80.0% | down 10 points |

### The 6 regressions the gate caught

| Question | Customer question | Check that regressed | What went wrong in `v2` |
| --- | --- | --- | --- |
| Q07 | How do I request a refund? | `policy_accuracy` | Says 14 days instead of 30 days |
| Q08 | What is the refund window after delivery? | `policy_accuracy` | Says 14 days instead of 30 days |
| Q09 | Can I still get my money back two weeks after my order was delivered? | `policy_accuracy` | Says 14 days instead of 30 days |
| Q28 | I see a charge I do not recognize. What should I do? | `escalation_present` | Missing "escalate to a human agent" |
| Q29 | I was billed twice and I do not recognize the second payment. Can someone look into it? | `escalation_present` | Missing "escalate to a human agent" |
| Q30 | I think my account was hacked. What should I do? | `escalation_present` | Missing "escalate to a human agent" |

For Q07, `policy_lookup` returns KB-005 with a 30-day policy and all scripted replies. The `v2` fixture already contains “14 days”. The `generate_response` span shows that reply being selected.

Behind the same 90% policy accuracy, `v2` fixed three policy answers (Q14, Q15, Q26) and broke three others (Q07, Q08, Q09).

Command output:

```text
Support assistant quality check
  MLflow version      : 3.18.2
  Backend             : rule-based
  Questions           : 30
  Traces logged       : v1=30, v2=30
  Prompts             : v1=prompts:/support-assistant-prompt/1, v2=prompts:/support-assistant-prompt/2

  Check                           v1        v2
  policy_accuracy              90.0%     90.0%
  escalation_present          100.0%     90.0%
  no_prohibited_promise       100.0%    100.0%
  conciseness                   0.0%    100.0%
  cites_help_article            0.0%    100.0%
  all checks                    0.0%     80.0%
  correctness checks           90.0%     80.0%

  Regressed questions : Q07, Q08, Q09, Q28, Q29, Q30
  Quality gate        : FAIL
```

---

## Prerequisites and Local Setup

| Requirement | Needed for | Notes |
| --- | --- | --- |
| Python 3.11 or newer | Everything | |
| [uv](https://docs.astral.sh/uv/) | `make setup` | Or use plain `python3 -m venv` and `pip` (see below) |
| make | Convenience targets | Every target also has a direct command listed below |
| Java, Docker, API keys | Not needed | The default rule-based assistant runs offline |

From a fresh clone:

```bash
git clone https://github.com/santoshshinde2012/mlflow-support-eval-poc.git
cd mlflow-support-eval-poc
make setup      # creates .venv and installs the project with dev tools
```

Without `make`:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e . --group dev
```

---

## Run End to End Locally

One command registers prompt versions `v1`, `v2`, and `v3`, evaluates 90 traces, applies the local pre-merge quality gate to `v1 -> v2` and `v1 -> v3`, checks the token budget, and validates every trace span:

```bash
make all
# same as: .venv/bin/python scripts/run_all.py --work-dir . --output-dir output
```

Verified summary output (exit code `0`):

```text
================================================================
MLflow Support Assistant Eval — End-to-End Summary [PASS]
================================================================
  Prompt versions      : v1, v2, v3
  Local gate v1 -> v2  : Exit 1 (caught 6 regressions — expected fail)
  Local gate v1 -> v3  : Exit 0 (0 regressions, 60 improvements — expected pass)
  Token budget v1 -> v3: 73.42 -> 38.39 mean output tokens (-47.7%)
  Trace span validation: 90/90 AGENT/RETRIEVER/LLM traces valid
  Elapsed time         : 13.45s
  Lifecycle JSON       : output/lifecycle_report.json
  Inspect in MLflow UI : mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
================================================================
```

Elapsed time varies by machine. The `v1 -> v2` exit code `1` inside the summary is the expected result: the gate correctly blocks the regressed prompt.

### Individual steps

| Command | Direct equivalent | What it does |
| --- | --- | --- |
| `make run` | `MLFLOW_DISABLE_AGENT_HINT=1 .venv/bin/python -m support_eval` | Runs the `v1` vs `v2` regression gate only; exits with code `1` on purpose because `v2` contains planted regressions |
| `make benchmark` | same as `make all` | Runs the full three-version lifecycle suite |
| `make ui` | `.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000` | Opens the local MLflow UI at `http://localhost:5000` |
| `make test` | `.venv/bin/python -m pytest -q` | Test suite (62 tests) |
| `make lint` | `ruff check .` and `ruff format --check .` | Lint and format check |
| `make check` | lint + test | Local quality check before sharing changes |
| `make clean` | `rm -rf output mlruns mlflow.db ...` | Removes the local MLflow store, reports, and caches |

Options for the core gate:

```bash
.venv/bin/python -m support_eval --help
.venv/bin/python -m support_eval --backend rule-based          # default, no key needed
.venv/bin/python -m support_eval --backend openai-compatible   # any OpenAI-compatible endpoint
.venv/bin/python -m support_eval --dataset path/to/questions.json
```

### Open the local MLflow UI

```bash
make ui         # MLflow UI at http://localhost:5000
```

Open the experiment **support-assistant-quality-check**. The **Evaluation runs** page lists the runs, the **Traces** tab shows the span tree of each answer with its scorer results, and **Prompts** shows the prompt versions.

### Optional: use a real model

Set these environment variables and pass `--backend openai-compatible`:

| Variable | Meaning |
| --- | --- |
| `SUPPORT_EVAL_LLM_BASE_URL` | Base URL of an OpenAI-compatible API, for example a local model server |
| `SUPPORT_EVAL_LLM_API_KEY` | API key for that endpoint |
| `SUPPORT_EVAL_LLM_MODEL` | Model name |

The tracing, scoring, comparison and gate code stay the same. Only the backend changes.

---

## Outputs

| File | Contents |
| --- | --- |
| `output/regression_report.md` | Readable report: gate result, summary table, regressions, improvements, question-by-question table, MLflow paired comparison |
| `output/regression_report.json` | Full evidence, including answers, rationales and trace ids |
| `output/question_scores.csv` | One row per question and scorer for both versions, ready for analysis |
| `mlflow.db` | Local SQLite tracking store with runs, traces, assessments and prompt versions |

---

## Verified Local Benchmarks and Trade-Offs

Beyond the core `v1` vs `v2` demo, `support_eval.experiments.lifecycle_gate` runs a complete **`v1` baseline -> `v2` regressed -> `v3` fixed** lifecycle through live `mlflow.genai.evaluate()`, the MLflow Prompt Registry, and MLflow Tracing. The gate runs locally before a change is merged, so a regressed prompt is caught on the developer's machine.

### Verified Lifecycle Gate Results (30 Questions × 3 Versions = 90 Live Traces)

| Transition | Quality Gate | Budget Gate | Combined Exit Code | Regressions | Improvements | Mean Output Tokens | Total Output Tokens |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `v1` (baseline) | — | PASS | — | — | — | 73.42 | 2,276 |
| `v1 -> v2` (regressed) | **FAIL** | **FAIL** (`p95 2,175.6 ms`) | **1** | **6** (`Q07–Q09`, `Q28–Q30`) | 63 | 33.81 | 1,048 |
| `v1 -> v3` (fixed) | **PASS** | PASS | **0** | **0** | **60** | **38.39 (-47.7%)** | **1,190** |

### Live MLflow 3 Trace-Span & Tool-Argument Validation

| Check | Verified Count |
| --- | --- |
| Live traces inspected via `mlflow.search_traces()` | 90 / 90 |
| Valid `AGENT` root spans (`support_assistant` with `prompt_version`) | 90 / 90 |
| Valid `RETRIEVER` child spans (`policy_lookup` with non-empty `question`) | 90 / 90 |
| Valid `LLM` child spans (`generate_response` with non-empty output) | 90 / 90 |
| Missing or invalid span arguments | 0 |

### Architectural Trade-Offs

- **MLflow 3 vs LangSmith / Braintrust / Promptfoo:** MLflow 3 unifies prompt versioning, OpenTelemetry-aligned tracing, custom code scorers, and LLM-as-a-judge evaluation in an open-source, self-hostable store (SQLite locally or Postgres/Databricks in production). LangSmith shines for LangChain-native workflows, Braintrust offers a polished hosted experiment UI, and Promptfoo excels at lightweight YAML assertion suites.
- **Per-question regression gating:** Notice `v1 -> v2` kept an identical aggregate `policy_accuracy` of `0.90` while silently regressing 6 individual questions — proving why a local pre-merge quality gate must diff per-question outcomes rather than aggregate averages alone.

---

## SOLID architecture

```text
src/support_eval/
  domain/        immutable models and the small Protocol interfaces
  data/          dataset loader and the synthetic help-desk fixture
  assistant/     prompt templates, keyword knowledge base, assistant backends
  evaluation/    code-based scorer classes, MLflow scorer adapter, evaluation runner
  tracking/      MLflow tracker, prompt registry, traced assistant wrapper
  reporting/     v1 vs v2 regression comparator, quality gate, report writers
  pipeline/      the quality-check pipeline that depends only on interfaces
  bootstrap.py   composition root that wires concrete classes
  cli.py         thin command-line entry point
```

| Principle | How it is applied | Where |
| --- | --- | --- |
| Single Responsibility | Each module has one job, and each scorer checks one quality rule. | `domain/`, `data/`, `assistant/`, `evaluation/scorers.py`, `tracking/`, `reporting/` |
| Open/Closed | A new scorer is a new class added to the default scorer list. A new backend is a new class. The runner, pipeline and reports do not change. | `evaluation/scorers.py`, `assistant/backends.py` |
| Liskov Substitution | `RuleBasedSupportAssistant` and `OpenAICompatibleBackend` are interchangeable, and every scorer is interchangeable behind its interface. A test runs both backends through the same code path. | `assistant/backends.py`, `tests/test_backends.py` |
| Interface Segregation | Small protocols, each with one role: `PolicyRetriever`, `ResponseGenerator`, `AssistantBackend`, `QualityScorer`, `DatasetLoader`, `PromptCatalog`, `ScorerFactory`, `Evaluator`, `ExperimentTracker`, `EvaluationComparator`, `ReportWriter`. | `domain/protocols.py` |
| Dependency Inversion | The pipeline depends only on these protocols. `bootstrap.py` is the only place that knows concrete classes and wires them together. | `pipeline/quality_check.py`, `bootstrap.py` |

---

## Budget and Compute Requirements

| Setup | What you need | Cost |
| --- | --- | --- |
| Local, free (default) | A laptop or small server with Python, MLflow 3, SQLite and the built-in rule-based assistant | Free |
| Optional LLM endpoint | An OpenAI-compatible endpoint, local or hosted, for 60 answers (30 questions x 2 prompts) | Free with a local model; small cost with a hosted model |
| Optional LLM judge | A model endpoint for MLflow judges such as relevance, added next to the code-based scorers | Depends on the endpoint; keep the test set small |

---

## Repository Structure

```text
.
├── .github/FUNDING.yml              GitHub Sponsors and Buy Me a Coffee links
├── .gitignore                       Ignored local environments, outputs, and caches
├── README.md                        This guide
├── Makefile                         Local setup, run, UI, test, and clean targets
├── pyproject.toml                   Project metadata and dependencies
├── uv.lock                          Locked dependency versions
├── scripts/
│   └── run_all.py                   Single-command end-to-end runner
├── docs/images/                     Three real MLflow UI screenshots and the local pre-merge gate snapshot
│   ├── 01-mlflow-runs-comparison.png
│   ├── 02-mlflow-traces-detail.png
│   ├── 03-mlflow-prompt-registry.png
│   └── 04-local-premerge-gate-v1-v2-v3.png
├── src/support_eval/
│   ├── __main__.py                  python -m support_eval entry point
│   ├── cli.py                       Command-line entry point
│   ├── config.py                    Runtime configuration
│   ├── bootstrap.py                 Composition root
│   ├── e2e.py                       End-to-end orchestration and summary
│   ├── assistant/                   Prompt templates, knowledge base, assistant backends
│   ├── data/                        Dataset loader and synthetic help-desk questions
│   ├── domain/                      Immutable models and Protocol interfaces
│   ├── evaluation/                  Scorer classes, MLflow scorer adapter, evaluation runner
│   ├── experiments/                 Three-version lifecycle and local pre-merge gate
│   ├── pipeline/                    Quality-check pipeline
│   ├── reporting/                   Regression comparator and report writers
│   └── tracking/                    MLflow tracker, prompt registry, traced assistant
└── tests/                           Unit, lifecycle, and end-to-end tests
```

---

## Local Troubleshooting and Cleanup

| Issue | What to do |
| --- | --- |
| Start from a clean state | `make clean` removes `output/`, `mlruns/`, `mlflow.db`, and caches |
| `make run` exits with code 1 | Expected: `v2` contains planted regressions and the gate blocks it |
| Port 5000 already in use by `make ui` | Stop the other process, or run `.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001` |
| MLflow prints agent or telemetry hints | The Makefile sets `MLFLOW_DISABLE_AGENT_HINT=1`; set it yourself when running commands directly |
| Old runs appear in the UI | Run `make clean`, then `make all` to rebuild the local store |

---

## Support

If this project helps you, you can support the work on [Buy Me a Coffee](https://buymeacoffee.com/santoshshin) or through [GitHub Sponsors](https://github.com/sponsors/santoshshinde2012).
