# TrainLens

**Understand ML training. Diagnose problems. Plan the next experiment.**

TrainLens analyzes training histories, notebook state, and saved runs. It
provides deterministic diagnostics, plots, and actionable evidence locally,
without a tracking server or an API key. AI explanations are optional.

<p align="center">
  <a href="https://github.com/edujbarrios/trainlens/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/edujbarrios/trainlens/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://pypi.org/project/trainlens/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/trainlens?logo=pypi"></a>
  <a href="pyproject.toml"><img alt="Python 3.11–3.14" src="https://img.shields.io/badge/python-3.11--3.14-blue"></a>
  <a href="LICENSE"><img alt="Apache-2.0 license" src="https://img.shields.io/badge/license-Apache--2.0-yellow"></a>
</p>

## Quick start

Python 3.11–3.14:

```bash
python -m pip install trainlens
```

```python
from trainlens import analyze, plot_training_curves, render_report

state = {
    "history": {
        "train_loss": [1.0, 0.7, 0.4],
        "val_loss": [1.1, 0.75, 0.52],
    }
}

result = analyze(state)
print(render_report(result))
plot_training_curves(state, metrics=("loss",))
```

Already training in Jupyter? Use `analyze(globals())`, or supply
`AnalysisConfig(metrics=...)` to select explicitly. TrainLens can inspect
Keras histories, Hugging Face Trainer logs, Lightning and PyTorch metrics.
It does not install those frameworks or train models for you.

[Try the quickstart in Google Colab](https://colab.research.google.com/github/edujbarrios/trainlens/blob/main/examples/quickstart.ipynb).

## What you can do

- **Diagnose training:** inspect convergence, generalization, instability and non-finite observations.
- **Monitor live:** use callbacks, structured alerts and bounded monitoring windows.
- **Evaluate experiments:** compare portable runs, check regressions and select checkpoints using validation evidence.
- **Understand datasets:** profile data and multimodal context.
- **Share results:** plot curves, export Markdown or PDF, or provide evidence to an AI agent.

## Compare saved runs

Save portable runs with `save_run()` and load them with `load_run()`.
A TrainLens run JSON is not the same format as a plain metric history.

```bash
trainlens compare baseline.json candidate.json
trainlens check candidate.json --against baseline.json --require 'f1>=0.85'
```

[Experiment workflows and run persistence](docs/en/experiment-workflows.md).

## Use with AI (optional)

**Agent Mode** prepares evidence for an existing coding or research agent,
without requiring an LLM provider in TrainLens.

```python
from trainlens import build_agent_context

context = build_agent_context(state)
print(context.to_markdown())
```

Evidence-ID verification checks references, not scientific correctness.
See the [Agent Mode guide](docs/en/agent-mode.md).

**Direct LLM reports** support local servers (e.g. Ollama) and hosted
OpenAI-compatible APIs. Configure the endpoint and model, and a key if
required, then call `build_llm_report(state)`.

[Provider setup, API keys, custom prompts and request previews](docs/en/llm-and-privacy.md).

Local analysis and Agent Mode make no LLM requests from TrainLens. Direct
LLM reports send bounded, best-effort-redacted evidence to your chosen
provider; review `preview_llm_request()` before sharing sensitive data.

## What's new in 0.22.2

- More reliable NaN/infinity diagnostics and sparse live monitoring.
- Isolated metric sources and held-out test protection.
- Faster history and trace extraction, with original log steps preserved.

Clean portable runs still use schema 1; runs containing non-finite
summaries use schema 2 and require TrainLens 0.22.2 or newer. Custom
metrics should be supplied in explicit mappings. Keep held-out test
results for final reporting, not training or checkpoint decisions.

[Full changelog](CHANGELOG.md).

## Documentation

- [Getting started](docs/en/getting-started.md) · [Python API](docs/en/python-api.md)
- [Live monitoring](docs/en/monitoring.md) · [Dataset context](docs/en/dataset-context.md)
- [Exports and troubleshooting](docs/en/exports-and-troubleshooting.md)
- [English documentation](docs/en/README.md) · [Documentación en español](docs/es/README.md)

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Apache-2.0 license](LICENSE).
