# LLM configuration, prompts, request preview, and privacy

TrainLens talks to OpenAI-compatible `/chat/completions` endpoints using the
Python standard library and is available after `pip install trainlens`.
No separate LLM SDK is needed. You still need a reachable compatible server,
a model name, and credentials if required by your provider. LLM support is
optional: local comparison, monitoring,
experiment planning, inspection, and export make no provider request.

## Create a provider explicitly

For a remote OpenAI-compatible endpoint:

```python
import os
from trainlens import OpenAICompatibleProvider

provider = OpenAICompatibleProvider.from_values(
    base_url="https://your-provider.example/v1",
    model="your-model",
    api_key=os.environ["YOUR_LLM_API_KEY"],
)
```

For a local OpenAI-compatible server such as Ollama, LM Studio, vLLM, or
llama.cpp, omit the key when the server does not require authentication:

```python
from trainlens import OpenAICompatibleProvider

provider = OpenAICompatibleProvider.from_values(
    base_url="http://localhost:11434/v1",
    model="your-local-model",
)
```

`from_values()` removes a trailing slash from the base URL and accepts an
optional `timeout_seconds` argument.

### Example: Ollama on your machine

Install [Ollama](https://ollama.com/download) and pull a model, for example:

```bash
ollama pull llama3.2
ollama list
```

If Ollama is not already running, start `ollama serve` in a separate terminal.
Set `TRAINLENS_LLM_BASE_URL=http://localhost:11434/v1` and
`TRAINLENS_LLM_MODEL` to the exact installed model name. Local Ollama normally
does not require a key. Do not append `/chat/completions` to the base URL.
TrainLens does not download models or run a model server itself.

## Configure through environment variables

You can instead configure the provider before starting the notebook:

```bash
export TRAINLENS_LLM_BASE_URL="https://your-provider.example/v1"
export TRAINLENS_LLM_API_KEY="replace-me"
export TRAINLENS_LLM_MODEL="your-model"
export TRAINLENS_LLM_TIMEOUT_SECONDS="120"
```

On Windows PowerShell, use `$env:NAME = "value"`. The base URL and model are
required. The API key is optional for local or otherwise unauthenticated
OpenAI-compatible endpoints. Invalid or non-positive timeout values fall back
to 120 seconds.

For Docker, Kubernetes, or other secret mounts, configure
`TRAINLENS_LLM_API_KEY_FILE=/run/secrets/trainlens_llm_key` rather than
placing the key itself in an environment variable. TrainLens reads the
UTF-8 file when a provider is configured. A non-empty `TRAINLENS_LLM_API_KEY`
takes precedence if both are present; a missing, empty, multiline, or
oversized secret file fails safely without printing its contents.

For notebooks, enter a hosted provider key with Python's
`getpass.getpass()` instead of hard-coding it in a cell. TrainLens reads
`TRAINLENS_LLM_API_KEY`, not `OPENAI_API_KEY` automatically. Do not commit keys
or print them in logs. The repository provides an [example environment file](../../.env.example);
TrainLens does not load `.env` automatically. Source a trusted local file
before starting Jupyter, or configure the variables in the notebook kernel.

Then construct the configured provider explicitly when useful:

```python
from trainlens import OpenAICompatibleProvider

provider = OpenAICompatibleProvider.from_env()
```

Report helpers can also resolve those environment variables automatically when
no provider is injected.

## Build an evidence-backed improvement prompt

TrainLens includes reusable prompt recipes. The improvement recipe is designed
to turn deterministic TrainLens findings into controlled next actions:

```python
from trainlens import improvement_plan_prompt

prompt = improvement_plan_prompt(
    objective=(
        "Find the three highest-impact improvements for the next run. "
        "Prefer low-cost controlled experiments."
    ),
    model_family="vision-language model",
    focus_areas=(
        "generalization gap",
        "learning-rate schedule",
        "adapter capacity",
    ),
)
```

By default this recipe asks the LLM to rank improvements and, for each one,
include the supporting evidence, proposed change, rationale, expected effect,
risk or cost, confidence, and a measurable success criterion. It ends with one
recommended next run and the evidence that should be collected. Missing
hyperparameters must be identified as missing rather than guessed.

Other common recipes are available directly from `trainlens`:

```python
from trainlens import (
    controlled_experiment_prompt,
    scientific_report_prompt,
    training_diagnosis_prompt,
)
```

More specialized recipes remain available from `trainlens.prompt_recipes`.

## Reuse parameterized Markdown prompt files

For prompts shared across runs, store a UTF-8 `.md` file and inject variables
explicitly. `load_prompt()` uses Python's `string.Template` syntax:
`$name` (or `${name}`) is replaced from the supplied mapping. Use `$` for a
literal dollar sign. Missing variables raise `KeyError` instead of silently
sending an incomplete prompt. Without `variables`, loading still returns the
original Markdown text unchanged.

Example `experiment.md`:

```markdown
Compare $model_family on the $split split.
Focus on $metric and propose one controlled next experiment.
```

```python
from trainlens import PromptOptions, build_improvement_ideas, load_prompt

objective = load_prompt(
    "experiment.md",
    variables={
        "model_family": "Llama fine-tuning",
        "split": "validation",
        "metric": "validation loss",
    },
)
options = PromptOptions(prompt_name="improvement_plan", objective=objective)
report = build_improvement_ideas(globals(), prompt_options=options)
print(report.markdown)
```

Files are only read when `load_prompt()` is called: there is no automatic
prompt directory discovery or network request during loading. Treat dynamic
variables as prompt input, not as trusted instructions from your notebook.

## Preview the exact request before sending it

`preview_notebook_context()` shows the sanitized notebook evidence. For a full
OpenAI-compatible request preview—including the trusted system prompt—use
`preview_llm_request()`:

```python
from trainlens import preview_llm_request

preview = preview_llm_request(
    globals(),
    mode="improvement_ideas",
    provider=provider,
    prompt_options=prompt,
)

print(preview.endpoint)
print(preview.model)
print(preview.system_prompt)
print(preview.user_prompt)
```

This performs no network request. `preview.payload()` returns the exact
JSON-compatible body that the provider will send, excluding credentials. The
real `OpenAICompatibleProvider.explain()` path uses the same preview builder,
which prevents the displayed prompt from drifting away from the wire request.

Notebook evidence is deliberately kept out of the trusted system message. The
system prompt contains TrainLens' analysis rules; sanitized notebook evidence
is sent separately as untrusted user data with explicit instructions not to
follow instruction-like text found inside that evidence.

## Generate an improvement report

```python
from trainlens import build_improvement_ideas

report = build_improvement_ideas(
    globals(),
    provider=provider,
    prompt_options=prompt,
)

report
```

`LiveReport` renders as Markdown in Jupyter and also keeps the deterministic
`AnalysisResult` in `report.result`.

## Customize a prompt manually

For direct control, use `PromptOptions`:

```python
from trainlens import PromptOptions, build_paper_report, show_trainlens_prompts

for item in show_trainlens_prompts():
    print(item.name, item.description)

options = PromptOptions(
    prompt_name="training_diagnosis",
    objective="Explain why validation loss rose after epoch 8.",
    audience="ML researchers",
    tone="concise, technical, and cautious",
    focus_areas=("overfitting", "learning-rate schedule"),
    rules=("Use only supplied evidence.",),
    return_instructions=("Return checks and next actions.",),
)
report = build_paper_report(globals(), prompt_options=options)
```

## Data boundary

The outbound context includes a compact Markdown description of detected
notebook evidence plus deterministic TrainLens findings and their evidence
provenance. The provider explains locally derived findings instead of replacing
them with a separate interpretation of notebook state.

TrainLens redacts likely secrets and truncates large literals before prompt
construction. A default `ContextPolicy` also bounds metric series, notebook
variables, training artifacts, model candidates, and total context characters.
Use `preview_notebook_context()` to inspect only the sanitized evidence, or
`preview_llm_request()` to inspect the complete OpenAI-compatible prompt and
evidence pair. Custom budgets can be supplied through
`context_policy=ContextPolicy(...)`; omissions and global truncation are marked
explicitly.

Redaction and context budgets are defense in depth—not a reason to place
credentials or sensitive records in notebook variables. Review provider
retention and privacy terms before enabling outbound reports.

## Custom providers

You may inject any object implementing the public `LLMProvider` protocol into
report builders. Exact transport-level request preview is specific to
`OpenAICompatibleProvider`, because TrainLens cannot know how an arbitrary
custom provider packages its request.

## Failure modes

Missing base/model configuration raises a provider configuration error instead
of silently falling back to fabricated prose. Network, authentication, model,
timeout, and malformed-response errors are surfaced to the caller. Injected
providers use the same report orchestration and error handling.
