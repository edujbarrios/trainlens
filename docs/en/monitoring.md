# Monitoring and callbacks

`TrainLensMonitor` consumes one metric mapping per step and emits immutable,
evidence-backed alerts. Detection is local and deterministic.

```python
from trainlens import MonitorConfig, TrainLensMonitor

monitor = TrainLensMonitor(MonitorConfig(patience=3, min_delta=0.01))
for epoch, metrics in enumerate(training_loop()):
    for alert in monitor.observe(epoch, metrics):
        print(alert.code, alert.severity, alert.evidence)
```

It detects:

- non-finite metrics (`critical`)
- loss stagnation across the last `patience` distinct steps recording that loss (`warning`)
- falling training loss with rising validation loss across `patience` paired steps (`warning`)

`patience` must be an integer of at least 2. `min_delta` must be finite and
non-negative. Individual detectors can be disabled in `MonitorConfig`.
Logging other metrics does not advance a loss window or imply that an alert
has cleared. In particular, sparse validation logs are supported: the monitor
pairs training and validation loss only when both were recorded at the same
step (including separate updates at that step). It does not forward-fill or
interpolate validation. A divergent trend is a warning, not proof of overfitting.

Common loss aliases such as `loss`, `train_loss`, `loss/train`, `eval_loss`
and `loss/val` are normalized for internal detection. Conflicting aliases at
one step invalidate that evidence instead of selecting a value arbitrarily.
The public observations retain their original names. Built-in trend detectors
require finite values; an invalid observation interrupts a window. Metadata
such as `epoch` is not a critical metric, and loss-scaling controls do not
trigger stagnation alerts. Explicitly held-out test metrics never drive built-in
training alerts, including stopping.

For long runs, `MonitorConfig(patience=3, max_observations=500)` bounds the
number of stored observations and custom nonpersistent alert keys. The built-in
windows also respect this retention limit and keep at most `patience` relevant
points per loss, plus paired-loss observations. Choose a retention limit large
enough to include `patience` actual validation measurements if validation is
infrequent. The default retains full history for backward compatibility, but
built-in detectors do not scan it. Custom detectors receive only retained
observations when this option is configured.

## Receive alerts immediately

```python
monitor = TrainLensMonitor(on_alert=lambda alert: logger.warning(alert.message))
```

The `observations` property returns an immutable view of recorded snapshots.
`latest_observation` returns the last immutable snapshot without copying the
history. Non-finite events are deduplicated per step and individual evidence
item, even when a framework regroups or reorders metrics. Persistent built-in
warnings are rearmed after the condition clears, not after a missing metric.
If retention evicts every relevant observation, that window and its warning
state expire. Custom detectors retain their own alert lifecycle and should use distinct
alert codes.

Use `monitor.reset()` to explicitly start a new independent run while keeping
its configuration, custom detectors and alert handler.

## Core callback for custom loops

`TrainLensCallback` is dependency-free and remains useful when you invoke the
framework-shaped hooks yourself:

```python
from trainlens import TrainLensCallback

callback = TrainLensCallback(
    alerts=True,
    stop_on_anomaly=False,
    explain_every=5,
    on_explain=lambda observation: print(observation),
)

callback.on_epoch_end(epoch, logs)
callback.on_log(state=state, control=control, logs=logs)
callback.on_train_epoch_end(trainer)
```

## Framework-native adapters

For registration through a framework's normal callback API, use the native
factory. Each factory imports its framework only when called, so Keras,
Transformers, and Lightning are not installed with TrainLens. The adapters
use these frameworks when your training environment already provides them.

### Keras 3

```python
from trainlens import keras_callback

callback = keras_callback(stop_on_anomaly=True)
model.fit(x, y, callbacks=[callback])
```

The returned object subclasses `keras.callbacks.Callback`, so Keras supplies
its full callback lifecycle while epoch logs are delegated to TrainLens.

### Hugging Face Transformers

```python
from trainlens import transformers_callback

callback = transformers_callback(stop_on_anomaly=True)
trainer.add_callback(callback)
trainer.train()
```

The returned object subclasses `transformers.TrainerCallback`; `on_log` uses
`state.global_step`, and a critical anomaly can set
`control.should_training_stop`.

### Lightning

```python
from trainlens import lightning_callback

callback = lightning_callback(stop_on_anomaly=True)
trainer = Trainer(callbacks=[callback])
trainer.fit(model)
```

The adapter subclasses the installed Lightning callback base (`lightning` or
`pytorch-lightning`) and forwards epoch `callback_metrics` to TrainLens.

Stopping is opt-in and applies only to critical anomalies. `on_explain` is your
own function; the callback never contacts an LLM by itself. When a framework
step is missing, TrainLens uses the last recorded step plus one (or zero for
the first update), independently of history retention. Explicit framework
steps must be integers; they are not silently truncated.

To reuse a callback for an unrelated run, call `callback.reset()` (or
`native_callback.trainlens.reset()`). This clears the monitor history,
retained alerts, total alert count, stop request and explanation schedule,
but does not mutate an external model/trainer's stop flags. Resume the same
run without resetting. Use one monitor/callback per independent run. The
monitor relies on the framework or caller to supply fresh values and correct
split names; it cannot tell whether a framework reuses an older metric value.
