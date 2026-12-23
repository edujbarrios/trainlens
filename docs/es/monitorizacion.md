# Monitorización y callbacks

`TrainLensMonitor` consume un mapping métrico por paso y emite alertas
inmutables con evidencia. La detección es local y determinista.

```python
from trainlens import MonitorConfig, TrainLensMonitor

monitor = TrainLensMonitor(MonitorConfig(patience=3, min_delta=0.01))
for epoch, metrics in enumerate(training_loop()):
    for alert in monitor.observe(epoch, metrics):
        print(alert.code, alert.severity, alert.evidence)
```

Detecta valores no finitos (`critical`), estancamiento de losses (`warning`) y
loss de entrenamiento descendente junto a loss de validación ascendente
(`warning`). `patience` debe ser un entero de al menos 2 y `min_delta` debe ser
finito y no negativo. Cada detector puede desactivarse en `MonitorConfig`.

El estancamiento se evalúa sobre los últimos `patience` pasos distintos que
registraron esa pérdida, no sobre todos los logs. La divergencia se calcula
solo con pares de loss de entrenamiento y validación registrados en el mismo
paso (aunque lleguen en actualizaciones separadas). Así se admiten validaciones
espaciadas sin rellenar valores ausentes ni confundir una advertencia con
una prueba de sobreajuste.

Se reconocen alias como `loss/train`, `train_loss`, `loss/val` y `eval_loss`.
Si dos alias del mismo paso difieren, no se usan como evidencia de tendencia.
Las observaciones públicas conservan los nombres originales. Los valores no
finitos interrumpen la ventana; metadatos como `epoch` no provocan alertas
críticas y `loss_scale` no se interpreta como una pérdida estancada.
Las métricas de test no generan alertas de entrenamiento integradas.

`max_observations` limita tanto el historial como las ventanas de detección.
Si validas con poca frecuencia, elige una retención suficiente para incluir
`patience` validaciones reales. Sin ese límite, los detectores integrados
mantienen ventanas acotadas sin recorrer el historial completo.

## Recibir alertas inmediatamente

```python
monitor = TrainLensMonitor(on_alert=lambda alert: logger.warning(alert.message))
```

`observations` ofrece una vista inmutable de las capturas; `latest_observation`
devuelve la última sin copiar el historial. Las alertas numéricas se
deduplican por paso y elemento de evidencia, aunque cambie el orden o la
agrupación de las métricas. Una métrica ausente no rearma una alerta
persistente. Si la retención elimina todas las observaciones relevantes,
caducan la ventana y su estado de alerta. Los detectores personalizados deben
usar códigos propios.

`monitor.reset()` inicia otra ejecución independiente conservando la
configuración, los detectores personalizados y el manejador de alertas.

## Callback núcleo para bucles propios

`TrainLensCallback` no depende de frameworks y sigue siendo útil cuando la
aplicación invoca directamente los hooks:

```python
from trainlens import TrainLensCallback

callback = TrainLensCallback(
    alerts=True, stop_on_anomaly=False, explain_every=5,
    on_explain=lambda observation: print(observation),
)
callback.on_epoch_end(epoch, logs)
callback.on_log(state=state, control=control, logs=logs)
callback.on_train_epoch_end(trainer)
```

## Adaptadores nativos de framework

Para registrar TrainLens mediante la API normal de callbacks del framework,
usa la factoría nativa. El framework solo se importa al llamar a la factoría,
por lo que Keras, Transformers y Lightning no se instalan con TrainLens.
Los adaptadores pueden utilizarlos cuando ya están disponibles en el entorno.

### Keras 3

```python
from trainlens import keras_callback

callback = keras_callback(stop_on_anomaly=True)
model.fit(x, y, callbacks=[callback])
```

El objeto devuelto hereda de `keras.callbacks.Callback`; Keras aporta el ciclo
de vida completo y TrainLens recibe los logs de cada época.

### Hugging Face Transformers

```python
from trainlens import transformers_callback

callback = transformers_callback(stop_on_anomaly=True)
trainer.add_callback(callback)
trainer.train()
```

El objeto hereda de `transformers.TrainerCallback`; `on_log` usa
`state.global_step` y una anomalía crítica puede activar
`control.should_training_stop`.

### Lightning

```python
from trainlens import lightning_callback

callback = lightning_callback(stop_on_anomaly=True)
trainer = Trainer(callbacks=[callback])
trainer.fit(model)
```

El adaptador hereda del callback base de Lightning instalado (`lightning` o
`pytorch-lightning`) y envía `callback_metrics` de cada época a TrainLens.

La parada es opcional y solo se aplica a anomalías críticas. `on_explain` es
una función aportada por la aplicación; el callback no contacta un LLM solo.

Si el framework no proporciona el paso, se usa el último paso registrado más
uno (o cero inicialmente), sin depender de la longitud del historial retenido.
Los pasos explícitos deben ser enteros, sin truncamiento silencioso.
Para reutilizar el callback en otro entrenamiento, llama a `callback.reset()`
(o `native_callback.trainlens.reset()`). Se eliminan historial, alertas,
contador, petición de parada y calendario de explicaciones, pero no se cambian
los indicadores de parada del modelo o trainer externo. Si reanudas la misma
ejecución, no reinicies el monitor. El framework o usuario debe proporcionar
valores nuevos y etiquetas de split correctas; TrainLens no puede detectar
automáticamente si una métrica procede de una validación anterior.
