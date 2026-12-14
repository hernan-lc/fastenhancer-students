# Pipeline FastEnhancer v2

## Mezcla de entrenamiento

- `data.reverb_prob` activa la carga de RIR en entrenamiento. Configura `data.train.rir_dir` con WAV o FLAC. El dataset carga las RIR en mono, a la frecuencia de entrenamiento, y rellena con ceros hasta `data.rir_length` muestras. Las RIR silenciosas, no finitas o más largas que ese límite producen un error.
- El mezclador hace una convolución causal y conserva las primeras T muestras, donde T es la longitud de la voz que recibe. Conserva el retardo directo que trae la RIR. El wrapper mantiene el recorte de entrenamiento a múltiplos de `hop_size`. El tamaño de segmento de `t_v2.yaml` ya es múltiplo de ese salto.
- `data.reverb.target: preserve` usa la misma voz reverberada como objetivo. Con `is_reverb: false`, el mezclador usa directamente la voz seca. En el modo experimental `early`, la entrada usa la RIR completa y el objetivo conserva la RIR desde la muestra cero hasta una ventana de `data.reverb.early_ms` (50 ms por defecto) a partir del pico absoluto. Ese pico puede corresponder a una reflexión.
- Las tres probabilidades se configuran bajo `data`, suman como máximo 1 y se sortean de forma excluyente por elemento. Con `clean_only_prob` se quita el ruido y el objetivo sigue la política de voz elegida. Con `noise_only_prob` la entrada contiene solo ruido y el objetivo es cero. Con `silence_prob` ambas señales son cero. El resto de los ejemplos contiene voz y ruido.
- La misma política de nivel final y prevención de clipping se aplica a todos los tipos. Para solo ruido, el nivel se calcula a partir del ruido sin referencia a la voz descartada. El paso bajo dinámico se aplica por igual a entrada y objetivo de cada ejemplo filtrado.

`configs/fastenhancer_48khz/t_v2.yaml` configura un batch de 4 por proceso, una época con hasta 10 batches de entrenamiento, RIR con probabilidad 0,5 y cuotas esperadas de 10 %, 10 % y 5 %. El paso bajo tiene probabilidad 0,1 y usa frecuencias equivalentes de 24, 32 o 44,1 kHz. La configuración omite PESQ para esta prueba inicial.

## Inventario de audio local

Ejemplo de inventario para dos directorios locales desde la raíz del repo.

```bash
PY=/home/ubuntu/nnnoiseless-train-venv/bin/python
"$PY" scripts/audio_manifest.py scan corpus/train/clean --group-depth 1 > train-clean.jsonl
"$PY" scripts/audio_manifest.py scan corpus/valid/clean --group-depth 1 > valid-clean.jsonl
"$PY" scripts/audio_manifest.py report train-clean.jsonl valid-clean.jsonl
```

`scan` emite un JSON por archivo con ruta relativa a la raíz, SHA-256 de los bytes del archivo, duración en segundos, frecuencia y canales. `--group-depth N` usa los primeros N directorios padres de la ruta relativa y agrupa bajo `.` los archivos de la raíz. El recorrido tiene un orden estable, omite enlaces simbólicos y obtiene los metadatos mediante `soundfile`.

`report` muestra archivos y horas por grupo y lista las rutas de hashes repetidos dentro de un manifiesto o entre varios. Las horas incluyen cada archivo registrado. El hash detecta copias idénticas byte a byte. Los remuestreos, recortes y cambios de metadatos pueden producir hashes distintos. La auditoría de licencias y procedencia queda pendiente.

## Comprobaciones ejecutadas

```bash
/home/ubuntu/nnnoiseless-train-venv/bin/python -m unittest discover -s tests -v
git diff --check
```

Python 3.10.12 ejecutó 10 pruebas con éxito, incluidas las cuatro de ONNX existentes. Las pruebas nuevas generaron WAV sintéticos de voz, ruido y RIR en directorios temporales bajo `/tmp` y los eliminaron al terminar. El cargador y el preprocesado del wrapper entregaron tensores finitos de forma `[4, 4096]` tanto en CPU como en una Tesla T4. También se comprobó la convolución causal contra NumPy, la igualdad exacta de las filas secas con el camino sin RIR, las cuotas al 100 %, la selección por elemento y la detección de una copia exacta en el inventario.

## Destilación Voice Isolator

`scripts/build_distillation_mixtures.py` genera mezclas estáticas reproducibles a partir del corpus v2 y conserva manifiestos por shard. Las referencias de entrenamiento son salidas streaming de Voice Isolator; `train_clean` contiene la referencia del maestro y `train_noisy` la mezcla de entrada. Las configuraciones `t_v2_distill_highlr.yaml` y `b_v2_distill_highlr.yaml` parten de los checkpoints públicos Tiny/Base, usan 7.680 mezclas de entrenamiento y 512 de validación, y guardan checkpoints cada cinco épocas.

`scripts/evaluate_candidate_dev.sh` evalúa un checkpoint solo en validación interna multiobjetivo, casos de borde de validación y VoiceBank-DEMAND dev p232. La partición p257 queda reservada para evaluación final. Los candidatos seleccionados son mezclas lineales 50% entre el checkpoint destilado y el checkpoint publicado correspondiente; la mezcla actúa como regularizador y reduce el olvido del modelo base.

Resultados de selección dev: Tiny destilado época 10 mezclado alcanzó 18,371 dB SI-SDR medio en p232; Base destilado época 15 mezclado alcanzó 19,271 dB. En la evaluación final congelada p257, los ONNX exportados alcanzaron 17,448 dB (Tiny) y 17,785 dB (Base). Voice Isolator streaming alcanzó 18,112 dB y Voice Isolator offline fp16 18,410 dB en la misma partición. Estos números no implican paridad en mezclas reverberadas: en la prueba interna multiobjetivo, Voice Isolator mejora el objetivo seco 3,81 dB frente a 1,48 dB del Base destilado.

Los pesos derivados parten de los checkpoints públicos FastEnhancer. El repositorio FastEnhancer es MIT, pero su documentación indica que parte del entrenamiento original usó datos AI-Hub con exportación prohibida fuera de Corea del Sur. Hay que revisar procedencia antes de redistribuir pesos derivados. Voice Isolator es Apache-2.0 y se usó como maestro local.

## Supuestos y límites

Las rutas `corpus/…` y el nombre de inferencia `example` son marcadores. Una corrida con corpus local requiere sustituirlos por rutas y nombres de archivos emparejados. Las cuotas son probabilidades por elemento, por lo que un batch pequeño puede contener cualquier combinación. Quedan sin evaluar el rendimiento con un corpus real, la calidad del modelo y el efecto acústico de `early`.
