# Estudiante causal a 48 kHz · iteración 3

Desde la raíz de la rama local `astra/student-v3`, con los dos entornos de Python de la máquina y los datos originales montados en las rutas del manifiesto, ejecutar

```bash
bash scripts/v3/run.sh
```

El directorio de salida es `~/artifacts/student-v3`. El lanzador deja los intermedios regenerables y estados de AdamW en `work/`, separados de la entrega. En una interrupción, repetir el comando con la misma receta. Si ya se completaron el etiquetado y las referencias iniciales, `bash scripts/v3/run.sh resume` empieza por verificar la presencia de los índices. Para cambiar hiperparámetros usar un directorio de salida nuevo en los scripts. Un estado existente presupone los mismos datos y código.

## Datos

* Solo se usan fuentes de `splits/train`. Las mezclas antiguas 0–7679 y las nuevas 8192–16383 se identifican en `old.jsonl` y `new.jsonl`. Se excluyen 7680–8191 de todo ajuste. Las fuentes y sus SHA-256 son relativas a `splits/train` e incluyen los archivos sorteados aunque su componente acabe silenciado. El SNR sorteado solo describe mezclas con ambas señales. Los índices guardan los hashes de entrada y etiqueta del maestro. Las referencias híbridas se calculan al entrenar.
* `replay.py` reconstruye la primera tanda en bloques de 64 y verifica las señales antes de recuperar las RIR y el caso efectivo. `generate.py` usa bloques de 32, entradas PCM16 de 95.744 muestras, segmentos de pausa con rampas de 10 ms, SNR de −5 a 30 dB y reverberación al 50 % en mezclas. Se mantienen secas las voces limpias nuevas. `audit.py` compara huellas de entradas no silenciosas cuantizadas a PCM16.
* `teacher.py probe` compara 7680–7743 con las etiquetas de validación. Se ejecuta Voice Isolator realtime en modo streaming, lotes de 16, fp16 y normalización de picos superiores a uno como en la escritura v2. En producción se repite en fp32 cualquier salida no finita antes de guardar PCM16. No se mezcla estado entre archivos. El maestro no se redistribuye.
* La validación está inventariada en `valid.jsonl`. Se usan 393 audios p232, 72 mezclas multiobjetivo, 40 bordes en cuatro categorías y 512 pares de imitación. Se omiten los cuatro ejemplos de borde de la carpeta multiobjetivo para separarlos de las mezclas. No se accede a particiones congeladas.

## Ajuste y comparación

Los pesos iniciales de Tiny y Base son los destilados v2, elegidos tras comparar con los publicados en desarrollo. Small parte del publicado a 48 kHz de la versión ckpt-v1.0.0-48khz. Se usan únicamente las arquitecturas de los YAML t, b y s. Las rutas de datos y los parámetros de los entrenamientos originales de esos YAML no intervienen. La receta ejecutable es `fit.py`.

Cada época recorre cuatro bloques de 1.920 pares antiguos más 2.048 nuevos, barajados dentro del bloque. Semilla 6351, recortes de 49.152 muestras, lotes de 32, autocast fp16, AdamW, calentamiento de 40 pasos y caída cosenoidal. La pérdida suma MSE de magnitud (0,3), complejo (0,2), consistencia (0,3) y L1 temporal (0,5). El objetivo híbrido conserva la entrada en voz limpia, usa ceros en ruido o silencio y copia al maestro en mezclas y pausas. Base también se entrena una época con copia pura, manteniendo el resto fijo. Se comparan épocas 1 y 3, cada una sola y promediada al 50 % con su inicialización, incluidas las estadísticas flotantes de normalización. Al superar el límite de paridad de exportación en Base híbrido de época 1 con pesos completos y al 50 %, se añadieron 25 % y 75 % para esa variante sin modificar la tolerancia. Al observar deterioro en p232 con los pesos completos, se evaluó una ablación adicional en Tiny y Base. Las variantes con sufijo bn conservan al 100 % las estadísticas y contadores de BatchNorm de v2 sobre las mezclas al 50 % de las épocas 1 y 3.

## Métricas y selección

Los audios se truncan a saltos completos de 512 muestras. La STFT usa ventana Hann de 1.024 y relleno cero en ambos extremos para coincidir con cachés inicialmente nulas y un salto final de vaciado en ONNX. Se descarta el primer salto de salida. El desplazamiento es de 10,67 ms más la captura de bloques y el coste del dispositivo. Las cifras de esta ejecución deben compararse dentro de esta misma convención.

`metrics/summary.csv` consolida los JSONL por archivo. SI-SDR se calcula por clip y se promedia sin ponderar. Los deltas con sufijo gain son contra la entrada. Las victorias son diferencias estrictamente positivas frente a la referencia de igual tamaño. En imitación se calcula SI-SDR si el RMS del maestro supera 0,001 y error RMS en todos los casos. En pausas se mide también la salida donde la referencia es exactamente cero. Se cuentan muestras con módulo ≥1 antes de limitar. Los WAV de escucha son flotantes, sin normalizar. Los intervalos de `paired.json` son percentiles de 5.000 remuestreos emparejados de clips. Describen esta validación con selección y un solo hablante en p232. No estiman generalización a otros hablantes.

`rank.py` puntúa contra v2 en Tiny y Base, y contra los pesos publicados en Small. Suma diferencias de SI-SDR de p232 medio (0,50), p5 (0,12), preserve (0,12), early (0,10), dry (0,15) e imitación (0,06). Añade 20 log10(error de referencia / error candidato) para voz limpia (0,65), ruido (0,10) y pausas (0,06). Es una preferencia de ingeniería fijada antes de comparar, sin interpretación perceptiva directa. Exige silencio digital, resultados finitos, pico global inferior a 1,25, error de paridad menor que 1e−4 y más de 3× tiempo real. La inicialización también puede ganar.

`bench.py` usa ONNX Runtime CPU secuencial, un hilo, formas fijas y cachés por sesión. Comprueba los seis primeros clips de p232 y después uno de cada veinte desde el índice 20, además de los 40 bordes. La velocidad es la inversa de la mediana del RTF de los 24 clips restantes de p232, tras calentar en el primero. Incluye el bucle Python y el vaciado. `memory.py` mide el incremento de RSS de un proceso aislado desde antes de crear la sesión hasta después de un audio. Incluye bibliotecas y asignaciones del runtime. Los bytes de caché corresponden al estado persistente de un flujo.
