# FastEnhancer v7 · decisión de desarrollo

**Recomendación para Devin.** Priorizar `medium-blend-9-pad` para una validación independiente. Mantener por ahora los cinco binarios predeterminados de v6. La variante mejora p232 y preservación simultáneamente respecto a div2, con menos ruido en promedio, pero deja más energía en pausas y pierde 0,72 dB de Dry. La alternativa directa `medium-edge-64-pad` favorece la voz limpia y la sala. Ninguna satisface todos los objetivos.

## ONNX streaming de desarrollo

| Estudiante o referencia | p232 | p5 | Preserve | Early | Dry | Ruido RMS | Pausa RMS | Error limpio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Small v5 | 19,612 | 10,871 | 4,446 | 4,365 | −7,553 | 0,00552 | 0,00190 | 0,04553 |
| Medium público | 20,436 | 12,913 | 0,905 | 0,462 | −11,821 | 0,00827 | 0,00416 | 0,05813 |
| Medium div2 | 19,896 | 12,505 | 5,129 | 4,913 | −7,507 | 0,00782 | 0,00293 | 0,05017 |
| mix-192 bruto | 20,015 | 12,694 | 10,371 | 7,505 | −7,925 | 0,01112 | 0,00481 | 0,01858 |
| edge-64-pad | 20,285 | 12,888 | 7,531 | 6,386 | −8,580 | 0,00676 | 0,00363 | 0,04031 |
| teacher-192-pad | 20,626 | 12,784 | 3,910 | 3,569 | −9,476 | 0,00433 | 0,00291 | 0,05422 |
| **blend-9-pad** | **20,554** | **12,808** | **7,050** | **6,149** | **−8,229** | **0,00590** | **0,00342** | **0,04645** |
| Large público | 20,648 | 13,330 | 1,998 | 1,257 | −10,052 | 0,00821 | 0,00435 | 0,06016 |
| Voice Isolator streaming | 20,866 | 13,241 | −3,497 | −3,196 | −6,343 | 0,01497 | 0,00493 | 0,08712 |

Las cinco primeras métricas son SI-SDR en dB. Las tres últimas son RMS lineal, donde se prefiere un valor menor. En el contraste con Voice Isolator, la diferencia media de p232 es −0,312 dB. Dry queda 1,89 dB por debajo. La divergencia entre objetivos y la atenuación de voz limpia impiden deducir equivalencia perceptual. En cuatro de doce entradas limpias blend-9-pad pierde más de 6 dB de nivel y en la peor pierde 16,25 dB. Para edge-64-pad son dos casos, con mínimo de −13,17 dB. Para div2 son siete. Voice Isolator no tiene ninguno.

## Entrenamiento directo

Se completaron 1024 actualizaciones en T4, fp32 y lote 8, con 640 en la trayectoria principal. Se guardaron 16 checkpoints, más un estado de reanudación por receta. Se comprobó la carga de modelo, AdamW y RNG CUDA de las tres ramas terminadas. El pico asignado por PyTorch fue de 4,16 GB por proceso. Hubo procesos simultáneos, por lo que esta cifra no representa toda la memoria de la tarjeta. No se modificaron CUDA ni el driver.

| Rama | Inicial | Pasos | Pérdida primeros 64 | Pérdida últimos 64 | NMSE últimos 64 |
|---|---|---:|---:|---:|---:|
| mix | público | 640 | −2,683 | −2,862 | 0,0593 |
| teacher | público | 192 | −2,329 | −2,298 | 0,2324 |
| edge | mix-192 | 192 | −3,341 | −3,404 | 0,0172 |

La pérdida es una media de logaritmos de errores normalizados con suelo aditivo. Cambian los objetivos, la supervisión temporal y las muestras entre bloques. La pérdida por sí sola no permite ordenar recetas. training.csv contiene las medias, normas previas al recorte y picos por bloque. Los registros por paso están en work.

Se seleccionaron 3934 mezclas con habla, 614 entradas limpias y 572 de ruido para mix. En habla, mix aproxima 80 % de referencia original y 20 % de Voice Isolator. El control teacher usa exclusivamente la etiqueta del aislador en habla sobre las mismas 1536 ventanas iniciales. Ambos conservan la entrada limpia y tienen objetivo nulo en ruido. En los 66 p232 de la criba, mix-192 perdió 0,821 dB frente a teacher-192 con intervalo pareado [−1,261, −0,451]. A cambio, en las 24 mezclas de sala subió de 3,76 a 10,23 dB de Preserve. La tabla de despliegue usa las poblaciones completas.

Al prolongar mix hasta 640, el error limpio bajó de 0,01858 a 0,01360 en los doce casos. El ruido siguió alto en 0,01116. La rama edge añadió supervisión localizada con 384 pausas y 384 ruidos de entrenamiento y 768 mezclas sin reverberación. Pasar de 64 a 192 pasos de continuación redujo el RMS de ruido de 0,00700 a 0,00524, pero Preserve bajó de 7,53 a 3,42 dB sobre las 72 mezclas. Por eso se validó edge-64.

## Interpolación complementaria

Las pruebas 1 a 5 con público o div2 no dieron una ventaja conjunta en sala y residuales. En grid se probaron seis combinaciones adicionales con teacher-192. La 9 conserva 60 % de teacher-192 e incorpora 40 % del paso 640 de mix. Se eligió por su combinación de p232, Preserve, Early, Dry y ruido. La 6 dejó menos ruido, pero obtuvo 5,81 en Preserve y −8,62 en Dry. La 11 subió Preserve a 8,56 con más ruido residual, 0,00777. La criba utilizó las mismas señales que luego se midieron con ONNX, así que no constituye evidencia independiente.

## Límites de despliegue

La reserva fija de 0,30 dB en los nombres terminados en -pad reduce cualquier RMS de salida un 3,39 % y deja el SI-SDR esencialmente invariante. Se eligió tras encontrar dos muestras de módulo ≥1 en distill_007700.wav de validación de imitación con mix-192. Esa variante bruta se mantiene para auditoría. El margen no garantiza ausencia de saturación en señales desconocidas. El RMS de error contra una señal limpia no escala linealmente con la ganancia.

Todos los Medium tienen 511 754 parámetros desplegados, 88 576 bytes de caché, salto de 320 muestras y retardo de 704 muestras (14,67 ms a 48 kHz), más captura y cómputo. El consumidor deduce las dimensiones del grafo. Los controles de v6 se importaron con verificación SHA-256, incluidas sus medidas de velocidad. Los tiempos de v7 proceden de nuevas sesiones ORT de un hilo con afinidad al núcleo 7. Los audios de audio/ son WAV flotantes sin normalización de escucha. Conviene comparar especialmente valid_0000_clean_only, valid_0002_pause_mix y valid_0004_noise_only al mismo nivel.

Tiny, Base y Small conservan los binarios v5 y sus costes diferenciados. Los cinco tamaños predeterminados heredados tienen excedencias en la validación de imitación. Large público queda como referencia offline por su p5 de 13,33 y su escaso margen de CPU de 1,20×. Además, su paridad RMS máxima heredada de 1,88e−5 supera el umbral estricto de 1e−5. No se trasladó la receta a Large.

## Alcance

Se usaron exclusivamente train, dev y valid. La selección del checkpoint y las interpolaciones reutilizan dev. Los intervalos de 5000 remuestreos pareados son descriptivos, sin corrección por selección. Solo hay doce archivos por condición de voz limpia, ruido o pausas. Voice Isolator comparte los 505 ejemplos principales. Los otros 512 de imitación histórica no se usan para comparar con él. Las tres referencias de sala corresponden a objetivos distintos. Una mejora de Preserve no implica mejor eliminación de reverberación. No se realizó una prueba perceptual ciega ni una evaluación estricta nueva.

## Diferencias pareadas de blend-9-pad

| Referencia | Δ p232 e IC 95 % | Δ p5 e IC 95 % | Δ Preserve e IC 95 % | Δ Dry e IC 95 % |
|---|---|---|---|---|
| Small | +0,94 [0,87, 1,02] | +1,94 [1,62, 2,59] | +2,60 [1,71, 3,60] | −0,68 [−1,37, −0,10] |
| Medium público | +0,12 [0,06, 0,18] | −0,11 [−0,52, 0,27] | +6,15 [4,69, 7,80] | +3,59 [1,78, 5,76] |
| Medium div2 | +0,66 [0,59, 0,74] | +0,30 [0,03, 0,66] | +1,92 [1,17, 2,85] | −0,72 [−1,41, −0,18] |
| Voice Isolator | −0,31 [−0,42, −0,21] | −0,43 [−1,28, 0,38] | +10,55 [8,62, 12,47] | −1,89 [−3,64, −0,16] |

Frente a div2, Early gana 1,24 dB [0,57, 2,07]. En RMS de ruido la diferencia es −0,00192 [−0,00692, 0,00252]. En pausas es +0,00049 [−0,00128, 0,00307]. Ambos intervalos incluyen cero. Frente a Small la penalización de pausas es +0,00152 [0,00033, 0,00300]. Small mantiene valor para equipos con poca CPU o silencios prioritarios.

Los cuatro grafos nuevos pasaron causalidad, reinicio, silencio digital, finitud y paridad estricta en el protocolo descrito en PIPELINE-V7.md. Los tres modelos con margen de nivel tuvieron cero muestras de módulo ≥1 en 1017 señales. En blend-9-pad el pico fue 0,98324, la diferencia absoluta máxima PyTorch/ORT fue 9,27e−5 y el peor RMS fue 2,81e−6. El incremento de RSS fue 16,61 MB. Sin el factor de margen, los RMS de ruido y pausas equivalentes serían aproximadamente 0,00611 y 0,00354.

En un hilo, blend-9-pad obtuvo RTF mediano 0,2761 (3,62×) y p95 0,2775. Los demás Medium nuevos midieron 3,52× en mix-192, 3,54× en edge-64-pad y 3,63× en teacher-192-pad. El coste de blend-9-pad es prácticamente el de Medium público. El salto respecto a Small cuesta aproximadamente tres veces más CPU.
