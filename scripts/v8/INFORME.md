# FastEnhancer v8 · Selección de Medium en dev

**Propongo medium-balanced-v8 para la revisión de Devin.** Es una copia binaria de medium-guard-64. La decisión prioriza que preserve mejor voz y sala y reduzca el error en limpio a cambio de 0,086 dB en p232. Conservo medium-blend-9-pad como referencia y opción si prima p232. Ningún candidato alcanza el conjunto de metas. La recomendación es experimental y no implica sustituir el preset en producción.

## Balance frente a v7

Las diferencias siguientes son Guard-64 menos blend-9-pad en ONNX por saltos, con intervalos bootstrap pareados del 95 %. La última columna cuenta los archivos favorables a Guard. Las cifras son descriptivas tras selección en dev.

| Medida | Guard-64 | Diferencia | IC 95 % | Favorables |
|---|---:|---:|---:|---:|
| p232 | 20,468 | −0,086 | −0,118 a −0,058 | 118/393 |
| p5 | 12,765 | −0,043 | −0,158 a +0,064 | — |
| Preserve | 8,376 | +1,326 | +0,878 a +1,807 | 61/72 |
| Early | 6,799 | +0,650 | +0,350 a +0,976 | 56/72 |
| Dry | −8,154 | +0,074 | −0,142 a +0,320 | 28/72 |
| RMS de ruido | 0,005845 | −0,000050 | −0,000675 a +0,000773 | 9/12 |
| RMS de pausa | 0,003399 | −0,000023 | −0,000228 a +0,000157 | 7/12 |
| Error en limpio | 0,039644 | −0,006805 | −0,011287 a −0,003225 | 12/12 |

El cambio más fiable está en Preserve, Early y limpio. También hay una pérdida consistente en p232. Aunque sus medias cambian ligeramente, no doy por resueltos Dry, ruido ni pausas. Guard sigue por encima de 0,0055 en ruido y 0,0030 en pausas. Las 12 voces limpias tienen menos error, pero la ganancia en valid_0009 es −14,75 dB y en valid_0024 es −14,62 dB. Quedan dos casos por debajo de −6 dB frente a cuatro con blend-9. El peor de blend-9 era −16,25 dB. El error de forma de onda y la pérdida de nivel miden aspectos distintos. Véase metrics/clean.csv.

Frente a Small v5, Guard gana 0,856 dB en p232 y 3,929 dB en Preserve, pero pierde 0,601 dB en Dry y deja 0,001502 más RMS en pausas. Frente a div2 gana 0,572 dB en p232 y 3,247 en Preserve con una pérdida de 0,647 en Dry. Respecto a Voice Isolator streaming, sobre las poblaciones comunes, queda a −0,398 dB en p232, −0,476 en p5 y −1,812 en Dry. El intervalo de Dry va de −3,629 a −0,062 dB. La ventaja en preservación y error limpio no demuestra equivalencia perceptual ni igual capacidad de aislamiento.

## Frontera ONNX por saltos

SI-SDR en dB y RMS en amplitud lineal. La última columna cuenta muestras de módulo al menos uno en 1.017 archivos, salvo VI que solo cubre los 505 comunes. Los nombres de las recetas corresponden a los archivos de métricas.

| Modelo | p232 | p5 | Preserve | Early | Dry | Ruido | Pausa | Limpio | Clip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| small | 19,612 | 10,871 | 4,446 | 4,365 | -7,553 | 0,00552 | 0,00190 | 0,04553 | 70 |
| medium | 20,436 | 12,913 | 0,905 | 0,462 | -11,821 | 0,00827 | 0,00416 | 0,05813 | 32 |
| medium-div2 | 19,896 | 12,505 | 5,129 | 4,913 | -7,507 | 0,00782 | 0,00293 | 0,05017 | 0 |
| medium-blend-9-pad | 20,554 | 12,808 | 7,050 | 6,149 | -8,229 | 0,00590 | 0,00342 | 0,04645 | 0 |
| medium-wave-384 | 20,084 | 12,628 | 12,011 | 7,470 | -7,954 | 0,00985 | 0,00455 | 0,01105 | 2 |
| medium-spec-128 | 20,445 | 12,733 | 9,567 | 7,205 | -8,120 | 0,00678 | 0,00390 | 0,03218 | 0 |
| medium-spec-384 | 20,023 | 12,613 | 12,109 | 7,535 | -7,971 | 0,01026 | 0,00473 | 0,01037 | 2 |
| medium-spec-1984 | 19,793 | 12,513 | 12,810 | 7,647 | -8,158 | 0,01159 | 0,00463 | 0,00604 | 5 |
| medium-guard-64 | 20,468 | 12,765 | 8,376 | 6,799 | -8,154 | 0,00585 | 0,00340 | 0,03964 | 0 |
| medium-guard-448 | 20,467 | 12,810 | 5,717 | 5,143 | -8,360 | 0,00376 | 0,00268 | 0,04965 | 2 |
| vi | 20,866 | 13,241 | -3,497 | -3,196 | -6,343 | 0,01497 | 0,00493 | 0,08712 | 331 |

Al final de la pasada completa, Spec-1984 obtiene el mejor Preserve y error en limpio de la serie. A la vez deja casi el doble del RMS de ruido de blend-9 y pierde 0,761 dB en p232. Se descarta. Spec-128 supera los controles técnicos y reduce más el error limpio que Guard-64, pero aumenta ruido y pausas frente a blend-9. Elijo Guard-64 por su balance entre esas dimensiones.

## Qué cambió durante el entrenamiento

El optimizador recorrió 15.872 mezclas únicas en Spec, con 10.775 de habla y ruido, 961 con pausa, 1.857 limpias, 1.745 de ruido y 534 silencios. Se entrenó sobre medio segundo por archivo. Wave y Guard reutilizan registros de ese conjunto. La reconstrucción de las 8.192 mezclas nuevas tuvo una discrepancia máxima de 0,000030518 frente al PCM16. No se crearon nuevas interpolaciones. PIPELINE-V8.md detalla los objetivos, sus pesos y la procedencia de cada referencia.

Al mismo paso 384, añadir distancia espectral a Wave incrementó Preserve en 0,098 y Early en 0,065 dB. Retrocedió 0,061 dB en p232 y aumentó el RMS de ruido en 0,000413 y el de pausa en 0,000180. Dry cambió −0,016 dB con intervalo de −0,075 a +0,017. Aunque 54 de 72 mezclas ganaron en Dry, valid_0002_snr-05 perdió 1,853 dB y se mantuvo en la media. Esta prueba no respalda una mejora en Dry por ignorar la fase y el nivel. Las dos variantes a 384 pasos superan el límite RMS de paridad en algún archivo y presentan clipping.

Guard parte de Spec-128. Al paso 64 reduce el ruido y la energía de pausa respecto a ese inicio, con pérdida de preservación y algo más de error limpio. Al insistir hasta 448, el ruido y las pausas cumplen las metas a costa de la voz. El peor nivel cae a −26,19 dB y reaparece clipping. No conviene prolongar esa presión uniforme. Para otra iteración estudiaría cómo distinguir colas de sala y ruido dentro de las pausas y cómo proteger las voces con pérdida de nivel extrema. El recorte de medio segundo limita el contexto recurrente.

## Controles de ejecución

Con un hilo de CPU, Guard-64 obtuvo RTF mediano 0,27807 y p95 0,27977, equivalente a 3,596× por la mediana. El Medium público heredado marcó 3,634× y blend-9 marcó 3,622×. La arquitectura se conserva y la velocidad está alrededor de 3,6×, aunque la cifra puntual es un 1 % inferior a la pública. No se demostró igualdad de coste.

Guard-64 tiene 511.754 parámetros desplegados, ONNX de 2.089.210 bytes, caché de 88.576 bytes y aumento de RSS de 16.924.672 bytes en el proceso de medida. Salto de 320 muestras y retardo de 704 a 48 kHz. En los 65 casos de paridad, el máximo absoluto fue 0,000207 y el peor RMS 0,00000656. Se verificaron reinicio, prefijos causales, silencio digital y finitud. Pico 0,99498 y cero muestras de módulo al menos uno en 1.017 archivos. La memoria máxima asignada por PyTorch en el entrenamiento principal fue 2.176.296.960 bytes, sin contar procesos simultáneos ni memoria reservada.

Large público sigue fuera de paridad estricta. En valid_0017_pause_mix y valid_0023_pause_mix, PyTorch por saltos difiere del procesamiento alineado en menos de 8×10⁻⁸ RMS. Al introducir la FFT de PyTorch en el resto del grafo ONNX, ambos quedan por debajo de 5×10⁻⁸. El cambio de precisión de la primera DFT dentro de ONNX también basta en los 65 archivos, con máximo absoluto 0,000323 y RMS máximo 0,00000852. Esto localiza la sensibilidad en la transformada de entrada para esos casos. work/large-fft64.onnx es un diagnóstico sin validación completa ni medida de coste. No se promociona ese grafo ni se hizo transferencia a Large.

Las tablas completas están en metrics/summary.csv, metrics/paired.csv y metrics/paired.json. Los JSONL permiten revisar cada clip. metrics/technical.json identifica los fallos de paridad o clipping, incluidos controles históricos. Los audios usan el nombre de cada brazo, con input, ref y vi en los mismos cinco casos de dev o validación.
