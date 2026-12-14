# FastEnhancer v6 · qué cambia al pasar a streaming

**Recomendación para revisión de Devin.** Mantener Small v5 como opción general de calidad ligera. Base es la alternativa económica cuando importan las pausas. Medium y Large públicos amplían la gama para conversaciones parecidas a p232. En voz reverberante, ambos pierden más nivel y dejan más ruido durante las pausas. Large se justifica para máxima calidad en p232 con presupuesto offline. No hay un ganador universal.

Los cinco pares de la raíz corresponden a tres modelos v5 intactos y dos estados públicos 00500. Se entregan dos interpolaciones validadas en work, con el mismo coste estructural de Medium. No se añadió Nano. La prioridad fue comprobar los dos tamaños nuevos y el ajuste frente a los cinco modelos disponibles.

## Calidad por archivo

505 archivos comunes a los estudiantes y Voice Isolator. SI-SDR en dB, mayor es mejor. p5 es el percentil de la salida en los 393 p232. Las tres últimas columnas usan las 72 mismas mezclas con referencias diferentes.

| Modelo | p232 | p5 | Preserve | Early | Dry |
|---|---:|---:|---:|---:|---:|
| Tiny | 18,322 | 9,063 | 4,906 | 4,354 | -8,105 |
| Base | 19,228 | 10,127 | 4,690 | 4,462 | -7,948 |
| Small | 19,612 | 10,871 | 4,446 | 4,365 | -7,553 |
| Medium | 20,436 | 12,913 | 0,905 | 0,462 | -11,821 |
| Large | 20,648 | 13,330 | 1,998 | 1,257 | -10,052 |
| M 12,5 % | 20,353 | 12,857 | 2,480 | 2,118 | -9,885 |
| M 50 % | 19,896 | 12,505 | 5,129 | 4,913 | -7,507 |
| Voice Isolator | 20,866 | 13,241 | -3,497 | -3,196 | -6,343 |

Los incrementos de media p232 al subir un tamaño son +0,906, +0,383, +0,824 y +0,212 dB. En ese orden, el tamaño superior gana en 389, 363, 353 y 326 archivos de 393. Los intervalos pareados del 95 % son [0,852, 0,962], [0,310, 0,446], [0,728, 0,922] y [0,106, 0,306] dB. La ganancia marginal menor es la de Large. Las pequeñas diferencias frente a 18,326 / 19,232 / 19,618 de v5 son compatibles con conservar las colas completas. Se verificó la identidad binaria.

**Large frente a Voice Isolator.** Gana en 167 de 393 clips. La diferencia media es −0,218 dB [−0,374, −0,070]. En p5 la diferencia de +0,089 dB tiene intervalo [−1,108, 1,016]. Con un único hablante y selección en dev no hay evidencia suficiente de superioridad en la cola. La referencia se volvió a ejecutar en modo streaming fp16 CUDA sin limitador añadido. No se comparan sus tiempos de GPU con CPU.

La referencia preserve conserva la sala. La entrada sin procesar ya obtiene 9,715 dB de media contra ella. **Todos los modelos empeoran esa métrica frente a la entrada**. La ventaja de Large sobre Voice Isolator en preserve (+5,50 dB) convive con un peor resultado en dry. La escalera de p232 cambia de orden bajo otras condiciones acústicas.

## Voz, pausas y ruido

RMS en unidades de señal flotante, menor es mejor. Para voz limpia se compara con la entrada. En pausa se toma la salida donde la referencia es exactamente cero. Cada caso contiene 12 clips. La última columna cuenta casos de voz limpia con pérdida de nivel RMS superior a 6 dB.

| Modelo | Voz limpia | Ruido | Pausa | Pérdida >6 dB |
|---|---:|---:|---:|---:|
| Tiny | 0,05105 | 0,00544 | 0,00237 | 5 |
| Base | 0,05166 | 0,00536 | 0,00170 | 7 |
| Small | 0,04553 | 0,00552 | 0,00190 | 5 |
| Medium | 0,05813 | 0,00827 | 0,00416 | 7 |
| Large | 0,06016 | 0,00821 | 0,00435 | 7 |
| M 12,5 % | 0,05777 | 0,00851 | 0,00368 | 7 |
| M 50 % | 0,05017 | 0,00782 | 0,00293 | 7 |
| Voice Isolator | 0,08712 | 0,01497 | 0,00493 | 0 |

La voz limpia merece atención incluso si el RMS de error parece favorable. Medium llega a perder 30,4 dB y Large 24,5 dB en un archivo, mientras que la peor pérdida del teacher es de 2,46 dB. Voice Isolator puede conservar el nivel y modificar la forma de onda. Un error de señal menor por sí solo no garantiza inteligibilidad. En noise_only Large mejora la media del teacher pero solo gana 4 de 12 comparaciones. En pausas gana 6 de 12. Los WAV de clean-audit y las correlaciones de metrics/clean.csv permiten revisar los doce casos sin escoger solo éxitos.

## Despliegue a 48 kHz

CPU Xeon Platinum 8259CL, ORT CPUExecutionProvider con un hilo, núcleo lógico 7. RTF es tiempo transcurrido dividido por duración de entrada, mediana de nueve p232 tras calentamiento. El p95 entre archivos no garantiza cumplir el plazo de cada bloque. RSS mide el incremento observado en otro proceso tras el calentamiento. La caché cuenta solo un juego de estados.

| Modelo | Parámetros | ONNX KiB | Caché B | RSS MiB | RTF | p95 | × tiempo real |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tiny | 28078 | 142 | 7936 | 10,5 | 0,045 | 0,046 | 22,14 |
| Base | 101078 | 430 | 19648 | 12,0 | 0,068 | 0,070 | 14,68 |
| Small | 207282 | 847 | 31744 | 12,9 | 0,092 | 0,093 | 10,86 |
| Medium | 511754 | 2040 | 88576 | 16,0 | 0,275 | 0,276 | 3,63 |
| Large | 1132258 | 4470 | 190912 | 20,0 | 0,832 | 0,833 | 1,20 |
| M 12,5 % | 511754 | 2040 | 88576 | 15,8 | 0,278 | 0,279 | 3,60 |
| M 50 % | 511754 | 2040 | 88576 | 16,0 | 0,278 | 0,279 | 3,60 |

Tiny alcanza 22,1 veces el tiempo real con unos 28 mil parámetros. Base cuesta 1,51 veces Tiny y Small 1,35 veces Base. Medium cuesta 2,99 veces Small. Large cuesta 3,02 veces Medium por 0,212 dB adicionales en p232, con un margen de apenas el 17 % del tiempo de audio en el núcleo dedicado. Bajo carga simultánea durante la paridad llegó a RTF mediano 1,07. Reservaría Large para offline o entornos con presupuesto de cómputo garantizado.

Retardo algorítmico de 512, 704 y 824 muestras (10,67, 14,67 y 17,17 ms) para hops 512, 320 y 200. La integración debe sumar captura y cómputo. El grafo espera un único bloque por llamada, con todas sus cachés. Las pruebas de reinicio, prefijos causales, cuatro silencios exactos y finitud pasaron en todos los candidatos validados.

## Paridad y picos

Los máximos de error comparan PyTorch con rejilla causal y ONNX hop a hop en 25 p232 y 40 bordes. Los picos y recuentos de módulo ≥1 usan 1017 archivos por estudiante. Se añade la suite de 512 pares de imitación a los 505 comunes. La columna de imitación es SI-SDR contra etiquetas históricas con RMS >0,001.

| Modelo | Máx. abs. | RMS máximo | Pico | ≥1 | Imitación dB |
|---|---:|---:|---:|---:|---:|
| Tiny | 1,737e-05 | 1,065e-06 | 1,0467 | 193 | 8,211 |
| Base | 9,546e-05 | 2,579e-06 | 1,0194 | 63 | 9,417 |
| Small | 8,029e-05 | 3,132e-06 | 1,0182 | 70 | 9,168 |
| Medium | 1,070e-04 | 3,864e-06 | 1,0096 | 32 | 6,042 |
| Large | 7,048e-04 | 1,880e-05 | 1,0129 | 31 | 5,483 |
| M 12,5 % | 1,515e-04 | 9,757e-06 | 1,0066 | 4 | 6,862 |
| M 50 % | 9,882e-05 | 2,812e-06 | 0,9966 | 0 | 8,554 |

En los 505 comunes, Voice Isolator alcanza 1,544 y 331 muestras con módulo ≥1. Los siete grafos tienen cero muestras de ese tipo en los 505 comunes. Todos los excesos de los estudiantes proceden de la suite de imitación. Los valores se midieron antes de cuantizar. Conviene reservar margen al convertir a PCM.

Large presenta un aviso de paridad. El RMS excedió 1e−5 en dos pausas. El peor caso, valid_0017_pause_mix.wav, dio 1,88e−5 RMS tanto frente a PyTorch por bloques como frente a la forma de onda completa alineada. Entre las dos ejecuciones PyTorch el RMS fue 1,90e−8. La diferencia aparece con ONNX Runtime. Se mantiene strict_parity=false para Large y se recomienda revisión antes de adoptarlo. El resto pasa ambos umbrales de esta corrida. Medium y M 12,5 % también merecen atención si se exige el máximo absoluto de 1e−4 usado en v5.

El encuadre explica la mayor parte de la distancia a las cifras PyTorch iniciales. Con las mismas longitudes truncadas por hop y padding centrado de ceros, PyTorch obtiene 20,487 y 20,929 dB. Al desplazar el inicio de las tramas para imitar la caché causal obtiene 20,438 y 20,648 dB. Al incluir todas las muestras en ONNX se llega a 20,436 y 20,648. Ver metrics/*.phase.json.

## Ajuste con etiquetas de Voice Isolator

Los modelos se ajustaron en fp32 únicamente sobre train. Las estadísticas BN permanecieron fijas. Se aplicó objetivo de identidad en voz limpia y cero en ruido, silencio y tramo de pausa. La criba PyTorch de 505 archivos dio los siguientes resultados. Las cifras de esta tabla son de selección, excluidas de la comparación de despliegue.

| Modelo | p232 | p5 | Preserve | Voz limpia | Ruido | Pausa |
|---|---:|---:|---:|---:|---:|---:|
| medium-16 | 15,309 | 10,287 | 2,882 | 0,05252 | 0,00597 | 0,00377 |
| medium-48 | 19,510 | 11,721 | 3,560 | 0,05908 | 0,01034 | 0,00556 |
| medium-128 | 18,878 | 10,972 | 4,692 | 0,04429 | 0,00749 | 0,00404 |
| M 12,5 % | 20,353 | 12,857 | 2,480 | 0,05777 | 0,00851 | 0,00368 |
| M 25 % | 20,196 | 12,796 | 3,663 | 0,05660 | 0,00892 | 0,00347 |
| M 50 % | 19,896 | 12,505 | 5,129 | 0,05017 | 0,00782 | 0,00293 |
| large-16 | 15,780 | 10,068 | 3,426 | 0,05988 | 0,01022 | 0,00382 |
| large-48 | 19,375 | 11,536 | 4,003 | 0,05328 | 0,01093 | 0,00458 |

El paso 128 de Medium mejora la voz limpia, pero pierde 1,56 dB en p232. Large a 48 pasos pierde 1,27 dB y aumenta el residual de ruido. Se descartaron los dos como sustitutos generales. La ejecución inicial de entrenamiento coincidió con la memoria reservada por el teacher y falló antes del primer paso. La ejecución completa se reinició desde los pesos públicos tras liberar la GPU. El lanzador serializa esos trabajos.

**M 12,5 %** (work/medium-div8) gana 1,58 dB en preserve y reduce el RMS de pausa alrededor del 12 % por 0,083 dB en p232, con más ruido residual. **M 50 %** (work/medium-div2) ofrece el mejor preserve y early de esta ronda. Respecto al Medium público mejora también los tres errores RMS de borde y reduce la peor pérdida de nivel a 17,6 dB. Pierde 0,54 dB en p232 y todavía atenúa más de 6 dB en 7 de 12 voces. Frente a Small mejora p5 en 1,63 dB, pero cuesta más y deja más ruido y más señal en las pausas. Recomiendo probar M 50 % cuando la prioridad sea preservar la sala. Ninguna mezcla añade un sexto tamaño.

## Alcance y reproducción

Selección solo en dev/valid. Los intervalos son descriptivos y no corrigen la búsqueda entre candidatos. No hubo prueba de escucha controlada ni evaluación en dispositivos de destino. Los resultados de un hablante y de 12 ejemplos por caso no bastan para decidir un reemplazo general. La decisión de adopción queda en Devin.

Ver PIPELINE-V6.md, MANIFEST.json, inputs.json, train.jsonl, valid.jsonl, metrics/summary.csv, metrics/paired.json y tests.log. Los archivos de audio son float32 originales o salidas sin normalización externa. Los nombres de archivo permiten comparar directamente las señales. Los estados de entrenamiento y reanudación permanecen en work.
