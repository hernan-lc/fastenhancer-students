# FastEnhancer student v9 · Medium a 48 kHz

## Decisión dev

Recomiendo **medium-speech-v9** para priorizar voz limpia y supresión de ruido. Es el mismo modelo que Head-128. Mantendría **medium-balanced-v8** cuando pesen más p232 y su percentil bajo. Small v5 conserva la ventaja de velocidad y de pausas. Tiny, Base y los demás controles siguen sin cambios.

Head-128 cumple los objetivos de Preserve, Early, ruido y limpio, con cero casos por debajo de −6 dB en los 12 limpios. Faltan 0,320 dB en p232, 0,235 en p5 y 0,203 en Dry respecto de las metas. El RMS de pausa excede el objetivo en 0,00024. Frente a Voice Isolator queda una brecha de 1,66 dB en Dry. No hay evidencia de equivalencia perceptual.

Se corrigió el clipping de Peaks-192 reentrenando solo la última proyección de la máscara con referencias de entrenamiento ajustadas por pico. En el archivo de imitación distill_007700.wav pasó de 1,0074 a 0,9887. No hay limitador, interpolación ni ganancia adicional en inferencia. La peor voz limpia queda cerca del umbral, a −5,80 dB. Conviene escuchar valid_0009 y valid_0024 antes de decidir el uso.

## Resultados ONNX por salto

| Modelo | p232 | p5 | Preserve | Early | Dry | Ruido | Pausa | Limpio | Mín. dB | Clip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small v5 | 19,612 | 10,871 | 4,446 | 4,365 | -7,553 | 0,00552 | 0,00190 | 0,04553 | -9,18 | 70 |
| Blend-9 v7 | 20,554 | 12,808 | 7,050 | 6,149 | -8,229 | 0,00590 | 0,00342 | 0,04645 | -16,25 | 0 |
| Spec-128 v8 | 20,445 | 12,733 | 9,567 | 7,205 | -8,120 | 0,00678 | 0,00390 | 0,03218 | -10,12 | 0 |
| Balanced v8 | 20,468 | 12,765 | 8,376 | 6,799 | -8,154 | 0,00585 | 0,00340 | 0,03964 | -14,75 | 0 |
| Balanced-128 | 20,413 | 12,751 | 9,267 | 7,089 | -8,064 | 0,00601 | 0,00351 | 0,03293 | -12,35 | 0 |
| Spec-128 | 20,397 | 12,724 | 10,139 | 7,311 | -8,061 | 0,00679 | 0,00397 | 0,02802 | -8,47 | 0 |
| Balanced-384 | 20,292 | 12,708 | 10,621 | 7,305 | -7,996 | 0,00614 | 0,00375 | 0,02364 | -6,21 | 1 |
| Balanced-640 | 20,221 | 12,677 | 11,221 | 7,347 | -7,946 | 0,00607 | 0,00383 | 0,01781 | -4,01 | 2 |
| Balanced-992 | 20,157 | 12,654 | 11,658 | 7,338 | -7,950 | 0,00696 | 0,00408 | 0,01161 | -1,80 | 4 |
| Peaks-192 | 20,233 | 12,669 | 10,767 | 7,112 | -8,001 | 0,00457 | 0,00327 | 0,01948 | -5,69 | 2 |
| Head-128 | 20,230 | 12,665 | 10,801 | 7,115 | -8,003 | 0,00454 | 0,00324 | 0,02052 | -5,80 | 0 |
| Balanced-128-fft64 | 20,413 | 12,751 | 9,267 | 7,089 | -8,064 | 0,00601 | 0,00351 | 0,03293 | -12,35 | 0 |
| Voice Isolator | 20,866 | 13,241 | -3,497 | -3,196 | -6,343 | 0,01497 | 0,00493 | 0,08712 | -2,46 | 331 |

Preserve, Early y Dry usan los mismos 72 archivos. p232 y p5 corresponden a 393 archivos. Ruido, pausas y error limpio son medias de RMS por archivo. Las comparaciones con Voice Isolator cubren 505 archivos comunes. Los 512 pares adicionales de los estudiantes también cuentan para clipping. Los nombres abreviados Balanced-N, Spec-N, Peaks-N y Head-N de v9 corresponden a medium-context- seguido del inicio o etapa en minúsculas y su paso. Los resultados heredados son de v8.

### Diferencias de Head-128 frente a los controles

Cada celda muestra diferencia e intervalo bootstrap del 95 % tras 5.000 remuestreos pareados. Para los tres RMS favorece el signo negativo.

| Métrica | Small v5 | Blend-9 v7 | Spec-128 v8 | Balanced v8 |
|---|---|---|---|---|
| p232 | +0,618 [+0,497 a +0,733] | -0,324 [-0,411 a -0,245] | -0,216 [-0,280 a -0,158] | -0,238 [-0,302 a -0,182] |
| p5 | +1,794 [+1,449 a +2,494] | -0,142 [-0,337 a +0,057] | -0,067 [-0,147 a +0,134] | -0,099 [-0,205 a +0,043] |
| Preserve | +6,355 [+4,943 a +7,835] | +3,751 [+2,633 a +4,940] | +1,234 [+0,693 a +1,829] | +2,425 [+1,647 a +3,252] |
| Early | +2,750 [+1,946 a +3,713] | +0,966 [+0,419 a +1,553] | -0,091 [-0,316 a +0,138] | +0,316 [-0,006 a +0,664] |
| Dry | -0,450 [-0,936 a +0,047] | +0,225 [-0,268 a +0,840] | +0,117 [-0,192 a +0,536] | +0,151 [-0,252 a +0,727] |
| Ruido | -0,00099 [-0,00365 a +0,00106] | -0,00136 [-0,00244 a -0,00042] | -0,00224 [-0,00335 a -0,00137] | -0,00131 [-0,00197 a -0,00071] |
| Pausa | +0,00135 [+0,00020 a +0,00280] | -0,00018 [-0,00150 a +0,00127] | -0,00065 [-0,00167 a +0,00046] | -0,00015 [-0,00128 a +0,00113] |
| Limpio | -0,02501 [-0,03934 a -0,01178] | -0,02593 [-0,03864 a -0,01369] | -0,01166 [-0,02013 a -0,00461] | -0,01912 [-0,03036 a -0,00886] |

Frente a Balanced v8, Head-128 mejora Preserve en 54 de 72 mezclas, ruido en 12 de 12 y limpio en 9 de 12. Gana en 69 de 393 p232. Solo gana en 20 de 72 Dry pese a la media positiva. Los intervalos de Dry, Early, p5 y pausa incluyen cero. El promedio de imitación también baja 0,100 dB en 454 pares con energía suficiente. Los intervalos son descriptivos porque se seleccionó en dev.

## Qué cambió con un segundo de contexto

Se completó un recorrido sobre los 15.872 registros, 4 h 24 min 32 s de audio recortado, doble duración por fila que en v8. En la T4, Balanced necesitó 779,3 s sumando los 992 pasos, con 20,37 ejemplos/s, 7,79 GiB de memoria máxima asignada por PyTorch y lote 16. Se reanudó en el paso 128. training.csv incluye los bloques de 32 pasos y las demás etapas. Las mediciones incluyen contención ocasional con la criba y la evaluación.

Con el mismo audio, orden, inicialización Balanced, objetivo y 128 actualizaciones, reiniciar a mitad de cada segundo permite contrastar la continuidad del modelo. En la criba PyTorch, continuar mejora Preserve en 0,055 dB [0,014, 0,094] y Dry en 0,010 [−0,007, 0,032]. El RMS de pausas sube de 0,00349 a 0,00351. El beneficio en Dry es incierto. El control también cambia el contexto convolucional y el relleno en el corte. No se puede atribuir la trayectoria completa al estado recurrente.

A igualdad de 128 pasos Spec conserva más voz que Balanced y reduce más el error limpio, pero deja más ruido y pausas. Se eligió Balanced para prolongar el recorrido por sus residuales menores. Su peor ganancia limpia mejoró desde −14,75 dB en v8 hasta −1,80 dB al completar la época. El deterioro de p232, las pausas y los picos desaconseja usar directamente el último paso. No se entrenó Large.

## Cola y ruido

En train, el generador silencia la voz antes de la convolución. En las 501 pausas con RIR, la media de RMS de sala en los primeros 100 ms y en el resto fue 0,04409 y 0,00772. El teacher entregó 0,00671 y 0,00040. La voz seca era cero. La pérdida ponderó la presión hacia cero con medias 0,182 y 0,674. En las 460 pausas sin RIR los pesos medios fueron 0,998 y 0,992. La máscara utiliza la sala aislada de entrenamiento y no requiere un detector en producción.

En cambio los 12 bordes de validación tienen ceros de referencia en los 500 ms iniciales y finales. En Head-128 frente a Balanced v8 el RMS medio antes de la voz baja de 0,00365 a 0,00310. Durante los primeros 100 ms tras el corte sube de 0,00362 a 0,00510 y en los últimos 400 ms sube de 0,00100 a 0,00125. La pequeña mejora agregada oculta un retroceso tras la voz. Estas regiones no identifican por sí mismas cuánto es ruido o cola. El siguiente experimento debería distinguir cortes abruptos de la referencia de sala de pausas con decaimiento natural y medir ambos por separado.

## Seguridad técnica y coste

Head-128 pasó paridad con máximo absoluto 0,0001972 y peor RMS 0,00000699. El salto es de 320 muestras y el retardo es de 704. Pasó los prefijos causales, reinicios, finitud y silencio digital. Cero muestras con clipping en 1.017 archivos. El grafo tiene 511.754 parámetros desplegados, 88.576 bytes de caché, 2.089.210 bytes de ONNX y 15,75 MiB de RSS incremental. En un hilo la mediana de RTF fue 0,2783 (3,59×) frente a 0,2768 (3,61×) para Medium publicado medido en esta sesión. La diferencia observada de +0,55 % no permite afirmar que el coste sea estrictamente menor o igual.

El paso 128 de Balanced incumplía paridad en valid_0009_clean_only.wav. Pasar solo la primera DFT a doble precisión redujo el peor RMS de 1,175×10⁻⁵ a 2,851×10⁻⁶ en 65 archivos y mantuvo el resultado de calidad redondeado. La variante lleva el sufijo -fft64. Balanced-384, Balanced-640, Balanced-992 y Peaks-192 excedieron el umbral de clipping en la validación de imitación. Balanced-992 también falló paridad. Los descartes se conservan para auditoría. Los controles heredados no reciben una nueva certificación técnica.

PIPELINE-V9.md explica reproducción, reanudación y límites de la comparación. Los ejemplos WAV incluyen las dos voces limpias con peor ganancia en Balanced v8. Los objetivos de v8 se leen en origen. No se copió el corpus ni se renderizó el conjunto entero. La decisión usa exclusivamente dev y validación. No estima el rendimiento en una nueva evaluación independiente.
