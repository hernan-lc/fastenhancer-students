# FastEnhancer student v10 · Decisión dev a 48 kHz

**Ningún candidato domina a Voice Isolator streaming. Mantendría Speech v9 como referencia operativa.** Si el coordinador quiere contrastar una variante con mayor protección de voz, llevaría **medium-t50-992-fft64.pth y .onnx**. Es la única receta nueva con paridad verificada, cero clipping y las 12 voces limpias por encima de −6 dB. Queda 1,648 dB por debajo de VI en seco y 1,191 dB por debajo del umbral de −6,8. Su error limpio mejora frente a v9 en promedio, con incertidumbre. El ruido medio empeora y p232 cae 0,024 dB. No recomendaría cambiar de versión por esa evidencia.

La selección usa exclusivamente dev/valid. No se hizo validación estricta. Se completaron cinco recorridos de 992 pasos de lote 16 y contexto de un segundo, todos desde Speech v9, y una continuación de 192 pasos desde T85. La misma inicialización permite aislar el cambio de pesos en los tres primeros. No se probó otro inicio. No hay interpolación, limitador ni ganancia fija en inferencia.

## Calidad por archivo en dB

La comparación primaria es SI-SDR centrada contra clean_dry de las mismas 72 mezclas. Δentrada es la ganancia sobre la mezcla. Preserve y Early se muestran para entender el cambio de referencia. p232 es la media de 393 archivos y p5 su percentil 5. Más alto es mejor, también cuando el valor es negativo.

| Modelo | Dry | Δentrada | Preserve | Early | p232 | p5 |
|---|---:|---:|---:|---:|---:|---:|
| Small v5 | -7,553 | 1,616 | 4,446 | 4,365 | 19,612 | 10,871 |
| Blend9 v7 | -8,229 | 0,940 | 7,050 | 6,149 | 20,554 | 12,808 |
| Spec128 v8 | -8,120 | 1,049 | 9,567 | 7,205 | 20,445 | 12,733 |
| Balanced v8 | -8,154 | 1,014 | 8,376 | 6,799 | 20,468 | 12,765 |
| Speech v9 | -8,003 | 1,165 | 10,801 | 7,115 | 20,230 | 12,665 |
| Voice Isolator | -6,343 | 2,826 | -3,497 | -3,196 | 20,866 | 13,241 |
| T50 DFT64 | -7,991 | 1,178 | 11,129 | 7,261 | 20,206 | 12,658 |
| T70 | -7,992 | 1,176 | 10,316 | 7,185 | 20,324 | 12,695 |
| T85 | -7,999 | 1,170 | 9,544 | 7,057 | 20,398 | 12,716 |
| Dry85 | -8,022 | 1,147 | 9,222 | 6,980 | 20,407 | 12,723 |
| Room95 | -8,023 | 1,145 | 10,079 | 7,004 | 20,228 | 12,686 |
| Protect DFT64 | -8,018 | 1,150 | 9,247 | 6,904 | 20,382 | 12,673 |

El barrido T50 → T85 mueve Preserve −1,585 dB y p232 +0,193 dB, mientras Dry cambia apenas −0,008 dB. La caída de Preserve no demuestra una mejora en seco. Dry85 añade pérdida de onda seca a T85 y pierde 0,023 dB en Dry. El seco de entrenamiento tiene el nivel anterior a la mezcla y puede diferir en fase. Room95 prueba correlación centrada, más peso teacher y voz de sala sin ruido como limpio. No recupera la brecha. Al cambiar tres factores no se puede atribuir el resultado a uno solo.

Todos los recorridos completos mantienen p232 ≥ 20,2 y p5 ≥ 12,5. Ninguno alcanza −6,8 en seco. El rango observado de Dry en los cinco es de solo 0,032 dB. Es evidencia de poca respuesta a estos objetivos con este inicio, tasa y duración. **No se ha establecido un techo de capacidad**. Small v5 incluso supera en seco a estos Medium con otros compromisos. Para distinguir arquitectura de optimización haría falta controlar el contrato de entrenamiento al variar capacidad y presupuesto.

## Bordes y saturación

Ruido, pausa y limpio son medias de RMS por archivo, con 12 casos cada uno. Limpio mide error de onda frente a la referencia de sala. Mín. es la peor relación RMS salida/referencia en limpio. Las últimas columnas cuentan muestras de módulo ≥ 1 en 505 archivos comunes y en toda la evaluación de cada modelo, 1.017 para estudiantes y 505 para VI. Los cuatro silencios digitales dieron cero.

| Modelo | Ruido | Pausa | Limpio | Mín.dB | <−6dB | Clip505 | ClipTotal |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small v5 | 0,00552 | 0,00190 | 0,04553 | -9,18 | 5 | 0 | 70 |
| Blend9 v7 | 0,00590 | 0,00342 | 0,04645 | -16,25 | 4 | 0 | 0 |
| Spec128 v8 | 0,00678 | 0,00390 | 0,03218 | -10,12 | 2 | 0 | 0 |
| Balanced v8 | 0,00585 | 0,00340 | 0,03964 | -14,75 | 2 | 0 | 0 |
| Speech v9 | 0,00454 | 0,00324 | 0,02052 | -5,80 | 0 | 0 | 0 |
| Voice Isolator | 0,01497 | 0,00493 | 0,08712 | -2,46 | 0 | 331 | 331 |
| T50 DFT64 | 0,00517 | 0,00305 | 0,01791 | -3,40 | 0 | 0 | 0 |
| T70 | 0,00388 | 0,00269 | 0,02513 | -6,33 | 1 | 0 | 0 |
| T85 | 0,00344 | 0,00246 | 0,02873 | -7,86 | 2 | 0 | 0 |
| Dry85 | 0,00331 | 0,00239 | 0,02997 | -9,01 | 2 | 0 | 0 |
| Room95 | 0,00367 | 0,00289 | 0,02658 | -7,57 | 2 | 0 | 0 |
| Protect DFT64 | 0,00307 | 0,00230 | 0,03037 | -10,35 | 2 | 0 | 0 |

T50 cumple el objetivo de limpio de 0,022, pero excede los umbrales de ruido y pausa en 0,00117 y 0,00155. En valid_0009 y valid_0024 pasa de −5,80 y −2,42 dB de v9 a −3,40 y −1,65 dB. T70 ya deja la primera en −6,33. T85 pierde −7,67 y −7,86 dB. Dry85 llega a −9,01 y Protect a −10,35 dB. Son motivos para descartar esas variantes aunque mejoren p232 o la supresión. El pico de VI es 1,544. Ningún estudiante nuevo satura en la batería medida. Eso no garantiza ausencia de clipping fuera de ella.

## Antes y después de voz

Las pausas de validación cortan la referencia de sala en ambos extremos. Pre mide los 500 ms iniciales. Las dos ventanas siguientes empiezan al terminar la voz. Son medias de RMS salvo la mediana pre y la media de potencias tardías. En MT se evalúan aparte bloques con seco débil y energía de sala tras voz activa, 15 archivos tempranos y 17 tardíos. Es un diagnóstico de posible cola con ruido residual. PIPELINE-V10.md detalla los umbrales.

| Modelo | Pre | MedianaPre | 0–100 | 100–500 | PotenciaTardía | MT0–100 | MT100–500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small v5 | 0,001876 | 0,001343 | 0,001682 | 0,001056 | 4,31e-06 | 0,001969 | 0,000184 |
| Blend9 v7 | 0,003794 | 0,002054 | 0,003318 | 0,001071 | 4,77e-06 | 0,004416 | 0,000610 |
| Spec128 v8 | 0,004334 | 0,002220 | 0,004122 | 0,001178 | 4,78e-06 | 0,007369 | 0,002516 |
| Balanced v8 | 0,003645 | 0,001788 | 0,003625 | 0,001000 | 4,54e-06 | 0,004941 | 0,001219 |
| Speech v9 | 0,003103 | 0,001031 | 0,005105 | 0,001255 | 7,68e-06 | 0,013179 | 0,004035 |
| Voice Isolator | 0,006550 | 0,000870 | 0,001706 | 0,000075 | 1,27e-08 | 0,002424 | 0,000247 |
| T50 DFT64 | 0,002948 | 0,000871 | 0,004804 | 0,001125 | 6,47e-06 | 0,013284 | 0,004081 |
| T70 | 0,002824 | 0,001023 | 0,003854 | 0,000770 | 2,69e-06 | 0,009443 | 0,003569 |
| T85 | 0,002668 | 0,000992 | 0,003209 | 0,000563 | 1,02e-06 | 0,006257 | 0,002784 |
| Dry85 | 0,002624 | 0,000989 | 0,002976 | 0,000497 | 6,80e-07 | 0,005440 | 0,002390 |
| Room95 | 0,003082 | 0,001149 | 0,004062 | 0,000810 | 3,37e-06 | 0,009595 | 0,003451 |
| Protect DFT64 | 0,002518 | 0,000856 | 0,002982 | 0,000436 | 5,91e-07 | 0,005236 | 0,002250 |

En valid_0017 y valid_0014 el RMS pre de VI es 0,04080 y 0,02056. Al omitir ambos solo para comprobar sensibilidad, la pausa oficial media de los diez restantes es 0,00157 para VI, 0,00230 para v9, 0,00222 para T50 y 0,00207 para T85. La tabla principal conserva todos los casos, incluidos ceros aislados de la referencia. T50 pierde frente a VI en los 12 finales tardíos. T85 reduce el RMS tardío de v9 un 55 %, pero aún deja unas 7,5 veces el de VI. En MT tardío T85 deja unas 11 veces el RMS de VI. La media global de pausa favorece al estudiante y oculta esa desventaja.

## Diferencias pareadas de T50 DFT64

Se resta cada referencia al candidato. Los corchetes indican IC percentiles del 95 % sobre 5.000 remuestreos pareados de archivos. En las primeras tres filas favorece al candidato un valor positivo, en el resto uno negativo. Los intervalos son descriptivos tras selección. metrics/paired.json incluye cada variante frente a las dos referencias, con recálculo de p5 por remuestra y ventanas MT.

| Magnitud | Frente a Speech v9 | Frente a VI |
|---|---:|---:|
| Dry | +0,012 [-0,022 a +0,050] | -1,648 [-3,221 a -0,033] |
| p232 | -0,024 [-0,031 a -0,016] | -0,660 [-0,787 a -0,542] |
| p5 | -0,007 [-0,082 a +0,039] | -0,583 [-1,406 a +0,304] |
| Ruido | +0,000635 [-0,000303 a +0,002396] | -0,009799 [-0,027089 a +0,000453] |
| Pausa | -0,000193 [-0,000393 a -0,000003] | -0,001876 [-0,005688 a +0,000938] |
| Limpio | -0,002611 [-0,006814 a +0,000907] | -0,069206 [-0,086092 a -0,051409] |
| Pre | -0,000155 [-0,000368 a +0,000060] | -0,003602 [-0,010042 a +0,000954] |
| 0–100 | -0,000301 [-0,000627 a -0,000081] | +0,003098 [+0,000676 a +0,006858] |
| 100–500 | -0,000130 [-0,000343 a +0,000012] | +0,001050 [+0,000154 a +0,002476] |

Frente a VI, T50 gana en seco en 23 de 72 archivos y en p232 en 62 de 393. Reduce el error limpio en los 12 casos, el residual de ruido en 5 de 12 y la pausa en 6 de 12. Los intervalos de ruido y pausa incluyen cero. La mediana del RMS de ruido de VI es 0,00080 frente a 0,00121 de T50. La ventaja de media en estos bordes no implica superioridad sistemática. En seco frente a v9 el intervalo también incluye cero.

## Coste y despliegue

Un hilo en CPU 7 de Xeon Platinum 8259CL, un p232 de calentamiento y los mismos nueve siguientes por modelo. RTF y p95 expresan segundos por segundo de audio. ×TR es la velocidad inversa de la mediana. Se midió ORT para estudiantes y la API streaming FP32 de VI en CPU. La calidad de VI procede de su ejecución streaming en GPU. Se solaparon algunos tiempos con otros trabajos en la máquina, por lo que diferencias pequeñas entre Medium no son concluyentes.

| Modelo | RTF | p95 | ×TR | Máx.abs. | Máx.RMS |
|---|---:|---:|---:|---:|---:|
| Small v5 | 0,0953 | 0,0962 | 10,49 | 8,03e-05 | 3,13e-06 |
| Blend9 v7 | 0,2850 | 0,2858 | 3,51 | 9,27e-05 | 2,81e-06 |
| Spec128 v8 | 0,2824 | 0,2835 | 3,54 | 2,94e-04 | 8,15e-06 |
| Balanced v8 | 0,2850 | 0,2861 | 3,51 | 2,07e-04 | 6,56e-06 |
| Speech v9 | 0,2853 | 0,2865 | 3,51 | 1,97e-04 | 6,99e-06 |
| Voice Isolator | 8,2425 | 10,4704 | 0,12 | — | — |
| T50 DFT64 | 0,2876 | 0,2896 | 3,48 | 1,06e-04 | 4,29e-06 |
| T70 | 0,2834 | 0,2848 | 3,53 | 8,81e-05 | 5,11e-06 |
| T85 | 0,2793 | 0,2809 | 3,58 | 1,50e-04 | 6,71e-06 |
| Dry85 | 0,2817 | 0,2839 | 3,55 | 1,86e-04 | 7,25e-06 |
| Room95 | 0,2906 | 0,2925 | 3,44 | 1,42e-04 | 7,16e-06 |
| Protect DFT64 | 0,2870 | 0,2890 | 3,48 | 6,26e-05 | 3,53e-06 |

Los Medium v10 tienen 511.754 parámetros desplegados, unos 2,09 MB ONNX y 88.576 bytes de caché frente a 232,78 MB de pesos de VI. T50 DFT64 consume 0,288 s/s, unas 29 veces menos tiempo que VI. Su velocidad es 3,48× frente a 3,51× de v9 en esta máquina. Si se exige alcanzar 3,6× de velocidad, T50 queda por debajo. El lector obtiene dinámicamente del grafo el salto de 320 y retardo de 704 muestras. La entrada ONNX individual es de un salto. El lector admite longitud arbitraria.

La exportación inicial medium-t50-992.onnx dio RMS máximo 1,049e−5, superior al límite de 1e−5. Se conserva como diagnóstico. Usar el sufijo **-fft64**, que cambia solo la primera DFT y pasó la validación completa. Protect también superó el límite en FP32 (1,245e−5) y figura con su reevaluación -fft64. Los demás estudiantes de las tablas usan FP32. La paridad se comprueba contra PyTorch en 65 archivos con límite absoluto 1e−3. Se verificaron reinicio, silencio, causalidad por prefijos y validez ONNX. Las 35 pruebas de la suite pasaron.

## Archivos y escucha

En la raíz, las variantes T70, T85, Dry85 y Room95 se denominan medium seguido del identificador en minúsculas y el paso 992, separados por guiones. Protect DFT64 es medium-protect-192-fft64. Se conservan para análisis. En audio/ se pueden comparar input, ref, dry cuando existe, vi, medium-context-head-128 y medium-t50-992-fft64 con idéntico sufijo. Escuchar valid_0009 y valid_0024 para nivel, valid_0014 y valid_0017 para prevoz, valid_0002 para liberación, valid_0000_snr-05 y valid_0036_snr+10 para mezcla, y p232_001 para voz. Los WAV flotantes no están normalizados.

metrics/summary.csv, clean.csv y los archivos *.regions.csv contienen valores sin redondear. MANIFEST.json registra hashes SHA-256, revisión y versiones. tests.log recoge las pruebas. El coordinador decide si procede una evaluación independiente.
