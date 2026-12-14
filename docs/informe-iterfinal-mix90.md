# FastEnhancer Medium · Preservación en seco y eliminación de cola a 48 kHz

**Recomendación para desarrollo · [mix90.onnx](mix90.onnx) y [mix90.pth](mix90.pth).** En p232 alcanza **19,937 dB** de SI-SDR, a **0,292 dB de v9**. La cola media es **0,00001552 RMS**, equivalente a **0,076× RTS**. Pasa las pruebas de streaming y no produjo muestras de módulo ≥1 en ninguno de los dos bancos.

El modelo recupera 1,001 dB en p232 frente a RTS. En sala, la voz pierde 3,000 dB de nivel frente a la entrada. El cociente de cola normalizada por voz frente a RTS sigue en 0,065×. El coste acústico frente a RTS es una caída de 0,537 dB en la comparación con voz seca alineada en sala y un aumento del error limpio de 0,0019098 a 0,0024466 RMS. La media en p232 cumple el objetivo. El IC del 95 % para el cambio frente a v9 va de -0,385 a -0,195 dB. Los intervalos describen estos datos de desarrollo y no corrigen la selección de variantes. Queda por comprobar la generalización a otros hablantes.

## Objetivos de desarrollo

La referencia de cola es la media de RTS en este banco. El límite de 1,5× equivale a 0,00030582 RMS. El límite de pérdida de 0,4 dB frente a v9 exige al menos 19,830 dB en p232. La decisión usa las medias sin redondear.

| Pesos | Cola / RTS | IC 95 % | Colas menores que RTS | Δ p232 vs. v9 (dB) | Ambas medias | Streaming |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mixed | 0,098 | 0,074 a 0,124 | 139 | -0,409 | No | Sí |
| mix90 | 0,076 | 0,053 a 0,108 | 139 | -0,292 | Sí | Sí |
| mix70 | 0,190 | 0,130 a 0,264 | 136 | -0,100 | Sí | No |

[mixed](mixed.onnx) es el paso final del único entrenamiento. Perdió 0,409 dB y motivó dos interpolaciones estáticas. [mix90](mix90.weights.json) usa 90 % de mixed y [mix70](mix70.weights.json) usa 70 %. El resto procede de la inicialización v9. Se interpolaron los tensores flotantes del estado, incluidas las estadísticas de normalización. Los contadores enteros proceden de mixed. Cada variante ejecuta una sola red Medium.

**mix70 queda descartado para streaming.** Aunque conserva mejor el seco, la comparación [de paridad](mix70.parity.json) en la sala sin ruido del caso 004 dio RMS 4.08e-05, por encima de 10⁻⁵. Se conservan [su ONNX](mix70.onnx) y [su PTH](mix70.pth) como referencia experimental. Solo mix90 satisface conjuntamente las dos medias y la paridad en esta ejecución.

## Banco reverberado

[140 casos](valid.json) de validación v2 con la semilla nueva 73160429. Se volvió a ejecutar cada sistema sobre las mismas cuatro entradas por caso a 48 kHz. El constructor de Fase A conserva dos segundos de voz con actividad al final, seguidos de 600 ms de silencio fuente. El final de referencia se desplaza al pico de la RIR. La semilla cambia las mezclas. Las salas proceden del mismo conjunto de validación de Fase A.

| Sistema | Cola RMS | Dry | ΔDry | Sala | Voz | Error limpio | Ruido | Pausa | Clip | Pico |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Entrada | 0,00649742 | -11,566 | 0,000 | 4,926 | 0,000 | 0,0000000 | 0,0882870 | 0,0535883 | 0 | 0,980 |
| v9 | 0,00565179 | -8,999 | 2,566 | 9,279 | -0,731 | 0,0049735 | 0,0043584 | 0,0040967 | 0 | 0,958 |
| RTS | 0,00020388 | -6,631 | 4,934 | 7,534 | -3,550 | 0,0019098 | 0,0026695 | 0,0005395 | 0 | 0,983 |
| dry | 0,00008289 | -2,732 | 8,833 | -2,323 | -4,521 | 0,0026985 | 0,0012443 | 0,0003493 | 18 | 1,054 |
| VI streaming | 0,00002668 | -7,005 | 4,561 | -3,468 | -0,782 | 0,0051309 | 0,0011343 | 0,0001826 | 502 | 1,295 |
| mixed | 0,00001990 | -7,033 | 4,532 | 7,466 | -3,308 | 0,0022610 | 0,0009473 | 0,0000931 | 0 | 0,974 |
| mix90 | 0,00001552 | -7,168 | 4,397 | 7,766 | -3,000 | 0,0024466 | 0,0010319 | 0,0001238 | 0 | 0,970 |
| mix70 | 0,00003872 | -7,533 | 4,033 | 8,402 | -2,290 | 0,0029617 | 0,0012680 | 0,0002525 | 0 | 0,961 |

Cola y Pausa son medias de RMS por archivo entre 100 y 500 ms tras el final alineado, en sala sin y con ruido continuo, respectivamente. Dry y Sala son SI-SDR en dB de la mezcla procesada frente a la voz seca alineada y la voz de sala. ΔDry resta la puntuación de entrada. Voz es la variación de nivel en dB antes del final en sala sin ruido. Error limpio mide RMS del error de onda en voz limpia y Ruido mide RMS de salida en ruido solo. Clip cuenta muestras de módulo ≥1 antes de cualquier conversión a PCM. Pico es el máximo absoluto.

| Sistema | Cola / voz | Cola AIR | Cola simulada | Nivel limpio (dB) | SI-SDR limpia (dB) | Limpios bajo −6 dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Entrada | 0,0706053 | 0,01019464 | 0,00595193 | 0,000 | 149,540 | 0 |
| v9 | 0,0688701 | 0,00877082 | 0,00519161 | -0,397 | 38,391 | 0 |
| RTS | 0,0039646 | 0,00009949 | 0,00021928 | -0,035 | 38,086 | 0 |
| dry | 0,0016024 | 0,00004545 | 0,00008841 | -0,040 | 35,458 | 0 |
| VI streaming | 0,0003694 | 0,00000701 | 0,00002959 | -0,023 | 28,606 | 0 |
| mixed | 0,0003444 | 0,00001531 | 0,00002058 | -0,128 | 39,324 | 0 |
| mix90 | 0,0002558 | 0,00000764 | 0,00001668 | -0,158 | 40,150 | 0 |
| mix70 | 0,0006110 | 0,00000749 | 0,00004332 | -0,218 | 41,467 | 0 |

Cola / voz promedia los cocientes por caso para controlar la atenuación general. El IC de cola usa 10.000 remuestreos pareados de 123 grupos de RIR, con igual peso por archivo. Las 18 RIR de AIR comparten grupo. La variación entre oficinas sigue sin medirse.

## Habla seca con ruido · p232 dev

Se procesaron los [393 pares completos](p232.json) a longitud original. La SI-SDR centrada se calcula por archivo en doble precisión y cada archivo pesa lo mismo. Se compensa el retardo declarado, sin búsqueda de desplazamiento. Los intervalos percentiles del cambio frente a v9 usan 10.000 remuestreos pareados de archivos. Este banco mide un solo hablante de desarrollo.

| Sistema | Media (dB) | Mediana | P5 | Δ vs. v9 | IC 95 % de Δ | Supera a v9 | Clip | Pico |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Entrada | 8,398 | 6,992 | 0,286 | -11,832 | -12,282 a -11,384 | 0 | 0 | 0,995 |
| v9 | 20,230 | 20,967 | 12,665 | 0,000 | 0,000 a 0,000 | 0 | 0 | 0,591 |
| RTS | 18,936 | 19,795 | 11,463 | -1,293 | -1,453 a -1,142 | 23 | 0 | 0,577 |
| dry | 17,347 | 17,721 | 11,041 | -2,883 | -3,064 a -2,705 | 8 | 0 | 0,537 |
| VI streaming | 20,866 | 21,775 | 13,241 | 0,636 | 0,515 a 0,760 | 327 | 0 | 0,662 |
| mixed | 19,821 | 20,638 | 12,638 | -0,409 | -0,514 a -0,302 | 91 | 0 | 0,580 |
| mix90 | 19,937 | 20,859 | 12,602 | -0,292 | -0,385 a -0,195 | 104 | 0 | 0,581 |
| mix70 | 20,129 | 20,988 | 12,673 | -0,100 | -0,171 a -0,024 | 143 | 0 | 0,581 |

## Streaming y coste en CPU

| ONNX | RTF mediano | RTF P95 | RTF máximo | RTF ≥1 |
| --- | ---: | ---: | ---: | ---: |
| v9 | 0,4533 | 0,7717 | 1,0198 | 1 |
| RTS | 0,4617 | 0,9260 | 1,0123 | 1 |
| dry | 0,4656 | 0,9492 | 1,0807 | 1 |
| mixed | 0,4605 | 0,9393 | 1,0920 | 1 |
| mix90 | 0,4601 | 0,8679 | 1,1058 | 1 |
| mix70 | 0,4621 | 0,7849 | 1,0138 | 1 |

ONNX Runtime 1.23.2 en Intel(R) Xeon(R) Platinum 8259CL CPU @ 2.50GHz, un hilo fijado al núcleo 7. Se descartó una llamada de calentamiento y se alternó el orden de modelos en [32 mezclas](timing.json) de 2,6 s. El RTF incluye el estado, el vaciado final y la compensación del retardo. En mix90 hubo mediciones por encima del tiempo real. La mediana por archivo no garantiza cumplir el plazo de cada bloque. VI se ejecutó en GPU y queda fuera de esta comparación de CPU.

| Pesos | Parámetros | Estado (bytes) | Error abs. máx. | RMS máx. | Silencio exacto | Reinicio | Prefijos (saltos) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mixed | 516147 | 88576 | 2.23e-05 | 1.47e-06 | Sí | Sí | [6, 11, 21] |
| mix90 | 516147 | 88576 | 2.74e-05 | 1.56e-06 | Sí | Sí | [6, 11, 21] |
| mix70 | 516147 | 88576 | 0.000353 | 4.08e-05 | Sí | Sí | [6, 11, 21] |

Salto de 320 muestras y retardo de 704 muestras. El control de causalidad compara los prefijos disponibles descontando el retardo. La paridad compara 24 señales con PyTorch alineado, con límites de 10⁻³ en máximo absoluto y 10⁻⁵ en RMS. No hay limitador ni ganancia fija de salida.

## Receta y trazabilidad

Una optimización de Medium desde v9 con la semilla 73160428, 10000 pasos de 16 × 48000 muestras, AdamP, LR máximo 2·10⁻⁴, subida lineal de 500 pasos y coseno hasta 10⁻⁶. [Recuentos](train.json) y [curvas](curvas.png) proceden del registro [mixed.jsonl](mixed.jsonl). El monitor cada 500 pasos usa solo los primeros 32 casos de cada banco en PyTorch. La tabla principal usa el ONNX sobre todos los casos. Hubo 0 reintentos de actualización por gradientes y el máximo de memoria asignada por PyTorch fue 4,60 GB.

| Tipo | Por lote | Proporción | Objetivo y peso por ejemplo |
|---|---:|---:|---|
| RIR | 7 | 43,75 % | 0,85 L(RTS-150) + 0,15 M(VI) y término de cola en dos casos |
| Seca con ruido | 7 | 43,75 % | L(seca) + 0,010 D(seca, 0,025) + 0,012 D(v9, 0,010) |
| Limpia | 1 | 6,25 % | L(entrada) |
| Ruido solo | 1 | 6,25 % | L(cero) |

Se suman los términos y se divide por 16. La pérdida L conserva la de Fase A con rejilla de streaming. Suma 0,30 MSE de magnitud, 0,20 MSE de componentes complejas, 0,30 MSE complejo tras resíntesis y nueva STFT, y 0,20 MAE temporal. Usa Hann 1024, salto 320 y compresión de magnitud a 0,3. M es MSE de magnitudes comprimidas tras resíntesis, para que la fase de VI no sustituya a la del objetivo RTS. D(t, a) = ln(1 + MSE(salida, t)/(a P + 10⁻⁶)), donde P es la potencia de entrada.

Se usaron únicamente manifiestos train v2 para optimizar. El SNR se sorteó entre −5 y 20 dB y el nivel entre −35 y −15 dB, con protección de pico en la síntesis. Cuatro casos de sala llevan ruido y tres no. Se provocó un cese de fuente entre 500 y 750 ms en uno con ruido y dos sin ruido, con fundido de 5 ms antes de la convolución. En esos dos sin ruido se añadió 0,003 ln(1 + E/(10⁻⁵ P + 10⁻⁹)), donde E es la potencia de los últimos 120 ms de salida. El ejemplo de ruido puro excluye la voz que conservaba la rama correspondiente de Fase A.

VI streaming generó las 70000 etiquetas de sala en GPU antes del ajuste. Hubo 9 recálculos en FP32 por valores no finitos. La caché FP16 se emparejó por SHA-256 de cada entrada regenerada. Para el anclaje se usó v9 congelado en GPU con la rejilla de streaming. El [control inicial](check.json) de 7 ejemplos midió error RMS relativo de 0,090 % frente al ONNX de v9. El ONNX del alumno funciona sin ejecutar los maestros. La mezcla, las pérdidas y los ceses cambiaron juntos, por lo que esta ejecución no permite atribuir el resultado a un único cambio.

## Archivos

- [Resumen completo](summary.json), [huellas de entrada](inputs.json), [verificaciones](verify.log) y [manifiesto SHA-256](MANIFEST.json). Los ficheros por sistema terminan en `.scores.json` y `.p232.json`.
- [Audios FLOAT](audio/) elegidos por [estadísticos de entrada](examples.json). En sala se usaron los percentiles 50, 80 y 95 de cola. En seco se usaron los percentiles 10, 50 y 90 de SI-SDR de entrada. El sufijo `reference` identifica la referencia limpia y `dry` el modelo de Fase A.
- [Reproducción](scripts/iter_final/replay.sh) desde la raíz del repositorio en la rama local `astra/iter-final`, base `7a56225`. El script recibe dos rutas nuevas para artefactos y caché temporal. La ejecución en CUDA puede variar ligeramente.

