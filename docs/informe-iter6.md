# Iteración 6 · Aislamiento de voz competidora y recuperación en sala

**Se alcanzó el objetivo conjunto.** Entre las nueve variantes de iter6 medidas en ONNX, ocho cumplen todas las condiciones. **duo2** dio el menor número de inserciones entre ellas. En las mismas 60 mezclas de iter5 pasa de 148 a **19 inserciones** respecto a tono9, una reducción del 87,2 %. Son **3,06/min** frente al máximo de 12. El WER baja de 44,33 % a **30,88 %**, por debajo del 36 %. En las 140 salas, el nivel medio de voz pasa de −1,6415 dB con mitad a **−0,9778 dB**, con 0,3222 dB de margen. No hubo recortes en las 953 señales de iter3 ni en las 120 señales de mezcla y teléfono.

[duo2 ONNX](duo2.onnx) · [Pesos PyTorch](duo2.pth) · [Escucha](audio/) · [Comparación CSV](comparacion.csv) · [Decisión](selection.json) · [Inventario SHA-256](MANIFEST.json)

**El coste está en los borrados.** duo2 baja de 74 a 5 las inserciones con coincidencia exclusiva en la voz secundaria frente a tono9. Al mismo tiempo, los borrados suben de 9 a 92, frente a 40 con mitad. Durante el solape sin ruido, la ganancia coherente de la principal baja de −0,51 a −2,94 dB y la de la secundaria de −5,00 a −10,65 dB. La SI-SDR del solape baja de 9,88 a 8,95 dB. En el grupo de +20 dB el WER sube de 4,9 % a 9,0 %. En telefonía limpia pasa de 14 a 31 errores. La ventaja global de aislamiento no garantiza conservar cada palabra del principal.

**Recuperación de nivel en sala.** La diferencia media frente a mitad es +0,664 dB, con intervalo pareado del 95 % de +0,511 a +0,819 dB. El nivel se acerca al de la entrada en 102 de 140 salas. La mejora también aparece al limitar la medida a ventanas de voz activa. La SI-SDR frente a la fuente seca alineada empeora de −6,40 a −7,04 dB. Por tanto, la recuperación de nivel puede incluir reverberación y no acredita una mejora de fidelidad a la fuente seca.

### Opciones según el uso

- **Máximo aislamiento por inserciones.** [duo2](duo2.onnx) es una copia exacta de s50, el paso 50 entrenado desde mitad. No requiere interpolación adicional ni procesado externo.
- **Menor WER.** [l300](l300.onnx) da 28,47 % con 3,87 inserciones/min y 75 borrados. Frente a duo2, registra 17 borrados menos en el alineamiento, a cambio de cinco inserciones adicionales.
- **Menos borrados entre los que cumplen.** [t50x60](t50x60.onnx) consigue 41 borrados, 33,71 % de WER y 11,44 inserciones/min. Iguala el WER de mitad con solo un borrado más y recupera 0,711 dB en sala. En telefonía tiene 19 errores.
- **Mayor nivel en sala.** [l50](l50.onnx) da −0,703 dB, 29,04 % de WER y 4,51 inserciones/min. En el mismo entrenamiento, continuar hasta el paso 300 reduce el WER y aumenta los borrados de 63 a 75.

![Errores por tipo y nivel de voz en sala de controles y candidatos](aislamiento.png)

**Selección.** Se priorizaron las inserciones entre quienes cumplen todos los umbrales antes de redondear. En caso de empate se usa el total de errores, después los borrados y por último el identificador. El nombre duo2 sustituye a s50 en las tablas para no contarlo dos veces. t50x50 conserva la voz en sala pero supera ambos máximos de reconocimiento. Las interpolaciones usan torch.lerp sobre los tensores flotantes y los enteros del segundo donante. En este dev se seleccionaron tanto los pasos como las interpolaciones. Las diferencias entre los mejores puntos son exploratorias.

**Coste de cálculo.** En la Tesla T4 las dos series registraron 1.689 y 373 segundos en los bucles de entrenamiento, incluidos los periodos compartidos con el cribado. El máximo de memoria asignada por PyTorch fue de 4,52 y 8,32 GB respectivamente, sin reintentos AMP. El ASR y la inferencia ONNX se ejecutaron en CPU.

## Reconocimiento y conservación de la voz

Cada sistema procesa las mismas 60 mezclas de iter5. Hay 706 palabras de referencia en 372,46 s. S, D e I son sustituciones, borrados e inserciones. «Exclusivas» cuenta inserciones presentes solo en la transcripción del secundario, respetando la multiplicidad.

| Red | WER % | S | D | I | I/min | Exclusivas | SI-SDR dB | Clip | Conjunto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | 50,42 | 157 | 19 | 180 | 29,00 | 105 | 5,62 | 0 | — |
| tono9 | 44,33 | 156 | 9 | 148 | 23,84 | 74 | 8,34 | 0 | No |
| mitad | 33,71 | 135 | 40 | 63 | 10,15 | 25 | 10,04 | 0 | No |
| duo06pct | 46,03 | 148 | 18 | 159 | 25,61 | 83 | 8,50 | 0 | No |
| l300 | 28,47 | 102 | 75 | 24 | 3,87 | 7 | 9,96 | 0 | Sí |
| l50 | 29,04 | 114 | 63 | 28 | 4,51 | 11 | 9,66 | 0 | Sí |
| m50x45 | 30,59 | 106 | 70 | 40 | 6,44 | 18 | 9,91 | 0 | Sí |
| m50x65 | 29,60 | 113 | 71 | 25 | 4,03 | 8 | 9,70 | 0 | Sí |
| m50x85 | 29,89 | 103 | 86 | 22 | 3,54 | 8 | 9,45 | 0 | Sí |
| t50x50 | 37,25 | 141 | 36 | 86 | 13,85 | 53 | 9,44 | 0 | No |
| t50x60 | 33,71 | 126 | 41 | 71 | 11,44 | 41 | 9,67 | 0 | Sí |
| t50x75 | 32,86 | 117 | 54 | 61 | 9,83 | 35 | 9,84 | 0 | Sí |
| duo2 | 30,88 | 107 | 92 | 19 | 3,06 | 5 | 9,14 | 0 | Sí |

La SI-SDR de mezcla usa el objetivo seco o RTS-150. «Conjunto» exige ambas metas de reconocimiento, las seis restricciones de iter3 y cero recortes también en mezcla y teléfono. El guion indica que falta un banco o que se trata de la entrada. [CSV sin redondear](comparacion.csv) · [Resultados por archivo](metrics.json)

### Diferencias de duo2 e intervalos del 95 %

| Frente a | Δ WER pp | Δ I/min | Δ D/N pp | Δ WER tel. pp | Mejor / igual / peor |
| --- | ---: | ---: | ---: | ---: | ---: |
| tono9 | -13,46 [-21,08 a -6,89] | -20,78 [-27,98 a -14,62] | 11,76 [6,62 a 18,09] | 2,41 [-0,43 a 6,11] | 26 / 21 / 13 |
| mitad | -2,83 [-7,91 a 1,98] | -7,09 [-11,59 a -3,22] | 7,37 [3,56 a 11,89] | 2,12 [-0,69 a 5,82] | 16 / 32 / 12 |
| duo06pct | -15,16 [-23,09 a -8,12] | -22,55 [-30,27 a -15,75] | 10,48 [6,43 a 15,19] | 2,41 [-0,43 a 6,11] | 27 / 21 / 12 |

La última columna cuenta mezclas por número de errores. Se recalculan las tasas globales en 10.000 remuestreos pareados de los 29 ID principales con semilla 51512163. Los intervalos son descriptivos. La selección usa este mismo dev y el remuestreo no cubre esa selección, el entrenamiento ni la reutilización de secundarios. [Detalle](paired.json)

### Por dificultad

Cada celda contiene WER en %, inserciones/min y número de borrados. Hay diez casos por SIR y veinte por acústica.

| Condición | tono9 | mitad | duo06pct | duo2 |
| --- | ---: | ---: | ---: | ---: |
| -5 dB | 79,8 / 41,6 / 4 | 50,4 / 14,5 / 9 | 86,6 / 50,3 / 6 | 56,3 / 4,8 / 39 |
| 0 dB | 65,8 / 33,2 / 0 | 53,8 / 16,6 / 7 | 73,5 / 37,4 / 0 | 43,6 / 6,2 / 9 |
| 5 dB | 67,6 / 38,0 / 2 | 50,9 / 19,0 / 11 | 75,0 / 44,6 / 7 | 39,8 / 5,7 / 20 |
| 10 dB | 41,8 / 28,0 / 2 | 29,1 / 9,0 / 8 | 31,8 / 21,0 / 1 | 20,9 / 0,0 / 9 |
| 15 dB | 12,3 / 3,6 / 0 | 13,1 / 0,9 / 4 | 11,5 / 2,7 / 3 | 17,7 / 0,9 / 11 |
| 20 dB | 4,9 / 1,0 / 1 | 9,0 / 1,9 / 1 | 4,1 / 0,0 / 1 | 9,0 / 1,0 / 4 |
| Ambas secas | 46,8 / 29,0 / 2 | 35,1 / 18,8 / 8 | 55,6 / 37,7 / 2 | 23,8 / 1,0 / 36 |
| Secundaria en sala | 29,9 / 15,6 / 1 | 18,3 / 1,5 / 7 | 29,9 / 17,1 / 2 | 18,8 / 1,0 / 15 |
| Ambas en sala con ruido | 55,6 / 26,8 / 6 | 47,0 / 10,1 / 25 | 51,3 / 22,1 / 14 | 50,0 / 7,2 / 41 |

### Componentes coherentes durante el solape

| Red | Principal dB | Secundaria dB | Diferencia dB | SI-SDR dB | Después dB | RMS después |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | -0,00 | 0,00 | -0,00 | 7,23 | 0,00 | 0,034099 |
| tono9 | -0,51 | -5,00 | 4,49 | 9,88 | -15,65 | 0,018636 |
| mitad | -1,56 | -9,35 | 7,79 | 10,46 | -52,71 | 0,007463 |
| duo06pct | -0,59 | -5,44 | 4,85 | 10,02 | -19,42 | 0,017813 |
| l300 | -2,22 | -8,91 | 6,69 | 9,68 | -72,24 | 0,000912 |
| l50 | -1,87 | -7,75 | 5,88 | 9,45 | -63,30 | 0,002987 |
| m50x45 | -2,04 | -9,81 | 7,77 | 10,03 | -63,41 | 0,004425 |
| m50x65 | -2,31 | -10,06 | 7,75 | 9,73 | -68,06 | 0,003259 |
| m50x85 | -2,62 | -10,35 | 7,72 | 9,37 | -72,92 | 0,001611 |
| t50x50 | -1,11 | -7,46 | 6,35 | 10,33 | -42,51 | 0,012255 |
| t50x60 | -1,31 | -7,92 | 6,61 | 10,31 | -48,86 | 0,010179 |
| t50x75 | -1,74 | -8,76 | 7,02 | 10,10 | -59,05 | 0,006392 |
| duo2 | -2,94 | -10,65 | 7,71 | 8,95 | -76,85 | 0,000585 |

En los 40 casos sin ruido, se ajustan por mínimos cuadrados las dos fuentes simultáneamente en ventanas activas de 10 ms. Las ganancias coherentes pueden bajar por distorsión. «Después» mide las 60 salidas desde 300 ms tras el fin del archivo principal hasta el fin de la secundaria, sin los 200 ms de vaciado. Puede quedar ruido o reverberación. [Proyecciones](overlap.json)

## Telefonía limpia

| Red | WER % | Errores | D | SI-SDR dB | Nivel dB | Error RMS | Clip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| raw | 1,98 | 14 | 2 | Idéntica | 0,000 | 0,0000000 | 0 |
| tono9 | 1,98 | 14 | 3 | 41,79 | 0,059 | 0,0008725 | 0 |
| mitad | 2,27 | 16 | 2 | 46,58 | 0,037 | 0,0005060 | 0 |
| duo06pct | 1,98 | 14 | 3 | 42,45 | 0,057 | 0,0008150 | 0 |
| l300 | 3,82 | 27 | 4 | 42,33 | -0,031 | 0,0008984 | 0 |
| l50 | 3,54 | 25 | 6 | 41,21 | -0,069 | 0,0010088 | 0 |
| m50x45 | 3,40 | 24 | 4 | 44,67 | -0,007 | 0,0005533 | 0 |
| m50x65 | 2,83 | 20 | 2 | 43,24 | -0,031 | 0,0007297 | 0 |
| m50x85 | 4,53 | 32 | 11 | 41,00 | -0,068 | 0,0011800 | 0 |
| t50x50 | 2,27 | 16 | 3 | 43,31 | -0,001 | 0,0005657 | 0 |
| t50x60 | 2,69 | 19 | 3 | 43,22 | -0,014 | 0,0005929 | 0 |
| t50x75 | 2,83 | 20 | 3 | 42,65 | -0,035 | 0,0007466 | 0 |
| duo2 | 4,39 | 31 | 11 | 38,50 | -0,118 | 0,0019883 | 0 |

60 señales con el mismo pasabanda Butterworth de orden 6 entre 300 y 3400 Hz y el mismo margen de entrada de iter5. Referencia textual de banda ancha. La fidelidad se mide contra la entrada telefónica. No se simularon códec, pérdidas ni llamadas reales.

## Restricciones en ONNX streaming

| Red | Cola RMS | Pausa RMS | Voz dB | Limpia dB | p232 dB | Clip | Pico | Cumple |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Límite | ≤ 0,000011 | ≤ 0,00010 | ≥ −1,3 | ≥ 38 | ≥ 19,9 | 0 | < 1 |  |
| [tono9](tono9.gates.json) | 0,000007067 | 0,000088658 | -1,264419 | 39,4993 | 20,1081 | 0 | 0,991091 | Sí |
| [mitad](mitad.gates.json) | 0,000001127 | 0,000006034 | -1,641481 | 40,4368 | 20,3150 | 0 | 0,986716 | No |
| [duo06pct](duo06pct.gates.json) | 0,000005571 | 0,000067519 | -1,299953 | 39,6620 | 20,1551 | 0 | 0,990574 | Sí |
| [l300](l300.gates.json) | 0,000002646 | 0,000060442 | -1,081903 | 40,8866 | 20,3852 | 0 | 0,982966 | Sí |
| [l50](l50.gates.json) | 0,000003805 | 0,000014366 | -0,703292 | 41,8073 | 20,3464 | 0 | 0,987616 | Sí |
| [m50x45](m50x45.gates.json) | 0,000000875 | 0,000003309 | -1,247209 | 40,2381 | 20,4055 | 0 | 0,982633 | Sí |
| [m50x65](m50x65.gates.json) | 0,000000812 | 0,000002656 | -1,119945 | 39,9838 | 20,4040 | 0 | 0,980649 | Sí |
| [m50x85](m50x85.gates.json) | 0,000000748 | 0,000002185 | -1,026070 | 39,6041 | 20,3759 | 0 | 0,978665 | Sí |
| [t50x50](t50x50.gates.json) | 0,000002110 | 0,000013270 | -0,965353 | 40,0114 | 20,3626 | 0 | 0,983934 | Sí |
| [t50x60](t50x60.gates.json) | 0,000001688 | 0,000008720 | -0,930711 | 40,0197 | 20,3793 | 0 | 0,982482 | Sí |
| [t50x75](t50x75.gates.json) | 0,000001211 | 0,000004812 | -0,905486 | 39,9300 | 20,3835 | 0 | 0,980272 | Sí |
| [duo2](duo2.gates.json) | 0,000000712 | 0,000002014 | -0,977763 | 39,2107 | 20,3338 | 0 | 0,977273 | Sí |

Banco de iter3 con semilla 93161215. Se promedian por archivo el RMS de 100 a 500 ms después del cierre alineado, sin ruido y con ruido continuo, el nivel de salida frente a la entrada en sala hasta el cierre y la SI-SDR de voz limpia. Se usaron 140 respuestas al impulso y 393 pares completos de p232 dev. Clip cuenta muestras de módulo ≥ 1 entre las cuatro señales por sala y p232, 953 en total. Se aplican los límites antes del redondeo. Las medidas de los tres controles se recuperaron por SHA-256 de iter5.

## Exploración de pesos

| Pesos | Sala dB | Limpia dB | Principal dB | Secundaria dB | SI-SDR solape dB | Después dB | Clip parcial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [tono9-sala50-10](tono9-sala50-10.probe.json) | -1,193 | 39,643 | -0,598 | -5,366 | 9,993 | -19,718 | 0 |
| [tono9-sala50-20](tono9-sala50-20.probe.json) | -1,126 | 39,771 | -0,698 | -5,821 | 10,120 | -24,251 | 0 |
| [tono9-sala50-30](tono9-sala50-30.probe.json) | -1,065 | 39,880 | -0,810 | -6,384 | 10,226 | -29,451 | 0 |
| [tono9-sala50-40](tono9-sala50-40.probe.json) | -1,011 | 39,962 | -0,943 | -6,978 | 10,294 | -36,242 | 0 |
| [tono9-sala50-50](tono9-sala50-50.probe.json) | -0,965 | 40,011 | -1,106 | -7,457 | 10,325 | -42,510 | 0 |
| [sala50](sala50.probe.json) | -0,978 | 39,211 | -2,941 | -10,651 | 8,947 | -76,846 | 0 |
| [sala250](sala250.probe.json) | -2,067 | 24,609 | -18,588 | -22,575 | -2,661 | -77,083 | 0 |
| [sala500](sala500.probe.json) | -2,596 | 33,626 | -5,496 | -13,212 | 5,435 | -77,882 | 1 |
| [sala1000](sala1000.probe.json) | -2,699 | 16,951 | -22,291 | -26,072 | -6,168 | -73,282 | 0 |
| [sala1500](sala1500.probe.json) | -3,109 | 29,208 | -13,363 | -19,484 | 0,126 | -73,014 | 0 |
| [sala2000](sala2000.probe.json) | -2,919 | 27,927 | -13,855 | -19,809 | -0,710 | -72,962 | 0 |
| [largo50](largo50.probe.json) | -0,703 | 41,807 | -1,870 | -7,752 | 9,454 | -63,301 | 0 |
| [largo150](largo150.probe.json) | -0,741 | 41,569 | -2,103 | -8,481 | 9,667 | -70,473 | 0 |
| [largo300](largo300.probe.json) | -1,082 | 40,887 | -2,220 | -8,910 | 9,683 | -72,238 | 0 |

Cribado en PyTorch FP32 de 140 salas sin ruido, 140 limpias y 60 mezclas. El sufijo de tono9-sala50 indica el porcentaje de sala50. Las columnas del solape usan los 40 casos sin ruido. No se usan estas aproximaciones para certificar las restricciones.

### Recetas exportadas

| Identificador | Origen o donantes y porcentaje del segundo | ONNX | Pesos |
| --- | ---: | ---: | ---: |
| l300 | largo300 | [ONNX](l300.onnx) | [PTH](l300.pth) |
| l50 | largo50 | [ONNX](l50.onnx) | [PTH](l50.pth) |
| m50x45 | mitad,sala50,45 | [ONNX](m50x45.onnx) | [PTH](m50x45.pth) |
| m50x65 | mitad,sala50,65 | [ONNX](m50x65.onnx) | [PTH](m50x65.pth) |
| m50x85 | mitad,sala50,85 | [ONNX](m50x85.onnx) | [PTH](m50x85.pth) |
| s50 | sala50 | [ONNX](s50.onnx) | [PTH](s50.pth) |
| t50x50 | tono9,sala50,50 | [ONNX](t50x50.onnx) | [PTH](t50x50.pth) |
| t50x60 | tono9,sala50,60 | [ONNX](t50x60.onnx) | [PTH](t50x60.pth) |
| t50x75 | tono9,sala50,75 | [ONNX](t50x75.onnx) | [PTH](t50x75.pth) |

Una sola red Medium de 516147 parámetros y 88576 bytes de estado. A 48 kHz, salto de 320 muestras y retardo compensado de 704 muestras (14,67 ms). Exportador de iter3 con onnxsim y primera DFT en FP64. En 24 comparaciones con PyTorch el error absoluto máximo fue 0,0000277758 y el RMS máximo 0,0000019503. Los límites son 0,001 y 0,00001. Se verificaron silencio exacto durante 48.000 muestras desde estado cero, reinicio idéntico y causalidad con prefijos de 6, 11 y 21 saltos y sufijos modificados a los 8, 31 y 107 saltos. [Paridad](duo2.parity.json) · [Comprobaciones](verified.json)

## Escucha pareada

WAV mono flotante a 48 kHz. Se conservan los índices de iter5 y los percentiles de entrada de iter3. Sin normalización de salida. La referencia en sala es seca y en las mezclas con principal reverberada es RTS-150.

| Caso | Referencia | Entrada | tono9 | mitad | duo06pct | duo2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 00 · -5 dB | [WAV](audio/00-target.wav) | [WAV](audio/00-mix.wav) | [WAV](audio/00-mix-tono9.wav) | [WAV](audio/00-mix-mitad.wav) | [WAV](audio/00-mix-duo06pct.wav) | [WAV](audio/00-mix-duo2.wav) |
| 10 · 0 dB | [WAV](audio/10-target.wav) | [WAV](audio/10-mix.wav) | [WAV](audio/10-mix-tono9.wav) | [WAV](audio/10-mix-mitad.wav) | [WAV](audio/10-mix-duo06pct.wav) | [WAV](audio/10-mix-duo2.wav) |
| 20 · 5 dB | [WAV](audio/20-target.wav) | [WAV](audio/20-mix.wav) | [WAV](audio/20-mix-tono9.wav) | [WAV](audio/20-mix-mitad.wav) | [WAV](audio/20-mix-duo06pct.wav) | [WAV](audio/20-mix-duo2.wav) |
| 33 · 10 dB | [WAV](audio/33-target.wav) | [WAV](audio/33-mix.wav) | [WAV](audio/33-mix-tono9.wav) | [WAV](audio/33-mix-mitad.wav) | [WAV](audio/33-mix-duo06pct.wav) | [WAV](audio/33-mix-duo2.wav) |
| 43 · 15 dB | [WAV](audio/43-target.wav) | [WAV](audio/43-mix.wav) | [WAV](audio/43-mix-tono9.wav) | [WAV](audio/43-mix-mitad.wav) | [WAV](audio/43-mix-duo06pct.wav) | [WAV](audio/43-mix-duo2.wav) |
| 53 · 20 dB | [WAV](audio/53-target.wav) | [WAV](audio/53-mix.wav) | [WAV](audio/53-mix-tono9.wav) | [WAV](audio/53-mix-mitad.wav) | [WAV](audio/53-mix-duo06pct.wav) | [WAV](audio/53-mix-duo2.wav) |
| 00 · teléfono | [WAV](audio/00-ref.wav) | [WAV](audio/00-phone.wav) | [WAV](audio/00-phone-tono9.wav) | [WAV](audio/00-phone-mitad.wav) | [WAV](audio/00-phone-duo06pct.wav) | [WAV](audio/00-phone-duo2.wav) |
| 10 · teléfono | [WAV](audio/10-ref.wav) | [WAV](audio/10-phone.wav) | [WAV](audio/10-phone-tono9.wav) | [WAV](audio/10-phone-mitad.wav) | [WAV](audio/10-phone-duo06pct.wav) | [WAV](audio/10-phone-duo2.wav) |
| 20 · teléfono | [WAV](audio/20-ref.wav) | [WAV](audio/20-phone.wav) | [WAV](audio/20-phone-tono9.wav) | [WAV](audio/20-phone-mitad.wav) | [WAV](audio/20-phone-duo06pct.wav) | [WAV](audio/20-phone-duo2.wav) |
| 33 · teléfono | [WAV](audio/33-ref.wav) | [WAV](audio/33-phone.wav) | [WAV](audio/33-phone-tono9.wav) | [WAV](audio/33-phone-mitad.wav) | [WAV](audio/33-phone-duo06pct.wav) | [WAV](audio/33-phone-duo2.wav) |
| 43 · teléfono | [WAV](audio/43-ref.wav) | [WAV](audio/43-phone.wav) | [WAV](audio/43-phone-tono9.wav) | [WAV](audio/43-phone-mitad.wav) | [WAV](audio/43-phone-duo06pct.wav) | [WAV](audio/43-phone-duo2.wav) |
| 53 · teléfono | [WAV](audio/53-ref.wav) | [WAV](audio/53-phone.wav) | [WAV](audio/53-phone-tono9.wav) | [WAV](audio/53-phone-mitad.wav) | [WAV](audio/53-phone-duo06pct.wav) | [WAV](audio/53-phone-duo2.wav) |
| room-054 | [WAV](audio/room-054-reference.wav) | [WAV](audio/room-054-input.wav) | [WAV](audio/room-054-tono9.wav) | [WAV](audio/room-054-mitad.wav) | [WAV](audio/room-054-duo06pct.wav) | [WAV](audio/room-054-duo2.wav) |
| room-043 | [WAV](audio/room-043-reference.wav) | [WAV](audio/room-043-input.wav) | [WAV](audio/room-043-tono9.wav) | [WAV](audio/room-043-mitad.wav) | [WAV](audio/room-043-duo06pct.wav) | [WAV](audio/room-043-duo2.wav) |
| room-067 | [WAV](audio/room-067-reference.wav) | [WAV](audio/room-067-input.wav) | [WAV](audio/room-067-tono9.wav) | [WAV](audio/room-067-mitad.wav) | [WAV](audio/room-067-duo06pct.wav) | [WAV](audio/room-067-duo2.wav) |
| p232_010 | [WAV](audio/p232_010-reference.wav) | [WAV](audio/p232_010-input.wav) | [WAV](audio/p232_010-tono9.wav) | [WAV](audio/p232_010-mitad.wav) | [WAV](audio/p232_010-duo06pct.wav) | [WAV](audio/p232_010-duo2.wav) |
| p232_022 | [WAV](audio/p232_022-reference.wav) | [WAV](audio/p232_022-input.wav) | [WAV](audio/p232_022-tono9.wav) | [WAV](audio/p232_022-mitad.wav) | [WAV](audio/p232_022-duo06pct.wav) | [WAV](audio/p232_022-duo2.wav) |
| p232_226 | [WAV](audio/p232_226-reference.wav) | [WAV](audio/p232_226-input.wav) | [WAV](audio/p232_226-tono9.wav) | [WAV](audio/p232_226-mitad.wav) | [WAV](audio/p232_226-duo06pct.wav) | [WAV](audio/p232_226-duo2.wav) |

## Recuperación por sala

| Red | Activa dB | Mediana dB | P10 dB | SI-SDR seca dB | Δ voz vs mitad [95 %] | Más cerca de 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tono9 | -1,221 | -1,053 | -2,668 | -6,338 | 0,377 [0,319 a 0,438] | 127 |
| mitad | -1,598 | -1,366 | -3,454 | -6,396 | — | — |
| duo06pct | -1,256 | -1,106 | -2,715 | -6,322 | 0,342 [0,288 a 0,397] | 127 |
| l300 | -1,054 | -0,880 | -2,153 | -6,877 | 0,560 [0,435 a 0,680] | 108 |
| l50 | -0,675 | -0,517 | -1,359 | -7,080 | 0,938 [0,774 a 1,101] | 115 |
| m50x45 | -1,208 | -1,103 | -2,646 | -6,665 | 0,394 [0,319 a 0,473] | 113 |
| m50x65 | -1,084 | -0,992 | -2,296 | -6,761 | 0,522 [0,417 a 0,631] | 108 |
| m50x85 | -0,993 | -0,823 | -2,126 | -6,896 | 0,615 [0,483 a 0,752] | 104 |
| t50x50 | -0,928 | -0,821 | -1,969 | -6,678 | 0,676 [0,572 a 0,784] | 125 |
| t50x60 | -0,895 | -0,780 | -1,876 | -6,694 | 0,711 [0,599 a 0,828] | 122 |
| t50x75 | -0,872 | -0,766 | -1,796 | -6,759 | 0,736 [0,613 a 0,865] | 115 |
| duo2 | -0,947 | -0,771 | -1,959 | -7,037 | 0,664 [0,511 a 0,819] | 102 |

«Activa» limita el cálculo a ventanas de 40 ms con señal directa activa antes del cierre. La mediana y el percentil 10 usan el cambio de nivel hasta el cierre en cada sala. La SI-SDR compara la salida de sala con la referencia seca alineada. La última columna cuenta las salas de 140 donde el nivel se acerca más al de la entrada que con mitad. El intervalo de la diferencia media usa 10.000 remuestreos pareados por sala con semilla 61612163. Estas medidas ayudan a interpretar la media de voz y no sustituyen la escucha. [Detalle](salas.json)

## Qué se entrenó y qué se puede concluir

**Separación de datos.** Se comprobaron las huellas de los manifiestos v2, las rutas y los ID de locutor. Los 272 ID de train y los 38 de validación son disjuntos. También se separan por grupo ruido y RIR. Para gradientes se usó exclusivamente train. p232 se reservó para desarrollo. No se utilizaron Krisp VoiceIsolation-Benchmark ni p257. [Auditoría](splits.json) · [Huellas de entrada](inputs.json) · [Entorno](environment.json)

**Ajuste corto por ejemplo, serie sala.** Se partió de la red Medium de [mitad](mitad.pth), que ya había aprendido aislamiento en iter5. Cada actualización recibió los 16 ejemplos de iter3 de un segundo a 48 kHz y diez nuevos de igual duración. Los primeros son cuatro mezclas de voz en sala con ruido, tres salas sin ruido, siete mezclas secas con ruido, voz limpia y ruido solo. Se mantuvieron el aumento de graves y el ancla seca, usando v9 congelado como en iter3. Los diez nuevos incluyen dos objetivos de identidad telefónica y ocho pares de locutores distintos. Dos pares son secos, uno reverbera solo a la secundaria, otro solo a la principal y cuatro usan dos RIR de entrenamiento sorteadas por separado. Tres pares incluyen ruido adicional, con SNR entre 5 y 25 dB. La proporción con principal en sala pasa de 2/8 a 5/8. El objetivo es su voz seca o RTS-150 tras convolución. La principal se corta con fundido antes de la convolución en cuatro de los ocho pares. Se retrasa la secundaria en todos los pares sin corte y con probabilidad de 0,75 en cada intento con corte. El SIR se fija entre −5 y +20 dB después del filtrado, en actividad simultánea. [Comprobación por índice](check.json)

Se multiplicó por diez el peso de protección del nivel en las ventanas activas de sala sin ruido, de 0,34 a 3,4. Se penaliza el déficit de RMS respecto del 98 % de la entrada en ventanas de 40 ms con fuente directa activa. Para los cinco pares con principal en sala se añadió una penalización cuadrática de peso 0,24 si la proyección de salida sobre el objetivo RTS baja de 0,94. Se conservan las pérdidas espectrales, temporales, de correlación y de energía residual desde 100 ms tras el cierre. También cambiaron el peso de picos, el ancla, el inicio de la secundaria y la inicialización. Este experimento no separa el efecto de cada cambio.

Se realizaron 2.000 actualizaciones con AdamP y precisión mixta, semilla 61612161, estadísticas de normalización congeladas, calentamiento de 50 pasos hasta 3 × 10⁻⁵ y descenso coseno hasta 10⁻⁶. Las dos partes de la pérdida se acumulan sobre 26 ejemplos antes de actualizar. La pérdida de entrenamiento descendió mientras la preservación en archivos largos empeoraba. En el paso 250, en 23 de los 140 archivos limpios se perdían más de 6 dB entre 1,75 y 2 s. Ocurría en 0 con mitad y en 0 en el paso 50. Este diagnóstico es compatible con un sesgo por duración. En el paso 2.000 la SI-SDR limpia fue 27,93 dB y la voz en sala −2,919 dB en el cribado. [Evolución temporal](time.json) · [Configuración](sala.config.json) · [Registro](sala.jsonl)

**Variante larga.** Se reinició el optimizador desde m50x65, con semilla 61612162 y 300 pasos, calentamiento de 20 pasos hasta 8 × 10⁻⁶ y descenso coseno hasta 10⁻⁶. Los 16 anclajes mantienen un segundo. Los ocho pares pasan a tres segundos, con cierres entre 1,35 y 2,60 s y retrasos de la secundaria de 0,25 a 1,20 s cuando se aplican. Los dos ejemplos de identidad duran también tres segundos, uno limpio de banda ancha y otro telefónico. La clave phone del registro agrupa ambos. Se añadió un término de peso 0,16 para los ocho pares que penaliza una proyección inferior a 0,88 sobre el objetivo en ventanas activas de 200 ms, ponderando por energía de referencia. [Control](long-check.json) · [Configuración](largo.config.json) · [Registro](largo.jsonl) · [Generador](scripts/iter6/data.py) · [Entrenamiento](scripts/iter6/train.py)

**Evaluación comparable.** Se regeneraron los 60 casos multi-hablante y las 60 entradas telefónicas de iter5, semilla 51512162, y se exigió igualdad del manifiesto con sus huellas de audio. Las transcripciones de las referencias, el crudo, tono9, mitad y duo06pct se recalcularon y coincidieron byte a byte con iter5. Para cada señal ONNX Runtime en CPU empieza con estado cero y vacía la red al final. Solo se compensa el retardo. Sin limitador ni ganancia posterior.

Se reutiliza sin cambios el [ASR de iter5](scripts/iter5/asr.py). Remuestreo polifásico de 48 a 16 kHz, faster-whisper 1.2.1 con Systran tiny.en en CPU int8_float32 y dos hilos, inglés, haz 5, temperatura cero, sin VAD, marcas temporales ni contexto entre archivos. Se normalizan las palabras manteniendo dígitos y apóstrofos internos. RapidFuzz calcula Levenshtein por archivo. WER suma los errores antes de dividir por el total de palabras. Las referencias las genera el mismo ASR sobre audio seco. Las coincidencias léxicas y las inserciones son indicadores imperfectos de intrusión. El principal entra primero y la secundaria continúa tras él. El modelo no recibe una referencia de identidad. No se demuestra seguimiento del locutor con entradas invertidas ni generalización a llamadas reales. [Casos](dev.json) · [Referencias](refs.asr.json) · [Puntuación](scripts/iter5/score.py)

**Reproducción.** Desde la raíz del repositorio o de la copia incluida, ejecutar `bash scripts/iter6/replay.sh` con el entorno original, los datos y los artefactos previos disponibles. Se crea una carpeta nueva y se repiten entrenamiento, evaluación y tablas. Para repetir la evaluación sin entrenar, usar `ITER6_WEIGHTS=/home/ubuntu/artifacts/iter6 bash scripts/iter6/replay.sh`. Si se parte de un directorio distinto del repositorio se puede apuntar `ASR_CACHE` a la caché de iter5. Si falta, se reconstruye con las versiones y revisión fijadas. La precisión mixta puede producir pequeñas variaciones al reentrenar. El inventario SHA-256 excluye el propio MANIFEST.json y los archivos de sesión iter6.log y final.md.
