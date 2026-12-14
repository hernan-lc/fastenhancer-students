# FastEnhancer · Iteración 2 · Preservación de voz en sala

**Candidato de desarrollo · [sala75.onnx](sala75.onnx) y [sala75.pth](sala75.pth)**

La voz de sala recupera **2,084 dB** frente a mix90. La atenuación media pasa de -2,996 a **-0,912 dB**. En 131 de 140 salas el nivel subió frente a mix90. En las ventanas de habla activa el nivel queda en -0,873 dB. Las tres medias cumplen los umbrales sin redondear y hay 0 muestras de módulo ≥1 en los dos bancos.

En p232 gana 0,102 dB y la cola absoluta baja un 19,2 % frente a mix90. En la mezcla reverberada con ruido, el cambio de SI-SDR frente a la voz seca alineada es de -0,308 dB. El error limpio cambia de 0,0023972 a 0,0032414 RMS. Al dividir la cola de cada caso por su RMS de voz antes de promediar, la razón frente a mix90 es 0,670×. Esta última medida ayuda a separar el cambio de nivel general del cambio en la supresión de cola.


| Métrica | mix90 | sala75 | Criterio | Resultado |
| --- | ---: | ---: | ---: | ---: |
| Voz en sala, dB | -2,996 | -0,912 | ≥ −1,500 | Cumple |
| Cola RMS | 0,000015234 | 0,000012316 | ≤ 0,000022851 | 0,808× |
| p232, SI-SDR medio en dB | 19,937 | 20,039 | ≥ 19,800 | Cumple |

## Cómo se obtuvo el candidato

**La mejor combinación fue el recorrido desde v9 con pérdida de preservación, RTS de 150 ms e interpolación con mix90.** Se mezcló el 75 % del estado final del recorrido con el 25 % de mix90. Se aplicó `torch.lerp` a los tensores flotantes, incluidas las estadísticas de normalización. Los contadores enteros proceden del recorrido. Se ejecuta una sola red Medium, sin limitador ni ganancia fija.

### Elección entre finalistas

- **sala75** queda cerca del ideal de −1 dB y combina la menor cola de los finalistas con 20,039 dB en seco. La voz sin ruido se atenúa más que con VI, que alcanza -0,682 dB en este banco. La cola de sala75 equivale a 0,435× la de VI.
- **sala90** combina 90 % del recorrido con 10 % de v9. Recupera aún más voz, con -0,583 dB. La cola pasa de 0,000012316 a 0,000014592 RMS con una diferencia de solo 0,003 dB en p232.
- **equilibrio** y **voz** proceden del ajuste desde mix90. En equilibrio se usó 70,5 % de ajuste, 23,5 % de mix90 y 6 % de v9. En voz se usó 73,6 % de ajuste, 18,4 % de mix90 y 8 % de v9. Ambos cumplieron los umbrales, pero el entrenamiento completo dejó más margen en cola y en p232.

Los criterios se aplican a las medias. Los dos finalistas del recorrido ganan en p232 frente a mix90. Frente a v9, sala75 cambia -0,190 dB en ese banco. La clasificación corresponde exclusivamente a desarrollo.

## Comparación streaming

Banco [valid.json](valid.json) de 140 RIR de validación v2 con semilla **82161214**. Se volvieron a sortear la voz, el ruido, los cortes y las mezclas sobre el conjunto de salas de validación existente. Cada caso contiene 2 s de voz activa al cierre, un fundido de 5 ms y 600 ms de silencio de fuente. El final se alinea al pico de la RIR. Los SNR van de −5 a 20 dB en pasos de 5. Se procesaron por separado sala, sala con ruido, voz limpia y ruido aislado. Se usó la salida a longitud nativa, compensando el retardo del grafo. VI se ejecutó en modo streaming a 48 kHz.

| Sistema | Cola RMS | Voz dB | Activa dB | Dry dB | ΔDry dB | Sala dB | Error limpio | Ruido | Pausa | Clip | Pico |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| input | 0,005878957 | 0,000 | 0,000 | -11,675 | 0,000 | 4,828 | 0,0000000 | 0,0834514 | 0,0481986 | 0 | 0,980 |
| mix90 | 0,000015234 | -2,996 | -2,937 | -7,446 | 4,229 | 7,663 | 0,0023972 | 0,0015336 | 0,0002386 | 0 | 0,968 |
| v9 | 0,005258159 | -0,811 | -0,803 | -8,570 | 3,106 | 9,410 | 0,0053176 | 0,0049504 | 0,0040141 | 0 | 0,958 |
| vi | 0,000028319 | -0,682 | -0,613 | -6,548 | 5,127 | -3,345 | 0,0049916 | 0,0027292 | 0,0001560 | 434 | 1,548 |
| rts | 0,000202040 | -3,468 | -3,408 | -7,076 | 4,599 | 7,365 | 0,0017033 | 0,0037979 | 0,0006236 | 0 | 0,984 |
| sala75 | 0,000012316 | -0,912 | -0,873 | -7,755 | 3,921 | 8,202 | 0,0032414 | 0,0016662 | 0,0002680 | 0 | 0,958 |
| sala90 | 0,000014592 | -0,583 | -0,556 | -7,916 | 3,759 | 8,348 | 0,0035691 | 0,0017111 | 0,0002934 | 0 | 0,961 |
| equilibrio | 0,000017135 | -1,106 | -1,063 | -7,867 | 3,808 | 9,177 | 0,0026475 | 0,0016063 | 0,0002679 | 0 | 0,962 |
| voz | 0,000019777 | -1,022 | -0,981 | -7,936 | 3,740 | 9,281 | 0,0027211 | 0,0016417 | 0,0002792 | 0 | 0,961 |

- **Voz** mide 20 log₁₀ del cociente RMS salida/entrada en sala sin ruido desde el inicio hasta el final alineado. Es la medida histórica que decide el umbral. **Activa** restringe ese intervalo a ventanas de 40 ms con potencia de la fuente seca alineada superior al máximo por archivo menos 25 dB.
- **Cola** y **Pausa** promedian el RMS por archivo de 100 a 500 ms tras el cierre, sin ruido y con ruido continuo respectivamente.
- **Dry** y **Sala** son SI-SDR de la mezcla procesada frente a la voz seca alineada y la voz de sala. ΔDry resta el resultado de la entrada. Error limpio mide RMS de la diferencia de onda en voz limpia y Ruido mide el RMS de salida en ruido aislado. Clip suma muestras de módulo ≥1 antes de cualquier escritura a PCM. Pico es el máximo absoluto.


| Sistema | Cola AIR | Cola simulada | Cola p95 | Cola/voz | Voz < −3 dB | Nivel limpio dB | SI-SDR limpia dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| input | 0,006912105 | 0,005726525 | 0,015401966 | 0,0660907 | 0 | 0,000 | 149,577 |
| mix90 | 0,000009286 | 0,000016112 | 0,000049236 | 0,0002350 | 73 | -0,157 | 39,297 |
| v9 | 0,006589511 | 0,005061730 | 0,014827551 | 0,0655570 | 10 | -0,393 | 36,583 |
| vi | 0,000005466 | 0,000031691 | 0,000154374 | 0,0004209 | 1 | -0,030 | 28,026 |
| rts | 0,000071484 | 0,000221302 | 0,000492226 | 0,0038106 | 79 | -0,022 | 37,795 |
| sala75 | 0,000012301 | 0,000012318 | 0,000048445 | 0,0001575 | 1 | -0,251 | 39,939 |
| sala90 | 0,000016785 | 0,000014268 | 0,000049096 | 0,0001860 | 0 | -0,282 | 39,542 |
| equilibrio | 0,000009486 | 0,000018264 | 0,000082584 | 0,0002354 | 3 | -0,207 | 40,902 |
| voz | 0,000010213 | 0,000021188 | 0,000102025 | 0,0002779 | 2 | -0,216 | 41,019 |

![Comparación pareada en sala](salas.png)

### Seco ruidoso · p232 dev

| Sistema | Media dB | Mediana | p5 | Δ vs. mix90 | Clip | Pico |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| input | 8,398 | 6,992 | 0,286 | -11,539 | 0 | 0,995 |
| mix90 | 19,937 | 20,859 | 12,602 | 0,000 | 0 | 0,581 |
| v9 | 20,230 | 20,967 | 12,665 | 0,292 | 0 | 0,591 |
| vi | 20,866 | 21,775 | 13,241 | 0,928 | 0 | 0,662 |
| rts | 18,936 | 19,795 | 11,463 | -1,001 | 0 | 0,577 |
| sala75 | 20,039 | 20,844 | 12,516 | 0,102 | 0 | 0,580 |
| sala90 | 20,036 | 20,892 | 12,560 | 0,099 | 0 | 0,582 |
| equilibrio | 19,833 | 20,501 | 12,567 | -0,104 | 0 | 0,583 |
| voz | 19,837 | 20,505 | 12,575 | -0,100 | 0 | 0,583 |

SI-SDR con eliminación de media e igual peso para cada uno de los 393 pares completos. El candidato supera a mix90 en 251 archivos. El IC del 95 % de la diferencia de SI-SDR es de 0,058 a 0,143 dB. En sala, el IC de la recuperación de voz va de 1,849 a 2,357 dB y el del cociente de medias de cola de 0,660 a 0,983×.

Hay 10.000 remuestreos pareados por archivo en p232 y por grupo de sala en el banco reverberado, con 123 grupos y peso por archivo. Las 18 RIR de AIR comparten grupo. Los intervalos son descriptivos, sin ajuste por selección de variantes. Se eligió el modelo en estos mismos bancos de desarrollo. El resultado no establece la generalización a otros hablantes o salas. La recuperación de nivel tampoco demuestra por sí sola una mejora perceptual.

## Pilotos de 200 pasos

Todos parten de mix90 con los mismos ejemplos, LR pico de 2×10⁻⁵, calentamiento de 20 pasos y ancla seca de 0,012. La comparación aquí usa las primeras 32 salas y los primeros 32 archivos de p232. Los umbrales se aplican en la evaluación completa.

| Piloto | Peso | RTS ms | BN congelada | Voz dB | Cola RMS | p232 dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| control | 0,00 | 150 | No | -3,254 | 0,00001975 | 19,358 |
| nivel08 | 0,08 | 150 | No | -1,247 | 0,00001811 | 19,308 |
| nivel24 | 0,24 | 150 | No | -0,681 | 0,00003225 | 19,233 |
| rts280 | 0,00 | 280 | No | -2,201 | 0,00012030 | 19,335 |
| fija08 | 0,08 | 150 | Sí | -1,189 | 0,00002413 | 19,379 |

El control siguió atenuando el habla. Con 0,08 se recuperó nivel con poca cola, pero el seco quedó por debajo del umbral en el banco completo. Congelar las estadísticas de normalización recuperó parte de la pérdida en seco. Con 0,24 subió demasiado la cola. Cambiar a RTS-280 únicamente en las tres salas sin ruido agravó la cola y dejó la voz en −2,20 dB en el seguimiento. Se tomó un peso intermedio de 0,16 y se reforzó el ancla v9 en seco de 0,012 a 0,032.

### Recorridos e interpolaciones

El ajuste de 1.000 pasos parte de mix90, con LR pico de 2×10⁻⁵ y 50 pasos de calentamiento. El recorrido de 10.000 pasos parte de v9, con LR pico de 2×10⁻⁴ y 500 pasos de calentamiento. Ambos descienden por coseno hasta 10⁻⁶ con la misma pérdida corregida. Se comparan recetas completas con distintos presupuestos de pasos. La comparación no aísla el efecto de la inicialización.

El ajuste desde mix90 por sí solo recuperó voz y quedó corto en p232. El recorrido desde v9 cumplió las tres metas antes de interpolar. La interpolación con mix90 mejoró sus medias de cola y p232.

En esta tabla se usa PyTorch FP32 alineado, en las 140 salas sin ruido y los 393 pares completos de p232. Cada sufijo numérico indica el porcentaje del segundo estado en la interpolación correspondiente. El filtro de medias exige simultáneamente voz ≥ −1,5 dB, cola ≤ 1,5× mix90 y p232 ≥ 19,8 dB.

| ID | Estado | Voz dB | Activa dB | Cola RMS | Cola × | p232 dB | Cumple |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | mix90 | -2,996 | -2,937 | 0,000015234 | 1,000 | 19,937 | No |
| 2 | ajuste | -0,803 | -0,768 | 0,000015467 | 1,015 | 19,680 | No |
| 3 | fija08 | -1,270 | -1,223 | 0,000020824 | 1,367 | 19,695 | No |
| 4 | mix90-ajuste-65 | -1,317 | -1,269 | 0,000014239 | 0,935 | 19,803 | Sí |
| 5 | mix90-ajuste-75 | -1,138 | -1,094 | 0,000014386 | 0,944 | 19,772 | No |
| 6 | mix90-ajuste-80 | -1,058 | -1,016 | 0,000014511 | 0,952 | 19,755 | No |
| 7 | mix90-recorrido-75 | -0,912 | -0,873 | 0,000012316 | 0,808 | 20,039 | Sí |
| 8 | nivel08 | -1,336 | -1,287 | 0,000014361 | 0,943 | 19,625 | No |
| 9 | nivel24 | -0,728 | -0,694 | 0,000040826 | 2,680 | 19,484 | No |
| 10 | recorrido | -0,581 | -0,551 | 0,000017174 | 1,127 | 19,973 | Sí |
| 11 | v9-ajuste-80 | -0,759 | -0,730 | 0,000083709 | 5,495 | 19,887 | No |
| 12 | v9-ajuste-85 | -0,773 | -0,742 | 0,000046170 | 3,031 | 19,839 | No |
| 13 | v9-mix90-ajuste-75-94 | -1,106 | -1,063 | 0,000017136 | 1,125 | 19,833 | Sí |
| 14 | v9-mix90-ajuste-80-92 | -1,022 | -0,981 | 0,000019778 | 1,298 | 19,837 | Sí |
| 15 | v9-mix90-ajuste-80-94 | -1,032 | -0,991 | 0,000017581 | 1,154 | 19,817 | Sí |
| 16 | v9-recorrido-90 | -0,583 | -0,556 | 0,000014592 | 0,958 | 20,036 | Sí |

![Frontera de desarrollo](frontera.png)

![Curvas de entrenamiento](curvas.png)

## Receta y trazabilidad

Se usó únicamente train v2 para optimizar. Cada paso contiene 16 fragmentos de 1 s a 48 kHz, con cuatro salas con ruido, tres salas sin ruido, siete voces secas con ruido, una voz limpia y un ruido aislado. Se fuerza el cese entre 500 y 750 ms en una sala ruidosa y dos sin ruido. La semilla de entrenamiento es 73160428. El SNR se sortea entre −5 y 20 dB y el nivel entre −35 y −15 dB. Se conservaron AdamP, precisión mixta y las vistas de memoria de Fase A.

La pérdida base combina errores espectrales de magnitud y complejos, consistencia STFT comprimida y L1 temporal, con pesos 0,30, 0,20, 0,30 y 0,20. En sala se aplica 0,85 de la base frente a RTS-150 y 0,15 del error de magnitud comprimida frente a VI. En los dos cortes sin ruido se penaliza la potencia de los últimos 120 ms con el término logarítmico de peso 0,003. En seco se mantiene la base frente al limpio y los errores normalizados de onda frente al limpio y v9 con coeficientes 0,010 y 0,032.

**Preservación**. Solo intervienen las tres salas sin ruido. En cada ventana activa de 40 ms se calculan las potencias de la voz de sala X y de salida Y. Por ejemplo se suma el cuadrado de la parte positiva de 0,98√(X + 10⁻¹⁰) − √(Y + 10⁻¹⁰) y se divide por la suma activa de X más 10⁻⁸. Los tres cocientes se suman con peso 0,16 y se promedian con el lote de 16. Al usar la fuente seca alineada para la máscara, una cola aislada no activa ese término. El valor 0,98 solo define el objetivo de entrenamiento. [Comprobación de gradientes e identidad de datos](check.json).

Se generaron 70.000 etiquetas VI de entrenamiento en modo streaming, cotejadas por SHA-256 de la entrada en cada lectura. Los pilotos y el ajuste reutilizaron prefijos de esas etiquetas. Los resultados no finitos de VI FP16 se recalcularon en FP32 antes de guardar. Las líneas `fp32` de los registros del profesor identifican esos casos.

| Receta | Pasos | Etiquetas contrastadas | Reintentos AMP | Pico asignado GB |
| --- | ---: | ---: | ---: | ---: |
| control | 200 | 1400 | 0 | 4,60 |
| nivel08 | 200 | 1400 | 0 | 4,60 |
| nivel24 | 200 | 1400 | 0 | 4,60 |
| rts280 | 200 | 1400 | 0 | 4,60 |
| fija08 | 200 | 1400 | 0 | 4,60 |
| ajuste | 1000 | 7000 | 0 | 4,60 |
| recorrido | 10000 | 70000 | 0 | 4,60 |

## Exportación y coste

El grafo streaming tiene 516147 parámetros, salto de 320 muestras, retardo de 704 muestras (14,67 ms) y estado de 88576 bytes. El silencio produjo ceros exactos, el reinicio reprodujo la salida bit a bit y los prefijos de 6, 11 y 21 saltos coincidieron hasta el retardo declarado. La [paridad con PyTorch](sala75.parity.json) cubre las primeras seis salas por cuatro entradas. Error absoluto máximo de 0,000021398 y RMS máximo de 0,0000008650. Límites de 10⁻³ y 10⁻⁵ respectivamente.

RTF de extremo a extremo con ONNX Runtime 1.23.2 en Intel(R) Xeon(R) Platinum 8259CL CPU @ 2.50GHz, un hilo con afinidad a una CPU lógica. Tras un calentamiento se alternó el orden en 32 mezclas de 2,6 s. RTF es tiempo de ejecución dividido por duración. Se midieron dos tandas en la misma CPU lógica. Las referencias, equilibrio y voz se midieron con el entrenamiento en GPU en curso. Tras una interrupción de la tanda conjunta se midieron sala75 y sala90 con la GPU libre. La carga cambia entre tandas, por lo que diferencias pequeñas de tiempo entre ellas no permiten ordenar las redes. Los tiempos son específicos de esta máquina y su carga.

| Grafo | RTF mediano | p95 |
| --- | ---: | ---: |
| mix90 | 0,499 | 0,636 |
| v9 | 0,485 | 0,631 |
| rts | 0,488 | 0,600 |
| equilibrio | 0,491 | 0,572 |
| voz | 0,505 | 0,579 |
| sala75 | 0,400 | 0,408 |
| sala90 | 0,398 | 0,425 |

## Ejemplos y reproducción

WAV mono a 48 kHz en coma flotante sin normalización posterior. Se eligieron por la entrada antes de comparar los modelos. Las tres salas corresponden a los percentiles aproximados 50, 80 y 95 de cola. Los archivos secos corresponden a los percentiles 10, 50 y 90 de SI-SDR de entrada. La referencia de sala es la fuente seca alineada.

| Caso | Entrada | Referencia | mix90 | sala75 | sala90 | VI | v9 | RTS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| room-090 | [WAV](audio/room-090-input.wav) | [WAV](audio/room-090-reference.wav) | [WAV](audio/room-090-mix90.wav) | [WAV](audio/room-090-sala75.wav) | [WAV](audio/room-090-sala90.wav) | [WAV](audio/room-090-vi.wav) | [WAV](audio/room-090-v9.wav) | [WAV](audio/room-090-rts.wav) |
| room-126 | [WAV](audio/room-126-input.wav) | [WAV](audio/room-126-reference.wav) | [WAV](audio/room-126-mix90.wav) | [WAV](audio/room-126-sala75.wav) | [WAV](audio/room-126-sala90.wav) | [WAV](audio/room-126-vi.wav) | [WAV](audio/room-126-v9.wav) | [WAV](audio/room-126-rts.wav) |
| room-005 | [WAV](audio/room-005-input.wav) | [WAV](audio/room-005-reference.wav) | [WAV](audio/room-005-mix90.wav) | [WAV](audio/room-005-sala75.wav) | [WAV](audio/room-005-sala90.wav) | [WAV](audio/room-005-vi.wav) | [WAV](audio/room-005-v9.wav) | [WAV](audio/room-005-rts.wav) |
| p232_010 | [WAV](audio/p232_010-input.wav) | [WAV](audio/p232_010-reference.wav) | [WAV](audio/p232_010-mix90.wav) | [WAV](audio/p232_010-sala75.wav) | [WAV](audio/p232_010-sala90.wav) | [WAV](audio/p232_010-vi.wav) | [WAV](audio/p232_010-v9.wav) | [WAV](audio/p232_010-rts.wav) |
| p232_022 | [WAV](audio/p232_022-input.wav) | [WAV](audio/p232_022-reference.wav) | [WAV](audio/p232_022-mix90.wav) | [WAV](audio/p232_022-sala75.wav) | [WAV](audio/p232_022-sala90.wav) | [WAV](audio/p232_022-vi.wav) | [WAV](audio/p232_022-v9.wav) | [WAV](audio/p232_022-rts.wav) |
| p232_226 | [WAV](audio/p232_226-input.wav) | [WAV](audio/p232_226-reference.wav) | [WAV](audio/p232_226-mix90.wav) | [WAV](audio/p232_226-sala75.wav) | [WAV](audio/p232_226-sala90.wav) | [WAV](audio/p232_226-vi.wav) | [WAV](audio/p232_226-v9.wav) | [WAV](audio/p232_226-rts.wav) |

### Reproducción

Partir de la revisión `c432ae664235cda977b864f9f6e17e35c1be03ae` con los scripts incluidos, o ejecutar desde la copia de fuentes de este directorio. Usar los dos entornos y las dependencias externas identificadas en [inputs.json](inputs.json). El siguiente comando requiere dos rutas nuevas y unos 8 GB temporales. La reproducción secuencial puede tardar más que la ejecución con trabajos solapados. La precisión mixta puede producir pequeñas diferencias entre entrenamientos.

```bash
bash scripts/iter2/replay.sh "$HOME/artifacts/repeticion-voz" /dev/shm/repeticion-voz
```

[Resumen y efectos pareados](summary.json) · [Inventario SHA-256](MANIFEST.json) · [Entrenamiento](scripts/iter2/train.py) · [Verificación](verify.log). Los archivos `*.scores.json`, `*.p232.json`, `*.screen.json`, `*.config.json` y `*.jsonl` conservan las puntuaciones individuales, variantes y trayectorias. El inventario incluye todos los archivos de entrega salvo el propio manifiesto.
