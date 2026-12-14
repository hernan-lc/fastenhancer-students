# FastEnhancer v11 · Decisión en dev a 48 kHz

**Mantendría Speech v9 como referencia. Ningún brazo cumple el conjunto de objetivos.** La desalineación de v8 era real. Corregirla con la ventana directa no resuelve Dry. En Medium el cambio medio frente al control es −0,103 dB y en Small +0,033 dB. Ambos intervalos incluyen cero. Hay menos residual en tramos reverberantes tardíos, a costa de mayor error limpio. No promovería estos pesos sin validación independiente del coordinador.

La SI-SDR mejora al subir. Interpreto la aspiración como alcanzar al menos −7,6 dB, pues el signo ≤ literal ya lo cumple Speech v9 con −8,003. Small supera esa meta en ambos brazos y ya la superaba antes, pero falla en voz, ruido y limpio. Solo se emplearon dev y valid para comparar. No se realizó evaluación estricta.

## Qué estaba desalineado

En scripts/v8/data.py, sala se calcula como mezcla menos ruido ya escalado. El otro canal es literalmente samples[j]["clean"], previo a la convolución y a la ganancia. Reproduje ambas pistas con igualdad exacta en las 6.090 mezclas nuevas de voz y ruido o pausa. En esas filas los percentiles 5, 50 y 95 de la ganancia fueron 0,211, 0,776 y 1,723. En 3.066 hubo reverberación. La escala afecta al error de onda entrenado, aunque la SI-SDR es invariante a la escala.

Para cada RIR h tomé el primer máximo absoluto p y conservé desde p−96 hasta p+96 inclusive dentro de sus límites, ±2 ms a 48 kHz. Es una aproximación al directo que puede incluir reflexiones muy tempranas. Convolucioné la voz completa con esa respuesta, sin adelantarla, multipliqué por la misma ganancia final de la mezcla y después recorté el segundo usado por el modelo. Sin sala se aplica solo la escala. Recuperé además las 2.807 mezclas antiguas reverberantes de voz y ruido para el término espectral, verificando tanto mezcla como target_orig a menos de 1e−6. Las 2.839 antiguas sin sala ya tenían voz escalada. Se guardaron 8.897 recortes mono FLOAT. Los casos de identidad y cero conservan su contrato.

Medí las 179 mezclas nuevas reverberantes de los primeros 512 índices del bloque nuevo. Para verificar fase y nivel resté de la sala la convolución FFT de la voz con todos los coeficientes descartados, a la misma escala. Contra ese directo aislado el máximo error fue 3,59e−7 y la correlación mínima a cero superó 0,999999999999. La comprobación usa la misma RIR conocida y otra implementación de convolución. No identifica el primer arribo acústico por separado.

| Señales en orden | Retardo mediano del máximo absoluto, muestras | Mediana de correlación a cero | Picos a ±2 muestras de cero |
|---|---:|---:|---:|
| Seco v8 y sala | 97 | −0,033 | 0/179 |
| Directo y sala | 0 | 0,518 | 132/179 |
| Seco v8 y mezcla | 97 | −0,029 | 0/179 |
| Directo y mezcla | 0 | 0,472 | 131/179 |
| Sala y mezcla | 0 | 0,989 | 179/179 |
| Seco v8 y directo aislado | 96 | −0,052 | 0/179 |
| Directo y directo aislado | 0 | 1,000 | 179/179 |

El retardo esperado respecto de la fuente es el pico de la RIR, mediana 96 muestras. Entre dos componentes que ya llevan ese retardo se espera cero. Frente a la sala completa, 98/179 picos cayeron exactamente en cero tras corregir. Las reflexiones y la autocorrelación de la voz pueden desplazar el máximo global. No se realineó ningún archivo de evaluación.

## Diseño del contraste

Se reinició Medium desde Speech v9 y Small desde Small v5 para cada brazo. Cada uno vio las mismas 15.872 filas una vez, 992 lotes de 16 recortes de un segundo, AdamW y LR máximo 2e−7. Se comparó el último paso. «Viejo» ejecuta Dry85. «Directo» cambia únicamente el objetivo seco de onda en las mezclas nuevas y el espectral donde corresponde en ambos orígenes. Se conserva la mezcla 85 % teacher y 15 % sala y el resto de la pérdida de v10. No se separan los efectos de ganancia, filtrado y fase. La repetición del control Medium quedó a 0,00025 dB del Dry85 de v10. La comparación de tamaños incluye diferencias de preentrenamiento, salto y retardo. Los cambios dentro de cada tamaño permiten evaluar respuesta con menos confusión que los niveles absolutos.

## Calidad dev

M es Medium y S es Small. SI-SDR centrada media en dB por archivo, sin buscar retardo. Dry, sala y Early usan 72 mezclas, p232 usa 393 archivos. Ruido, pausa y limpio son RMS por archivo en los bordes. La columna <−6 cuenta los limpios con ganancia RMS menor que −6 dB entre 12. Clip cuenta muestras con |y| ≥ 1 en los 1.017 archivos del estudiante o los 505 comunes de VI.

| Modelo | Dry | Sala | Early | p232 | p5 | Ruido | Pausa | Error limpio | Mín. limpio dB | <−6 | Clip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Small v5 | -7,553 | 4,446 | 4,365 | 19,612 | 10,871 | 0,005524 | 0,001897 | 0,045531 | -9,18 | 5 | 70 |
| Blend9 v7 | -8,229 | 7,050 | 6,149 | 20,554 | 12,808 | 0,005895 | 0,003422 | 0,046449 | -16,25 | 4 | 0 |
| Spec128 v8 | -8,120 | 9,567 | 7,205 | 20,445 | 12,733 | 0,006780 | 0,003896 | 0,032180 | -10,12 | 2 | 0 |
| Balanced v8 | -8,154 | 8,376 | 6,799 | 20,468 | 12,765 | 0,005845 | 0,003399 | 0,039644 | -14,75 | 2 | 0 |
| Speech v9 | -8,003 | 10,801 | 7,115 | 20,230 | 12,665 | 0,004536 | 0,003244 | 0,020520 | -5,80 | 0 | 0 |
| VI | -6,343 | -3,497 | -3,196 | 20,866 | 13,241 | 0,014970 | 0,004927 | 0,087115 | -2,46 | 0 | 331 |
| T50 DFT64 v10 | -7,991 | 11,129 | 7,261 | 20,206 | 12,658 | 0,005171 | 0,003051 | 0,017909 | -3,40 | 0 | 0 |
| M viejo | -8,022 | 9,220 | 6,979 | 20,407 | 12,723 | 0,003304 | 0,002389 | 0,029987 | -9,03 | 2 | 0 |
| M directo | -8,125 | 8,645 | 6,853 | 20,418 | 12,737 | 0,003194 | 0,002301 | 0,032028 | -10,68 | 2 | 0 |
| S directo | -7,505 | 4,827 | 4,669 | 19,479 | 10,811 | 0,005417 | 0,001776 | 0,044256 | -9,08 | 5 | 0 |
| S viejo | -7,538 | 5,277 | 4,986 | 19,459 | 10,836 | 0,005523 | 0,001770 | 0,041910 | -8,45 | 5 | 0 |

M directo pasa p232, ruido y pausa. Pierde dos voces limpias por debajo de −6 dB y excede 0,021 de error. S directo pierde cinco y su ruido supera 0,0050. La reducción de residual se debe leer junto con esa supresión de voz.

## Bootstrap pareado

Diferencia del primer modelo menos el segundo, con IC percentil del 95 % entre corchetes. Se remuestrean archivos con reemplazo 5.000 veces, semilla 481. Los intervalos describen este dev y una semilla de entrenamiento. No cuantifican variación entre entrenamientos ni corrigen por comparaciones múltiples. Los detalles de cada métrica están en metrics/paired.json y controls.json.

| Contraste | Dry dB | p232 dB | Error limpio |
|---|---:|---:|---:|
| M viejo − Speech v9 | -0,019 [-0,258 a 0,153] | 0,177 [0,126 a 0,237] | 0,0095 [0,0035 a 0,0172] |
| M viejo − VI | -1,680 [-3,326 a 0,007] | -0,459 [-0,570 a -0,349] | -0,0571 [-0,0734 a -0,0401] |
| M directo − Speech v9 | -0,122 [-0,690 a 0,228] | 0,189 [0,133 a 0,252] | 0,0115 [0,0048 a 0,0199] |
| M directo − VI | -1,783 [-3,635 a 0,009] | -0,447 [-0,557 a -0,338] | -0,0551 [-0,0713 a -0,0382] |
| S directo − Speech v9 | 0,498 [0,058 a 0,962] | -0,751 [-0,863 a -0,639] | 0,0237 [0,0109 a 0,0375] |
| S directo − VI | -1,162 [-2,615 a 0,357] | -1,387 [-1,539 a -1,243] | -0,0429 [-0,0566 a -0,0302] |
| S viejo − Speech v9 | 0,465 [0,068 a 0,890] | -0,770 [-0,886 a -0,657] | 0,0214 [0,0089 a 0,0349] |
| S viejo − VI | -1,195 [-2,663 a 0,345] | -1,406 [-1,568 a -1,258] | -0,0452 [-0,0590 a -0,0325] |
| M directo − M viejo | -0,103 [-0,428 a 0,095] | 0,011 [0,006 a 0,017] | 0,0020 [0,0010 a 0,0031] |
| S directo − S viejo | 0,033 [-0,025 a 0,094] | 0,019 [0,003 a 0,040] | 0,0023 [0,0016 a 0,0033] |
| M directo − S directo | -0,620 [-1,351 a -0,059] | 0,940 [0,849 a 1,040] | -0,0122 [-0,0245 a -0,0015] |
| M viejo − S viejo | -0,484 [-0,931 a -0,061] | 0,948 [0,853 a 1,059] | -0,0119 [-0,0248 a -0,0011] |
| S directo − Small v5 | 0,048 [-0,097 a 0,199] | -0,133 [-0,190 a -0,092] | -0,0013 [-0,0023 a -0,0003] |
| S viejo − Small v5 | 0,015 [-0,133 a 0,186] | -0,153 [-0,229 a -0,098] | -0,0036 [-0,0054 a -0,0019] |

Medium gana en 56/72 frente al control y la mediana del cambio es +0,016 dB. En valid_0022_snr+00.wav pasa de −29,917 a −40,179 dB. La salida sigue teniendo RMS 0,0466, pero la proyección sobre clean_dry es muy pequeña. Conservo el caso en la media. Sin él, como sensibilidad descriptiva, el cambio medio sería +0,040 dB. Small gana en 43/72 con mediana +0,012. El error limpio sube en 9/12 y 12/12 respectivamente.

## Capacidad y ajuste

Con el mismo contrato directo, Medium queda 0,620 dB por debajo de Small en Dry, aunque lo supera en p232 y preserva mejor los limpios. Desde sus propios inicios cambian −0,122 y +0,048 dB. La diferencia de cambios es −0,170 [−0,743 a +0,225]. Al restar el efecto de cambiar los targets en Small del mismo efecto en Medium se obtiene −0,136 [−0,485 a +0,074] dB. Véase effects.json, que aplica la misma serie de remuestreos a cada contraste por separado.

En los 179 recortes reverberantes auditados, la pérdida temporal contra directo antes del peso 0,5 cae de 2,560 a 2,515 en Medium y de 2,291 a 2,233 en Small. La SI-SDR contra ese directo cambia de −4,516 a −4,470 y de −3,841 a −3,756 dB. Es un diagnóstico dentro del entrenamiento. El directo filtrado por la RIR y la voz clean_dry del benchmark son referencias distintas.

**Inferencia.** Queda descartada la corrección como solución suficiente bajo Dry85. El IC del contraste Medium excluye la mejora de unos +0,42 dB requerida desde el control. Small no responde peor al cambio de objetivo. Estos datos favorecen investigar la correspondencia del objetivo con dev, el compromiso con la imitación y la optimización antes de escalar parámetros. Sigue abierta una limitación temporal compartida. Dos arquitecturas con inicios distintos y una sola tasa no identifican un techo estructural. Una prueba útil sería comparar contra una referencia directa y otra sin coloración en las mismas mezclas de validación con RIR conocida, manteniendo las salvaguardas de voz.

## Colas y ventanas

RMS medio por archivo. Bordes usa 12 pausas, 500 ms anteriores, 0–100 y 100–500 ms tras el corte. MT usa bloques de 10 ms con potencia seca <1e−7 y de sala >1e−6, a 1–10 o 11–50 bloques del último seco activo (>1e−4). Hay 15 y 17 archivos elegibles. Puede haber ruido o voz débil. Las dos columnas de potencia son cocientes frente a VI de la media de los RMS al cuadrado por archivo en la ventana tardía. No equivalen al cociente de RMS medios.

| Modelo | Pre | Borde 0–100 | Borde 100–500 | MT 0–100 | MT 100–500 | Pot. borde ×VI | Pot. MT ×VI |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small v5 | 0,001876 | 0,001682 | 0,001056 | 0,001969 | 0,000184 | 340,01 | 0,80 |
| Speech v9 | 0,003103 | 0,005105 | 0,001255 | 0,013179 | 0,004035 | 605,73 | 522,96 |
| VI | 0,006550 | 0,001706 | 0,000075 | 0,002424 | 0,000247 | 1,00 | 1,00 |
| T50 DFT64 v10 | 0,002948 | 0,004804 | 0,001125 | 0,013284 | 0,004081 | 510,15 | 549,32 |
| M viejo | 0,002623 | 0,002975 | 0,000496 | 0,005430 | 0,002382 | 53,51 | 217,32 |
| M directo | 0,002549 | 0,002705 | 0,000435 | 0,004277 | 0,001531 | 35,13 | 85,83 |
| S directo | 0,001739 | 0,001551 | 0,001033 | 0,002328 | 0,000272 | 356,54 | 1,27 |
| S viejo | 0,001790 | 0,001599 | 0,000959 | 0,002591 | 0,000302 | 322,34 | 1,55 |

Frente al control Medium, el RMS MT tardío cae un 35,7 %, Δ −0,000851 [−0,00170 a −0,00015]. La potencia baja un 60,5 %. En el borde tardío el RMS baja un 12,3 %, Δ −0,000061 [−0,00020 a +0,00001]. Frente a VI quedan 6,20× y 5,83× el RMS respectivamente. Los cocientes de potencia son mayores porque algunos archivos concentran el residual y VI tiene un denominador muy bajo. Small directo se acerca a VI en MT y sigue en 13,83× su RMS en el borde tardío. No hay un cierre uniforme de la brecha.

## Coste y entrega

T4, tiempo acumulado de pasos con lectura sin guardado, memoria máxima asignada por PyTorch. ORT en un hilo de CPU 7, mediana y p95 sobre nueve p232 tras uno de calentamiento. RTF mide segundos por segundo y ×TR es su inversa mediana. El solapamiento con otras tareas puede afectar los tiempos.

| Modelo | s entrenamiento | Ejemplos por s | GiB GPU | MiB RSS extra | RTF | p95 | ×TR | Máx. abs. | Máx. RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M viejo | 802,2 | 19,8 | 7,79 | 16,08 | 0,2823 | 0,2851 | 3,54 | 0.000189 | 7.36e-06 |
| M directo | 749,9 | 21,2 | 7,79 | 15,81 | 0,2834 | 0,2843 | 3,53 | 0.000257 | 8.3e-06 |
| S directo | 225,3 | 70,5 | 2,80 | 12,90 | 0,0955 | 0,0968 | 10,47 | 0.00033 | 8.28e-06 |
| S viejo | 218,1 | 72,8 | 2,80 | 12,91 | 0,0918 | 0,0933 | 10,89 | 0.000332 | 8.31e-06 |

Medium despliega 511.754 parámetros, 88.576 bytes de caché, salto 320 y retardo 704 muestras. Small despliega 207.282, 31.744 bytes, salto 512 y retardo 512. M directo cuesta 3,09× el tiempo de Small v5 (RTF 0,0917) y 1,04× el de Speech v9 (0,2728). Cumple un tope de coste de 3,6× respecto a Small. Si se exige velocidad mínima 3,6× en un hilo queda por debajo. VI midió RTF 8,24 en CPU FP32 en v10. Su calidad corresponde al streaming GPU heredado.

Las cuatro exportaciones FP32 pasan los 65 archivos de paridad, silencio, reinicio y prefijos causales. Ninguna necesitó -fft64. No se usa limitador ni ganancia fija. Cero no finitos y cero clipping en los cuatro brazos. Pasaron 37 tests. Los pares .pth y .onnx se llaman medium-direct-992, small-direct-992 y sus controles medium-dry85-992 y small-dry85-992.

En audio/ comparar los prefijos input, ref, dry cuando existe, vi, medium-context-head-128 y los brazos sobre valid_0022_snr+00.wav (caída Dry), valid_0050_snr+15.wav (residual MT), valid_0024_clean_only.wav (atenuación), valid_0002_pause_mix.wav y p232_001.wav. WAV FLOAT sin normalización. PIPELINE-V11.md documenta reproducción, hashes de entrada y métricas. MANIFEST.json identifica el commit y los archivos.
