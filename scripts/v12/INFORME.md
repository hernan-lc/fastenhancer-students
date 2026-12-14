# FastEnhancer v12 · ¿Es capacidad el techo de Dry?

**Veredicto según el criterio de respuesta solicitado — capacidad.** Large mejora 1,454 dB Dry desde sus pesos públicos. Su cambio supera al de Medium en 1,575 dB y al de Small en 1,406 dB. Los dos intervalos pareados excluyen cero. Este resultado contradice la hipótesis de que los tres tamaños permanecen igual de insensibles al contrato directo.

**La brecha frente a VI sigue abierta.** Large empieza 2,049 dB por debajo de Speech v9 y acaba en −8,599 dB, a 2,256 dB de VI. Su residual MT tardío aumenta. El contraste identifica una respuesta mayor en el brazo Large, pero no permite atribuirla solo al número de parámetros. Los otros dos modelos ya habían sido adaptados, los saltos difieren y Large tiene más margen inicial. Sigue sin resolverse si aumentar capacidad basta para superar el mejor nivel alcanzado. No recomendaría desplegar ni destilar este checkpoint para dereverb. La interpretación definitiva corresponde al coordinador tras validación independiente.

## Respuesta a igual exposición

SI-SDR centrada contra clean_dry, media de las mismas 72 mezclas MT de validación en dB. Mayor es mejor. Cada fila compara el paso 992 con su propio inicio. Mediana y victorias se calculan sobre cambios individuales. Parámetros del grafo desplegado.

| Tamaño | Parámetros | Inicio | Dry inicial | Dry directo | Cambio medio [IC 95 %] | Mediana | Mejoran |
|---|---:|---|---:|---:|---:|---:|---:|
| Small | 207.282 | v5 | −7,553 | −7,505 | +0,048 [−0,096 a +0,209] | +0,075 | 54/72 |
| Medium | 511.754 | Speech v9 | −8,003 | −8,125 | −0,122 [−0,663 a +0,228] | +0,067 | 47/72 |
| Large | 1.132.258 | 00500 público | −10,052 | −8,599 | +1,454 [+0,331 a +2,464] | +0,419 | 49/72 |

Se restaron los cambios dentro de cada archivo antes del bootstrap. La ventaja del cambio de Large sobre Medium es +1,575 [+0,337 a +2,725] y sobre Small +1,406 [+0,284 a +2,425]. Las medianas de esas diferencias son +0,319 y +0,367. En nivel alcanzado, Large queda −0,473 [−1,558 a +0,511] frente a Medium y −1,093 [−2,269 a −0,165] frente a Small. Recupera el 39,2 % de su distancia inicial a VI.

La media de Large varía entre +1,221 y +1,825 al omitir un solo archivo. Recortando siete cambios de cada extremo da +1,267. La media principal conserva todos los archivos, incluidos valid_0002_snr-05 (+17,956 dB) y valid_0013_snr+00 (−24,954 dB). En ambos la proyección sobre el seco es pequeña. metrics/dry.csv y sensitivity.json permiten inspeccionar esta sensibilidad.

Se reutilizaron los dos directos de v11. Large vio los mismos 15.872 recortes de un segundo en idéntico orden, con el mismo Dry85 directo, 85 % teacher y 15 % sala, AdamW y LR máximo 2e−7. El control de v11 comparaba cambiar el target con mantener el viejo. Aquí se mide el efecto del ajuste completo. Sin brazo Large de target viejo no se puede aislar la contribución de la ventana directa. El barrido previo de v10 abarcó apenas 0,032 dB con el inicio Speech v9.

## Dev completo

S, M y L indican Small, Medium y Large. Las filas directas tienen 992 pasos salvo M 1984. Sala y Early usan los mismos 72 MT. p232 y su p5 usan 393 archivos. Los tres errores de borde son RMS medios por archivo, 12 casos por tipo. Mín. es la peor ganancia RMS en limpio en dB y <−6 cuenta voces por debajo de ese nivel. Clip cuenta muestras de módulo ≥1 en los 505 comunes y en los 1.017 del estudiante. VI solo cubre los comunes.

| Modelo | Dry | Sala | Early | p232 | p5 | Ruido | Pausa | Error limpio | Mín. | <−6 | Clip505 | Clip total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S inicio | -7,553 | 4,446 | 4,365 | 19,612 | 10,871 | 0,005524 | 0,001897 | 0,045531 | -9,18 | 5 | 0 | 70 |
| M inicio (v9) | -8,003 | 10,801 | 7,115 | 20,230 | 12,665 | 0,004536 | 0,003244 | 0,020520 | -5,80 | 0 | 0 | 0 |
| L inicio | -10,052 | 1,998 | 1,257 | 20,648 | 13,330 | 0,008205 | 0,004350 | 0,060156 | -24,47 | 7 | 0 | 31 |
| VI | -6,343 | -3,497 | -3,196 | 20,866 | 13,241 | 0,014970 | 0,004927 | 0,087115 | -2,46 | 0 | 331 | 331 |
| S directo | -7,505 | 4,827 | 4,669 | 19,479 | 10,811 | 0,005417 | 0,001776 | 0,044256 | -9,08 | 5 | 0 | 0 |
| M directo | -8,125 | 8,645 | 6,853 | 20,418 | 12,737 | 0,003194 | 0,002301 | 0,032028 | -10,68 | 2 | 0 | 0 |
| L directo | -8,599 | 7,264 | 5,710 | 20,726 | 13,424 | 0,007813 | 0,003471 | 0,047142 | -11,72 | 4 | 0 | 1 |
| M 1984 | -7,994 | 8,285 | 6,883 | 20,340 | 12,703 | 0,003077 | 0,002207 | 0,033258 | -10,59 | 2 | 0 | 0 |

Large mejora Sala en 5,266 dB y su peor limpio pasa de −24,47 a −11,72 dB. Parte de la mejora puede corresponder a recuperar voz. Cuatro limpios siguen por debajo de −6 dB. Hay una muestra de 1,000039 en distill_007700.wav de validación de imitación. Los cuatro silencios dan cero y no hay valores no finitos. No se aplicó limitador ni ganancia fija.

## Residual alrededor de la voz

RMS medio por archivo. Pre cubre 500 ms antes de la voz. Las dos ventanas de borde siguen al corte de 12 pausas. En MT se conservan bloques de 10 ms de seco débil con sala activa tras voz, 15 archivos en la primera ventana y 17 en la segunda. Pueden contener ruido y voz débil.

| Modelo | Pre | Borde 0–100 ms | Borde 100–500 ms | MT 0–100 ms | MT 100–500 ms |
|---|---:|---:|---:|---:|---:|
| S inicio | 0,001876 | 0,001682 | 0,001056 | 0,001969 | 0,000184 |
| M inicio (v9) | 0,003103 | 0,005105 | 0,001255 | 0,013179 | 0,004035 |
| L inicio | 0,005147 | 0,004033 | 0,001654 | 0,002250 | 0,000585 |
| VI | 0,006550 | 0,001706 | 0,000075 | 0,002424 | 0,000247 |
| S directo | 0,001739 | 0,001551 | 0,001033 | 0,002328 | 0,000272 |
| M directo | 0,002549 | 0,002705 | 0,000435 | 0,004277 | 0,001531 |
| L directo | 0,003899 | 0,003861 | 0,001302 | 0,007572 | 0,002229 |
| M 1984 | 0,002361 | 0,002750 | 0,000524 | 0,003773 | 0,001196 |

Desde su inicio, Large reduce el borde tardío en 0,000351 [0,000076 a 0,000766] pero aumenta el MT tardío en 0,001644 [0,000133 a 0,004086]. Deja 17,4 veces el RMS tardío de VI en borde y 9,0 veces en MT. Solo valid_0050_snr+15 aporta el 55 % de la suma de RMS MT tardíos de Large. Aunque mejora a VI en 9/17 archivos, su media es mayor. La mejora de Dry no equivale a una reducción uniforme de reverberación.

En los 179 recortes de entrenamiento auditados en v11, la SI-SDR de Large contra el directo filtrado cambia de −7,665 a −5,244 dB y la pérdida temporal normalizada sin peso sube de 2,401 a 2,584. Una medida es invariante a escala y la otra penaliza el error de onda. El directo conserva la coloración de la RIR. Este diagnóstico interno no interviene en selección.

## Contrastes pareados y segunda época

Primer modelo menos segundo. IC percentiles del 95 % con 5.000 remuestreos de archivos, semilla 481. Las dos primeras columnas favorecen valores positivos y la última negativos. paired.json incluye p5 recalculado, bordes, ventanas y demás métricas. La tabla inicial usa effects.json, con semilla reiniciada para cada efecto, de ahí pequeñas diferencias de Monte Carlo. Una única ejecución por brazo, sin corrección por comparaciones múltiples.

| Contraste | Dry dB | p232 dB | Error limpio |
|---|---:|---:|---:|
| S − v9 | 0,498 [0,058 a 0,962] | -0,751 [-0,863 a -0,639] | 0,0237 [0,0109 a 0,0375] |
| S − VI | -1,162 [-2,615 a 0,357] | -1,387 [-1,539 a -1,243] | -0,0429 [-0,0566 a -0,0302] |
| M − v9 | -0,122 [-0,690 a 0,228] | 0,189 [0,133 a 0,252] | 0,0115 [0,0048 a 0,0199] |
| M − VI | -1,783 [-3,635 a 0,009] | -0,447 [-0,557 a -0,338] | -0,0551 [-0,0713 a -0,0382] |
| L − v9 | -0,595 [-1,584 a 0,190] | 0,497 [0,383 a 0,602] | 0,0266 [0,0121 a 0,0432] |
| L − VI | -2,256 [-3,919 a -0,532] | -0,139 [-0,280 a -0,010] | -0,0400 [-0,0564 a -0,0254] |
| M 1984 − v9 | 0,009 [-0,448 a 0,339] | 0,111 [0,049 a 0,181] | 0,0127 [0,0059 a 0,0210] |
| M 1984 − VI | -1,652 [-3,417 a 0,084] | -0,525 [-0,632 a -0,419] | -0,0539 [-0,0692 a -0,0378] |
| M 1984 − M | 0,131 [-0,075 a 0,354] | -0,078 [-0,089 a -0,066] | 0,0012 [-0,0001 a 0,0026] |

Después de la comparación principal se retomó Medium con los momentos de AdamW del paso 992, sin reiniciar la tasa. Se repitieron los 15.872 recortes hasta completar 31.744 exposiciones. La segunda época suma +0,131 dB Dry con IC que incluye cero y deja el cambio total frente a v9 en +0,009 dB. Reduce el MT tardío en 0,000334 [−0,000028 a +0,000939] y pierde 0,078 dB en p232. Duplicar los pasos con esta receta no reproduce la respuesta de Large. Quedan abiertas otras tasas e inicializaciones.

## Coste y verificación

La T4 agotó memoria con 16 antes de actualizar. Con 12,35 GiB asignados intentó reservar otros 2,70 GiB. Se acumularon dos microlotes de 8 por paso, 1.984 microlotes en total. El pico reservado por PyTorch fue 13,40 GiB. La tabla muestra el máximo asignado y los tiempos de lectura y cómputo sin guardado. Las dos primeras filas proceden de v11 y la última mide solo la segunda época.

| Modelo | Segundos | Ejemplos/s | GiB asignados |
|---|---:|---:|---:|
| small-direct-992 | 225,3 | 70,45 | 2,80 |
| medium-direct-992 | 749,9 | 21,17 | 7,79 |
| large-direct-992 | 1901,8 | 8,35 | 11,55 |
| medium-direct-1984 | 759,6 | 20,89 | 7,80 |

ORT en un hilo del Xeon Platinum 8259CL, CPU 7, un p232 de calentamiento y nueve medidos con vaciado. RTF expresa segundos por segundo. La tabla usa la última ronda común de metrics/timing.json. RSS es el incremento en proceso separado. Los máximos comparan contra PyTorch en 65 archivos.

| Modelo | RTF mediano | p95 | × tiempo real | RSS MiB | Máx. abs. | Máx. RMS |
|---|---:|---:|---:|---:|---:|---:|
| small-direct-992 | 0,1405 | 0,2740 | 7,12 | 12,90 | 0,00033 | 8,3e-06 |
| medium-direct-992 | 0,5073 | 0,6818 | 1,97 | 15,81 | 0,00026 | 8,3e-06 |
| large | 1,6389 | 1,7407 | 0,61 | 19,99 | 0,00032 | 8,5e-06 |
| large-direct-992 | 1,6040 | 1,7119 | 0,62 | 19,99 | 7,1e-05 | 3,4e-06 |
| medium-direct-1984 | 0,4679 | 0,4853 | 2,14 | 15,76 | 0,00022 | 7,3e-06 |

Large directo consume 3,16 veces el tiempo de Medium directo en esa ronda y excede tiempo real en un hilo. La medición individual dio RTF 1,296. La carga de máquina afecta las cifras. El grafo de 4.577.195 bytes usa 190.912 bytes de caché, salto 200 y retardo 824 muestras (17,17 ms), frente a 320/704 en Medium y 512/512 en Small. Ambos Large usan la primera DFT en doble precisión. Medium 1984 pasó en FP32. Los tres pasaron paridad estricta, silencio, reinicio y prefijos causales. Pasaron las 39 pruebas.

## Entrega y escucha

large-direct-992.pth y large-direct-992.onnx son el instrumento entrenado. large.pth y large.onnx corresponden al inicio. medium-direct-1984 incluye la segunda época. En audio/ comparar los prefijos input, dry, vi, large y large-direct-992 en los dos extremos citados y valid_0050_snr+15. Para nivel y liberación usar valid_0024_clean_only y valid_0002_pause_mix. WAV FLOAT sin normalizar. metrics/summary.csv, clean.csv y los ficheros por modelo contienen valores sin redondear. PIPELINE-V12.md documenta la reproducción y MANIFEST.json registra la revisión y los SHA-256. Solo se empleó dev/valid para evaluar.
