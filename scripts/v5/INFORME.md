# FastEnhancer v5 · propuesta de desarrollo para Devin

Propongo tres candidatos para validación independiente. Tiny intercambia una pequeña fracción de p232 y p5 por menos ruido. Base recupera parte de ambos indicadores y limpia las pausas, aunque pierde en dry. En Small la evidencia más sólida está en preserve, early y voz limpia. La mejora de sus bordes sigue siendo incierta.

## Selección y límites

* **Tiny · tiny-half-enc**. Punto medio de tiny-rf50 y tiny-shift-enc, conservando los buffers de v2. Frente a v4 baja el RMS de ruido un 4,8 % en media con mejora en los 12 archivos y el de pausas un 7,2 % con mejora en 10 de 12. Pierde 0,025 dB de p232 y 0,039 de p5. Frente a v2 queda a −0,032 y +0,045 dB, con early +0,212. Todavía deja un 83 % más de residual de ruido que v3, a cambio de +0,385 dB de p232 y +0,510 de p5. La mezcla con shift-enc75 baja más el ruido (5,172 milésimas) pero empeora preserve y early respecto de v4. La transferencia del 10 % del decodificador desde v3 apenas limpia las pausas.
* **Base · base-comp**. Ajuste de 16 pasos de RF desde v4 con ancla de voz 75 % v4 y 25 % v2, seguido de restauración del 20 % del último bloque hacia v2. La diferencia de p232 frente a v2 pasa de −0,040 a −0,028 dB y la de p5 de −0,046 a −0,030. Frente a v4 conserva prácticamente el residual de ruido y baja el de pausas un 10 %. Preserve cambia menos de 0,003 dB. El coste en early es 0,043 dB y en dry 0,082, lo que consume casi toda la ventaja dry sobre v2. Mantendría base-rf si dry pesa más que p232 y pausas.
* **Small · small-front-dec**. Conserva los parámetros v3, restaura sus estadísticas en la última etapa del codificador y extrapola las del decodificador desde v4 en sentido opuesto a partial50. Frente a v4 mejora preserve y early en 60 y 59 de 72 archivos y reduce el error de voz limpia en 12 de 12. Cede 0,033 dB en p232 y 0,008 en dry. Solo 7 de 12 casos mejoran en cada borde, con reducciones medias de 2,3 % y 3,1 %. Frente a v3 mantiene +0,086 dB de p232, +0,255 de early y +0,226 de dry, pero p5 cae 0,040 dB y deja 9,4 % más ruido y 21,2 % más residual en pausas. **small-cal-nodec** eleva early a 4,797 dB, pero pierde 0,154 dB de p5 y deja 26 % y 38 % más residual frente a v4. Se descarta.

## Lecciones de la criba

32 estados incluidos los tres controles. La criba usa todos los archivos de p232 y multiobjetivo para preservar la comparación del percentil bajo y de los objetivos de voz. Solo se reduce la imitación. Se llevaron a streaming las tres propuestas y el contraste Small solicitado, además de las dos referencias publicadas pendientes.

En Base las escalas RF 0,5 y 0,75 recuperan respectivamente 0,031 y 0,019 dB de p232 pero aumentan el ruido un 13,8 % y un 7,1 %. A 1,25 el déficit frente a v2 llega a 0,065 dB. Restaurar la mitad del primer bloque mejora el ruido, pero pierde 0,238 dB en early. Restaurar la mitad del último gana 0,165 dB en early a costa de un 11 % más de ruido. El ajuste anclado solo a v2 desde escala 0,75 dio early 4,198 y 4,136 a 16 y 32 pasos, así que se detuvo. El ancla mixta desde v4 redujo esa pérdida y la compensación del último bloque recuperó otros 0,073 dB.

Con 10 % de estadísticas BN nuevas por región, la muestra estratificada mejora p232 frente a la uniforme en enc, pero empeora las pausas. En RF ambas elevan el residual. En dec ninguna sostiene la supresión de v4. Las entradas exactas y el control del tamaño de lote se detallan en PIPELINE-V5.md.

| Base · criba | p232 | early | ruido ×1000 | pausa ×1000 |
|---|---:|---:|---:|---:|
| v4 | 19,2195 | 4,513 | 5,333 | 1,898 |
| enc uniforme | 19,2191 | 4,509 | 5,354 | 1,901 |
| enc estratificada | 19,2275 | 4,501 | 5,389 | 1,957 |
| RF uniforme | 19,2256 | 4,524 | 5,464 | 1,956 |
| RF estratificada | 19,2173 | 4,528 | 5,605 | 2,015 |
| dec uniforme | 19,2241 | 4,519 | 5,389 | 1,920 |
| dec estratificada | 19,2258 | 4,523 | 5,415 | 1,924 |

## Streaming ONNX en 1.017 archivos por modelo

Las seis primeras métricas son SI-SDR en dB. Las tres últimas son RMS ×1000, menor es mejor. Voz limpia mide el error y pausa mide solo el tramo de referencia cero. El resumen de imitación usa 454 referencias por encima del umbral.

| Modelo | p232 | p5 | Preserve | Early | Dry | Imitación | Ruido | Pausa | Voz limpia |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny-pub | 16,9993 | 8,5861 | 3,4823 | 2,3618 | -10,2243 | 5,8760 | 17,739 | 5,536 | 52,273 |
| tiny-v2 | 18,3583 | 9,0176 | 4,6500 | 4,1415 | -8,2213 | 8,2008 | 6,129 | 2,819 | 53,505 |
| tiny-v3 | 17,9409 | 8,5534 | 3,3215 | 3,1228 | -8,4438 | 7,9908 | 2,905 | 1,510 | 55,373 |
| tiny-rf50 | 18,3517 | 9,1017 | 4,8997 | 4,3314 | -8,1555 | 8,1478 | 5,573 | 2,339 | 51,562 |
| tiny-half-enc | 18,3263 | 9,0631 | 4,9040 | 4,3539 | -8,1322 | 8,2107 | 5,306 | 2,170 | 51,011 |
| base-pub | 18,6098 | 10,0366 | 2,7800 | 1,9085 | -9,9085 | 5,8220 | 11,611 | 3,624 | 52,927 |
| base-v2 | 19,2598 | 10,1574 | 4,4972 | 4,2058 | -7,9665 | 9,2354 | 6,666 | 1,974 | 53,625 |
| base-v3 | 19,1224 | 9,9681 | 4,1952 | 4,1012 | -8,0150 | 9,7400 | 4,697 | 1,742 | 51,562 |
| base-rf | 19,2195 | 10,1117 | 4,7011 | 4,5125 | -7,8833 | 9,4325 | 5,333 | 1,898 | 51,229 |
| base-comp | 19,2322 | 10,1276 | 4,6983 | 4,4693 | -7,9649 | 9,4172 | 5,318 | 1,704 | 51,687 |
| small-pub | 19,0204 | 10,6451 | 0,4354 | -0,2152 | -10,8874 | 5,7615 | 9,069 | 3,116 | 58,017 |
| small-v3 | 19,5314 | 10,9117 | 4,1835 | 4,1183 | -7,7841 | 9,0113 | 5,034 | 1,569 | 50,488 |
| small-cal-enc | 19,6509 | 10,8662 | 4,3089 | 4,2691 | -7,5497 | 9,2188 | 5,637 | 1,964 | 46,387 |
| small-cal-nodec | 19,6577 | 10,7119 | 4,9861 | 4,7968 | -7,2445 | 9,3875 | 7,099 | 2,700 | 45,279 |
| small-front-dec | 19,6177 | 10,8713 | 4,4568 | 4,3737 | -7,5582 | 9,1679 | 5,508 | 1,902 | 45,513 |

## Diferencias pareadas frente a v4

Candidato menos v4 con IC del 95 % por bootstrap de 5.000 remuestreos. Las tres últimas filas usan RMS ×1000 y favorecen diferencias negativas. Las demás están en dB.

| Métrica | Tiny | Base | Small |
|---|---:|---:|---:|
| p232 | -0,0254 [-0,0303 a -0,0206] | +0,0127 [+0,0076 a +0,0187] | -0,0333 [-0,0519 a -0,0176] |
| p5 | -0,0386 [-0,2021 a -0,0022] | +0,0159 [-0,0017 a +0,0285] | +0,0051 [-0,0357 a +0,0417] |
| Preserve | +0,0042 [-0,0452 a +0,0517] | -0,0028 [-0,0676 a +0,0647] | +0,1479 [+0,1016 a +0,1940] |
| Early | +0,0225 [-0,0213 a +0,0670] | -0,0432 [-0,1037 a +0,0128] | +0,1046 [+0,0646 a +0,1474] |
| Dry | +0,0233 [-0,0180 a +0,0662] | -0,0816 [-0,1623 a -0,0155] | -0,0084 [-0,0480 a +0,0313] |
| Imitación | +0,0629 [+0,0028 a +0,1485] | -0,0153 [-0,0612 a +0,0325] | -0,0510 [-0,0894 a -0,0074] |
| Ruido | -0,2661 [-0,4358 a -0,1172] | -0,0152 [-0,2792 a +0,2570] | -0,1288 [-0,3549 a -0,0003] |
| Pausa | -0,1692 [-0,3353 a -0,0374] | -0,1944 [-0,3849 a -0,0414] | -0,0618 [-0,2229 a +0,0485] |
| Voz limpia | -0,5512 [-0,9445 a -0,1536] | +0,4578 [-0,0697 a +0,9980] | -0,8740 [-1,4172 a -0,5114] |

El p5 de Base sube en la estimación puntual y su intervalo incluye cero. La pérdida de dry merece atención. En Small, el intervalo de pausa incluye cero. El de ruido apenas lo excluye en streaming y lo incluye en la criba. Al ampliar imitación cambia la secuencia de remuestreos posterior en stats.py, así que conviene tratar este borde como incierto. La voz limpia mejora en Tiny y Small. Las comparaciones con v2, v3 y los publicados están en metrics/paired.json. Los intervalos describen estos archivos después de la selección. No acreditan equivalencia perceptiva ni generalización a otros hablantes.

## Despliegue

Medición secuencial en Xeon Platinum 8259CL, CPU 7, un hilo. RSS incremental en MiB, caché y ONNX en bytes. El pico y el recuento de muestras con módulo ≥1 corresponden a los 107.845.120 valores de salida por candidato.

| Modelo | Parámetros | ONNX | Caché | RTF | × tiempo real | RSS | Máx. error | Pico | ≥1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny-half-enc | 28078 | 145200 | 7936 | 0,0465 | 21,52 | 10,32 | 1,74e-05 | 1,04670 | 193 |
| base-comp | 101078 | 440602 | 19648 | 0,0712 | 14,04 | 11,19 | 9,55e-05 | 1,01942 | 63 |
| small-front-dec | 207282 | 866956 | 31744 | 0,0981 | 10,20 | 12,03 | 8,03e-05 | 1,01819 | 70 |
| small-cal-nodec | 207282 | 866956 | 31744 | 0,0996 | 10,04 | 12,04 | 4,4e-05 | 1,01788 | 76 |

Los cuatro modelos pasaron el verificador ONNX, reinicio, prefijos causales, finitud, silencio digital y paridad en 65 archivos. Base roza el umbral de 1e−4 en valid_0028_noise_only.wav, con error RMS de 2,21e−6 en ese archivo. El número de muestras que podrían saturar al convertir a PCM pasa de 193 a 193 en Tiny, 61 a 63 en Base y 71 a 70 en Small. Los WAV de ejemplo conservan los valores flotantes.

No cambian parámetros desplegados, operadores, tamaños ONNX ni cachés frente a v4. Los RTF anteriores fueron 0,0467, 0,0708 y 0,0983. Base midió aproximadamente un 0,6 % más de tiempo en esta corrida. Una medición por versión no separa ese margen de la variación del sistema.

## Entrega y trazabilidad

Los tres pares .pth y .onnx de la raíz son propuestas para Devin. work conserva las alternativas. metrics incluye JSONL por archivo, summary.csv, paired.json, checks.json y medidas CPU. screen/metrics separa los resultados GPU. audio contiene cinco ejemplos alineados con entrada, referencia y los tres tamaños de v4 y v5. Las referencias enlazadas requieren conservar student-v4. MANIFEST.json fija revisión, versiones y SHA-256. El lanzador, los scripts y PIPELINE-V5.md documentan la reproducción.

Se verificaron los hashes de los pares empleados y del inventario de desarrollo. Pasaron los 12 tests del repositorio y las comprobaciones de regiones, estadísticas y exportación. La selección se limita a desarrollo. La validación independiente y la decisión de adopción corresponden a Devin.
