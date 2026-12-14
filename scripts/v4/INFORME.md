# Estudiante v4 · decisión de desarrollo para Devin

## Tiny y Base

**Tiny rf50** conserva la media de p232 dentro de la incertidumbre observada. Frente a v2 gana en 210 de 393 clips. La diferencia media es −0,007 dB con IC 95 % [−0,022, +0,008]. El p5 sube 0,084 [−0,202, +0,172]. Preserve sube 0,250 [+0,136, +0,364] y early 0,190 [+0,089, +0,295]. Baja el error de mezcla en 0,00104 y el error limpio en 0,00194. También baja el residual de ruido un 9,1 % y el de pausa un 17,0 %. Frente a v3 recupera 0,411 dB en p232 y 1,578 en preserve, pero deja más ruido en los 12 clips. La supresión de v3 sigue siendo una opción especializada.

Se toma v2, se suma el 50 % de la diferencia entre v3 y v2 solo en rf y se añade el 6 % de la diferencia entre publicado y v2 en todos los parámetros aprendidos. Se conservan los buffers v2. Si prima la supresión, `tiny-shift-enc75` baja el residual a 0,00481 y las pausas a 0,00197 con 18,293 dB en p232. Se priorizó rf50 por su p232, p5 y preservación.

**Base rf** sustituye únicamente la región rf de v2 por la elegida en v3. La pérdida en p232 es pequeña pero consistente, −0,040 dB [−0,056, −0,026], con 139 victorias en 393 clips y error RMS p232 superior en 0,000055. El p5 cae 0,046 [−0,214, +0,067]. Preserve gana 0,204 [−0,058, +0,474] y early 0,307 [+0,077, +0,544]. Baja el error limpio en 0,00240 y el ruido un 20,0 %. La disminución de 0,000076 del residual en pausas es incierta [−0,000451, +0,000322]. El error sobre el clip entero de pausa aumenta 0,00072. Frente a v3 recupera 0,097 dB en p232 y 0,506 en preserve. No hay superioridad uniforme sobre v2.

`base-rf150` alcanza 0,00458 de ruido, incluso por debajo de v3, pero sacrifica 0,096 dB en p232 [−0,120, −0,074] y 0,134 en p5 frente a v2. Queda como variante de supresión. En la malla uniforme, `base-a2-bn` daba 19,221 dB, pero preserve de 4,385 y más ruido que rf.

## Aprendizajes del ajuste

* La criba de 113 entradas incluye referencias y controles equivalentes. Se llevaron 10 variantes nuevas y 6 referencias a streaming completo. La elección es de ingeniería, tras observar la criba y los datos completos. Se priorizaron p232, p5, preserve y early junto a los errores de bordes. No se usó un índice agregado. Los intervalos no corrigen el sesgo de selección.
* El ajuste corto desde publicado a 128 pasos alcanzó 17,199 y 18,573 dB en la criba frente a 18,360 y 19,280 de v2. Mejoraba el error limpio, pero aumentaba el ruido. Desde v2 con LR menor y máscara, 17,525 y 18,805. Se detuvieron ambas líneas. La adaptación de Tiny anclada a la salida v2 a 32 pasos dio 18,299 y preserve 4,650, sin ventaja de voz sobre rf50.
* Fue posible reconstruir las 961 pausas del índice nuevo. A 128 pasos, imponer cero dentro de la pausa redujo el RMS medio frente a copiar todo el maestro en 0,000036 en Tiny y 0,000021 en Base. Ambos intervalos excluyen cero. El efecto es pequeño y ambas líneas dejan más residual de pausa que v2. En Tiny a 32 pasos el intervalo incluye cero.
* En la criba, recalibrar todo con α = 0 subió el ruido a 0,00963 y 0,00972. Restaurar v2 al 50 % reprodujo exactamente los estados Tiny y Base v3. En Small la interpolación directa al 50 % reprodujo su estado v3. Se comprobó que la recalibración solo cambia buffers.

## Small

**Small cal-enc** conserva todos los parámetros aprendidos de Small v3 y recalibra únicamente las estadísticas del codificador. Frente al publicado gana 0,631 dB en p232 [+0,455, +0,826], 3,873 en preserve y 4,484 en early. Frente a v3 la media p232 mejora 0,120 [+0,057, +0,193] aunque solo gana en 176 de 393 clips. El p5 baja 0,046 [−0,368, +0,040]. La ganancia media se concentra en parte del conjunto. Preserve sube 0,125 [−0,042, +0,294], early 0,151 [+0,003, +0,301] y dry 0,234 [+0,061, +0,495]. Baja el error limpio en 0,00410. A cambio hay 0,00060 más de ruido [+0,00031, +0,00095] y 0,00040 más de residual en pausa [+0,00002, +0,00099]. Para máxima supresión conviene mantener Small v3 como opción.

Recalibrar todas las capas alcanza 19,558 dB pero baja el p5 a 10,644 y casi duplica el residual de pausa de v3. A medio camino entre los buffers directos y los recalibrados, `small-a4-partial50` alcanza 19,624 dB y preserve 4,721, con ruido 0,00633 y pausa 0,00222. Se eligió la recalibración localizada por su mayor p232 y p5 y menores residuales entre las tres variantes.

## Resultados completos en ONNX

Las primeras seis columnas numéricas están en dB. Las tres últimas son RMS. Dry Δ se mide contra la entrada. Imitación incluye 454 maestros activos. Se compararon los mismos 1.017 clips en cada modelo.

| Modelo | p232 | p5 | Preserve | Early | Dry Δ | Imitación | Error limpio | Ruido | Pausa |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny-v2 | 18,358 | 9,018 | 4,650 | 4,142 | 0,967 | 8,201 | 0,05350 | 0,00613 | 0,00282 |
| tiny-v3 | 17,941 | 8,553 | 3,321 | 3,123 | 0,744 | 7,991 | 0,05537 | 0,00290 | 0,00151 |
| tiny-rf50 | 18,352 | 9,102 | 4,900 | 4,331 | 1,032 | 8,148 | 0,05156 | 0,00557 | 0,00234 |
| base-v2 | 19,260 | 10,157 | 4,497 | 4,206 | 1,221 | 9,235 | 0,05363 | 0,00667 | 0,00197 |
| base-v3 | 19,122 | 9,968 | 4,195 | 4,101 | 1,173 | 9,740 | 0,05156 | 0,00470 | 0,00174 |
| base-rf | 19,219 | 10,112 | 4,701 | 4,513 | 1,305 | 9,433 | 0,05123 | 0,00533 | 0,00190 |
| small-pub | 19,020 | 10,645 | 0,435 | -0,215 | -1,700 | 5,761 | 0,05802 | 0,00907 | 0,00312 |
| small-v3 | 19,531 | 10,912 | 4,183 | 4,118 | 1,404 | 9,011 | 0,05049 | 0,00503 | 0,00157 |
| small-cal-enc | 19,651 | 10,866 | 4,309 | 4,269 | 1,638 | 9,219 | 0,04639 | 0,00564 | 0,00196 |

## Despliegue y límites

El banco se ejecutó tras terminar la carga concurrente, con afinidad a CPU 7 de un Xeon Platinum 8259CL y ONNX Runtime secuencial a un hilo. RTF es la mediana de 24 clips p232 tras calentamiento. Paridad es el máximo error absoluto frente a PyTorch CPU en 65 archivos por modelo. El RSS incremental incluye el runtime. Los picos y recuentos de módulo ≥1 corresponden a los 107.845.120 valores de salida por modelo, antes de limitar.

| Modelo | Parámetros desplegados | RTF | × real | RSS MiB | Caché bytes | Paridad | Pico | ≥1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny-rf50 | 28078 | 0,0467 | 21,42 | 10,32 | 7936 | 1,66e-05 | 1,04616 | 193 |
| base-rf | 101078 | 0,0708 | 14,12 | 11,15 | 19648 | 8,11e-05 | 1,01934 | 61 |
| small-cal-enc | 207282 | 0,0983 | 10,17 | 12,03 | 31744 | 5,75e-05 | 1,01903 | 71 |

Los tres conservan el silencio digital y tienen muestras que saturarían al convertir directamente a PCM normalizado. Tiny pasa de 184 a 193 muestras frente a v2, Base de 68 a 61 y Small de 77 a 71 frente a v3. Se verificaron el reinicio de cachés, la igualdad del prefijo antes del salto de vaciado y la ausencia de valores no finitos. Las mediciones de paridad y coste en reposo se limitan a los tres seleccionados.

## Entrega y alcance

`MANIFEST.json` identifica la revisión local, entradas, versiones y huellas de los archivos. Los tres pares PTH y ONNX en la raíz son los candidatos propuestos para Devin. `work/` conserva los intermedios y alternativas. En `metrics/` están las comparaciones completas por archivo, `summary.csv`, `paired.json` y las mediciones CPU. En `screen/metrics/` están las cifras de la criba, que usan otra muestra. `audio/` permite escuchar cinco casos dev/valid con entrada, referencia y nueve salidas ONNX. La receta y las limitaciones estadísticas se detallan en `PIPELINE-V4.md`.

Se verificaron los 15.872 pares de entrenamiento y el inventario de desarrollo. No se generaron datos nuevos ni se usaron conjuntos reservados. Las recomendaciones están condicionadas por la selección sobre desarrollo, el único hablante de p232 y el pequeño número de bordes. La validación independiente y la decisión de adopción quedan a cargo de Devin.
