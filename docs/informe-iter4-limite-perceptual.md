# Iteración 4 · ¿Cuánto SIG se gana al dejar más cola?

[ONNX final](final.onnx) · [Pesos](final.pth) · [Frente en CSV](front.csv) · [Mediciones y decisiones](summary.json) · [SHA-256](MANIFEST.json)

**Ninguno de los 31 modelos evaluados iguala a Voice Isolator (VI) en las cuatro medias de DNSMOS y cumple las siete restricciones.** Pasan las restricciones 8 modelos. Se seleccionó **t02g** por la media simple más alta de las cuatro medidas entre los que pasan. La comparación con VI exige superar o igualar cada medida por separado. Todos los cálculos de selección usan las medias sin redondear.

| Modelo | Cola × 10⁶ | Pausa × 10⁶ | SIG sala | OVRL sala | SIG mezcla | OVRL mezcla | Cumple |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vi | 22,299 | 218,518 | 3,2400 | 2,9904 | 3,1111 | 2,8926 | Ref. |
| tono9 | 7,067 | 88,658 | 2,9499 | 2,6032 | 2,7452 | 2,4804 | Sí |
| t02g | 7,861 | 99,666 | 2,9559 | 2,6079 | 2,7514 | 2,4872 | Sí |
| t10 | 14,302 | 152,284 | 2,9860 | 2,6327 | 2,7740 | 2,5110 | No |
| t50 | 177,160 | 607,695 | 3,0896 | 2,7297 | 2,8462 | 2,5859 | No |
| t70 | 251,645 | 784,979 | 3,1024 | 2,7438 | 2,8482 | 2,5812 | No |
| t85 | 284,656 | 754,341 | 3,0999 | 2,7471 | 2,8491 | 2,5788 | No |
| rts | 298,190 | 677,158 | 3,0928 | 2,7404 | 2,8276 | 2,5556 | No |

### Diferencias del candidato

| Medida | Δ frente a tono9 | IC 95 % pareado | Brecha inicial cerrada | Δ frente a VI |
| --- | ---: | ---: | ---: | ---: |
| SIG sala | +0,00590 | +0,0007 a +0,0123 | 2,03 % | −0,2842 |
| OVRL sala | +0,00472 | −0,0002 a +0,0107 | 1,22 % | −0,3825 |
| SIG mezcla | +0,00620 | +0,0008 a +0,0125 | 1,69 % | −0,3598 |
| OVRL mezcla | +0,00684 | +0,0014 a +0,0126 | 1,66 % | −0,4054 |

Entre los que cumplen, la selección favorece el promedio de las cuatro puntuaciones. Para comparar, tl10 conserva más margen en pausa y voz que t02g y obtiene 2,4892 de OVRL en mezcla. El máximo en SIG de sala entre los admisibles es 2,9559 y en mezcla es 2,7514. Los resultados por señal permiten evaluar otras prioridades.

**Margen de despliegue en desarrollo.** La pausa queda un 0,33 % por debajo del máximo. La voz conserva 0,0101 dB de margen y el pico es 0,9978668. Los resultados dependen del banco. Las diferencias pequeñas de DNSMOS requieren una prueba de escucha antes de atribuirles importancia perceptual.

| Medida | Límite | Candidato | tono9 |
| --- | ---: | ---: | ---: |
| SI-SDR seca en mezcla, dB | ≥ −6,9 | −6,78753 | −6,78155 |
| Pausa RMS | ≤ 0,00010 | 0,0000996660 | 0,0000886583 |
| Cola RMS | ≤ 0,000011 | 0,0000078610 | 0,0000070667 |
| Voz en sala, dB | ≥ −1,3 | −1,28990 | −1,26442 |
| SI-SDR limpia, dB | ≥ 38 | 39,54391 | 39,49928 |
| SI-SDR p232, dB | ≥ 19,9 | 20,10112 | 20,10813 |
| Muestras recortadas | = 0 | 0 | 0 |

## Qué limita el resultado

![SIG por cola en la sala y en la mezcla, con detalle de la zona admisible](frente.png)

**Primero fallan el nivel de voz y las pausas.** Sobre la recta tono9 → RTS, añadir el 1 % de RTS ya deja la voz en −1,308 dB. Al 2 % sigue fallando solo la voz. El 5 % lleva la pausa a 0,00011671 y todavía cumple en cola. Al 10 % la cola supera el límite. El ajuste de nivel de t02g recupera la voz del 2 % sin añadir operaciones. El margen que deja en la pausa es muy pequeño.

**El rendimiento marginal cae.** Por cada 0,000001 RMS adicional de cola, del inicio al 2 % se ganan +0,008203 de SIG en sala y +0,008493 en mezcla. Del 20 % al 35 % las pendientes son +0,000609 y +0,000464. Del 70 % al 85 % pasan a −0,000074 y +0,000025. El tramo final hasta RTS puro pierde SIG en ambas condiciones. Las tablas del apéndice dan todos los tramos y las envolventes de Pareto.

**Relajar incluso todas las restricciones deja una brecha.** Se permite elegir un modelo distinto para maximizar cada columna en la siguiente tabla. Esto favorece a FastEnhancer. Aun así, cada máximo individual se queda por debajo de VI.

| Medida | Mejor modelo libre | Máximo | VI | Δ máximo − VI | Cota superior 95 % de Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| SIG sala | t70 | 3,1024 | 3,2400 | −0,1376 | −0,0175 |
| OVRL sala | t85 | 2,7471 | 2,9904 | −0,2433 | −0,1232 |
| SIG mezcla | t85 | 2,8491 | 3,1111 | −0,2620 | −0,1419 |
| OVRL mezcla | t50 | 2,5859 | 2,8926 | −0,3068 | −0,1866 |

Las [cotas simultáneas](bootstrap.json) son aproximadas. En cada uno de 10.000 remuestreos por grupo de sala, se toma el máximo de la diferencia observada menos la remuestreada entre los 124 contrastes modelo–VI. Se suma el percentil 95 de ese máximo (0,12015) a las diferencias observadas. Se trata el conjunto ensayado como fijo. El procedimiento describe el banco usado para elegir modelos y no cubre nuevas búsquedas ni la variación entre entrenamientos.

## ¿Es la cola la causa?

**Intervención sobre la señal ya procesada.** Al silenciar la salida desde los 100 ms posteriores al cierre, el cambio de SIG de t02g es +0,00708 en sala y +0,00089 en mezcla. En RTS es −0,03061 y −0,00703. Con el mismo corte en ambos sistemas, VI conserva una ventaja de 0,2725 y 0,3531. Los intervalos del cambio de SIG al cortar a +100 ms incluyen cero en ambas condiciones. Cortar justo al cierre cambia SIG en −0,06809 y −0,06796. El diagnóstico usa el cierre conocido y queda fuera del despliegue. No permite aislar el efecto que la supresión pueda tener durante el habla o en los primeros 100 ms.

**Ablación emparejada.** Se hicieron dos ajustes de 1.200 pasos desde tono9 con la misma semilla, ejemplos, inicialización y optimizador. Libre suprime el término explícito de energía tardía sin ruido. Control conserva el peso 0,003. La pérdida de pausa con ruido se mantiene en ambos. Estos son los efectos de retirar ese término en el último paso.

| Medida | Libre menos control | IC 95 % pareado |
| --- | ---: | ---: |
| Cola × 10⁶ | +2,19848 | +1,7391 a +2,7949 |
| SIG sala | +0,00742 | +0,0018 a +0,0132 |
| OVRL sala | +0,00314 | −0,0032 a +0,0093 |
| SIG mezcla | +0,00265 | −0,0054 a +0,0100 |
| OVRL mezcla | −0,00031 | −0,0083 a +0,0063 |

**Evolución con más pasos.** Con los mismos lotes, libre1200 termina con 1,42 veces la cola de control1200. Entre los pasos 600 y 1.200 la variación de SIG en sala es −0,0041 sin penalización y −0,0054 con ella. En mezcla las variaciones son −0,0041 y −0,0021. Estos cambios son pequeños frente a las diferencias con VI. La pausa y la fidelidad en limpio siguen fuera de los umbrales al final de ambos recorridos.

| Modelo | Cola × 10⁶ | Pausa × 10⁶ | SIG sala | OVRL sala | SIG mezcla | OVRL mezcla | Cumple |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| control600 | 6,614 | 512,432 | 2,9188 | 2,6293 | 2,7471 | 2,5089 | No |
| control900 | 4,967 | 195,563 | 2,9110 | 2,6228 | 2,7330 | 2,4985 | No |
| control1200 | 5,291 | 331,333 | 2,9135 | 2,6262 | 2,7449 | 2,5056 | No |
| libre600 | 10,689 | 539,882 | 2,9250 | 2,6330 | 2,7517 | 2,5097 | No |
| libre900 | 7,203 | 214,512 | 2,9174 | 2,6227 | 2,7350 | 2,4971 | No |
| libre1200 | 7,490 | 345,939 | 2,9209 | 2,6294 | 2,7476 | 2,5052 | No |

![Trayectorias de los dos ajustes](ajuste.png)

**Alcance del veredicto.** Hay un límite empírico claro en las interpolaciones ensayadas. El nivel de voz, la pausa y después la cola restringen la proporción de RTS, y al continuar el recorrido la mejora perceptual se agota. Los puntos a 600, 900 y 1.200 pasos permiten contrastar la hipótesis de falta de pasos en estas recetas. Ninguna trayectoria alcanza a VI. Aumentar la cola mediante el cambio de pesos y eliminarla directamente de la salida son intervenciones distintas. La evidencia no establece que exista una ley universal SIG↔cola ni excluye que otro objetivo o un entrenamiento distinto mejore el frente. Sería excesivo atribuir toda la brecha a la supresión del tramo tardío.

## Recetas y controles

- Los estados de partida son fase60, voz8, tono9 y RTS de Fase A. Los porcentajes son **adicionales** sobre el estado de partida. tono9 ya incorpora un 9 % de RTS y una calibración. tNN va de tono9 a RTS, fNN de fase60 a RTS y v04 de voz8 a RTS. tv50 es el punto medio de tono9 y voz8.
- Se aplica `torch.lerp` a todos los tensores flotantes y se toman los contadores enteros del segundo estado. t02g parte de t02 y multiplica la escala y sesgo de la convolución final por 10 elevado a (0,3 × 0,06 / 20), compensando la expansión de magnitud. Así se recuperan 0,06 dB. No hay mezcla de salidas, limitador ni ganancia posterior.
- bn10 interpola solo medias y varianzas acumuladas hacia RTS al 10 %. net10 interpola los demás flotantes al 10 % y conserva las estadísticas de tono9. tl10 mezcla el 10 % de libre1200 con tono9 y fc20 el 20 % de control1200 con fase60. [Recetas](scripts/iter4/points.py).

| Modelo | Cola × 10⁶ | Pausa × 10⁶ | SIG sala | OVRL sala | SIG mezcla | OVRL mezcla | Cumple |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tono9 | 7,067 | 88,658 | 2,9499 | 2,6032 | 2,7452 | 2,4804 | Sí |
| bn10 | 9,316 | 114,125 | 2,9566 | 2,6129 | 2,7445 | 2,4868 | No |
| net10 | 15,949 | 146,662 | 2,9740 | 2,6197 | 2,7712 | 2,5068 | No |
| t10 | 14,302 | 152,284 | 2,9860 | 2,6327 | 2,7740 | 2,5110 | No |
| tl10 | 6,696 | 96,048 | 2,9483 | 2,6092 | 2,7497 | 2,4892 | Sí |
| fc20 | 4,736 | 79,362 | 2,9144 | 2,5930 | 2,7229 | 2,4706 | Sí |

Separar estadísticas y parámetros tampoco resuelve el compromiso. Con solo las estadísticas de RTS al 10 %, SIG en mezcla queda casi igual que en tono9 y fallan voz y pausa. Con solo los demás tensores al 10 %, SIG en mezcla sube a 2,7712 pero fallan voz, pausa y cola. En el ajuste combinado t10 se repiten esos tres incumplimientos.

- Ambos ajustes usaron exclusivamente train v2, semilla 93161230, AdamP con AMP, estadísticas de normalización congeladas, 60 pasos de calentamiento y descenso coseno desde 0,000021 hasta 0,000001. Se verificó la disjunción por grupo de voz, ruido y respuestas al impulso. El lote de 16 fragmentos de 1 s a 48 kHz conserva cuatro mezclas reverberadas, tres salas sin ruido, siete mezclas secas, un limpio y un ruido aislado. Hay dos cortes forzados en cada condición de sala. Se conserva el aumento con graves de iter3.
- Para los siete segmentos reverberados por paso, VI streaming generó 8.400 referencias de entrenamiento reutilizadas y verificadas por SHA-256 de entrada en ambos recorridos. Se comparan magnitudes comprimidas en los 171 primeros bins de la STFT de 1.024 puntos durante voz activa y sus cambios a tres saltos. El déficit de magnitud pesa 1,5 veces el exceso en ese término. Se conservan pérdidas frente a RTS-150 y la fuente seca, protección de nivel, picos, anclaje seco y magnitud asimétrica. DNSMOS solo se usó para evaluación y selección. [Pérdidas](scripts/iter4/train.py) · [Control](control.config.json) · [Libre](libre.config.json) · [Registros de control](control.jsonl) · [Registros de libre](libre.jsonl).

## Protocolo y exportación

Se regeneraron las [140 salas](valid.json) con semilla 93161215 y los [393 pares p232](p232.json). Los manifiestos y el [subconjunto de 48](dns-bank.json) con semilla 93161225 coinciden byte a byte con iter3. Se eligieron ocho casos por SNR entre −5 y 20 dB en pasos de 5 dB. Cada archivo pesa igual. La fuente dura dos segundos con fundido de 5 ms y se añaden 600 ms de silencio de fuente. La referencia seca y el cierre se alinean con el pico absoluto de la respuesta. Se mide SI-SDR centrada por archivo sin buscar retardos. Voz es la razón de niveles hasta el cierre en sala sin ruido. Pausa y cola promedian los RMS de 100 a 500 ms después del cierre con ruido continuo y sin él, respectivamente.

Cada modelo Medium procesa por separado sala, mezcla, limpia y ruido aislado, más p232 completo. ONNX Runtime en CPU reinicia y vacía el estado por señal, compensa el retardo y conserva la longitud. Se usan los [evaluadores originales](scripts/iter3/bank.py) y [DNSMOS P.835](scripts/iter3/dns.py) sin personalizar. Se remuestrea de 48 a 16 kHz con filtro polifásico y se repiten los 2,6 s hasta 10,4 s para una ventana válida de 9,01 s. Son predicciones en clips repetidos de desarrollo, sin validación subjetiva independiente.

Se reutilizaron resultados completos con huellas verificadas de entrada, VI streaming, fase60 y voz8 de iter3. Se reprodujeron exactamente las mediciones de tono9 y el DNSMOS de RTS. Las predicciones preliminares PyTorch de los ocho estados entrenados se conservan aparte y no intervienen en las tablas. Los archivos `*.scores.json`, `*.p232.json` y `*.stream.dns.json` contienen las observaciones por señal. 

**Streaming verificado.** Una sola red Medium de 516147 parámetros y 88576 bytes de estado. Salto 320 y retardo 704 muestras, 14,67 ms a 48 kHz. Se cotejó el grafo reexportado con el evaluado. Una comprobación redundante se interrumpió tras la exportación. Como tanto los pesos como el ONNX final coinciden byte a byte por SHA-256 con el par evaluado, se conservan los resultados de paridad de ese mismo par. En 24 controles frente a PyTorch, error absoluto máximo 0,0000339746 y RMS máximo 0,0000025108, por debajo de 0,001 y 0,00001. Se comprobaron silencio exacto durante 48.000 muestras desde reposo, reinicio reproducible y causalidad por prefijos de 6, 11 y 21 saltos e inversiones del sufijo desde los saltos 8, 31 y 107. El candidato tiene cero muestras con módulo ≥ 1 en las 953 señales evaluadas. [Paridad](final.parity.json) · [Verificación](verify.json).

**Recuperación.** Tras el primer reinicio se validaron 31 grafos y 20 evaluaciones completas, incluidas entrada y VI. Se conservaron ambos entrenamientos terminados y las mediciones completas. Se retomaron las 13 evaluaciones ONNX pendientes y el diagnóstico de corte. [Inventario al reanudar](resume.json).

Tras el segundo reinicio se verificaron 31 evaluaciones completas contando entrada y VI. De tl10 se conservaron las 140 salas y 315 pares p232. Se procesaron los 78 pares restantes y fc20. Los resultados del diagnóstico de corte se recuperaron de la caché por señal. [Inventario del segundo reinicio](resume2.json).

Para reproducir desde la raíz de las fuentes incluidas, usar `bash scripts/iter4/replay.sh` con los entornos y dependencias de [inputs.json](inputs.json) y [environment.json](environment.json). El diagnóstico necesita la caché VI de iter3 indicada por `VI_CACHE`. La reproducción usa carpetas nuevas. AMP puede introducir pequeñas diferencias. El inventario cubre la entrega salvo el manifiesto y los registros externos del lanzador que enumera el propio inventario.

## Resultados completos

Las dos tablas usan el mismo orden. Los nombres de la primera enlazan a los pesos y al grafo. Q es la media simple de las cuatro puntuaciones. Los límites se comprueban antes del redondeo. VI solo sirve de referencia.

### DNSMOS P.835

| Sistema | SIG sala | OVRL sala | SIG mezcla | OVRL mezcla | Q | Iguala o supera a VI en las cuatro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VI | 3,24001 | 2,99045 | 3,11111 | 2,89263 | 3,05855 | — |
| [fase60](fase60.pth) · [ONNX](fase60.onnx) | 2,91396 | 2,57333 | 2,69515 | 2,43908 | 2,65538 | No |
| [voz8](voz8.pth) · [ONNX](voz8.onnx) | 2,94467 | 2,59549 | 2,74498 | 2,48007 | 2,69130 | No |
| [tv50](tv50.pth) · [ONNX](tv50.onnx) | 2,94718 | 2,59868 | 2,74418 | 2,47997 | 2,69250 | No |
| [tono9](tono9.pth) · [ONNX](tono9.onnx) | 2,94995 | 2,60323 | 2,74516 | 2,48040 | 2,69468 | No |
| [t01](t01.pth) · [ONNX](t01.onnx) | 2,95203 | 2,60429 | 2,74794 | 2,48319 | 2,69686 | No |
| [t02](t02.pth) · [ONNX](t02.onnx) | 2,95602 | 2,60783 | 2,75145 | 2,48693 | 2,70056 | No |
| [t05](t05.pth) · [ONNX](t05.onnx) | 2,96508 | 2,61531 | 2,76134 | 2,49694 | 2,70967 | No |
| [t10](t10.pth) · [ONNX](t10.onnx) | 2,98604 | 2,63269 | 2,77397 | 2,51099 | 2,72592 | No |
| [t20](t20.pth) · [ONNX](t20.onnx) | 3,02368 | 2,66556 | 2,80656 | 2,54824 | 2,76101 | No |
| [t35](t35.pth) · [ONNX](t35.onnx) | 3,06268 | 2,70254 | 2,83623 | 2,57788 | 2,79483 | No |
| [t50](t50.pth) · [ONNX](t50.onnx) | 3,08958 | 2,72972 | 2,84624 | 2,58586 | 2,81285 | No |
| [t70](t70.pth) · [ONNX](t70.onnx) | 3,10239 | 2,74376 | 2,84824 | 2,58115 | 2,81889 | No |
| [t85](t85.pth) · [ONNX](t85.onnx) | 3,09994 | 2,74714 | 2,84907 | 2,57882 | 2,81874 | No |
| [rts](rts.pth) · [ONNX](rts.onnx) | 3,09275 | 2,74040 | 2,82761 | 2,55558 | 2,80409 | No |
| [f05](f05.pth) · [ONNX](f05.onnx) | 2,93021 | 2,58275 | 2,72855 | 2,46591 | 2,67685 | No |
| [f12](f12.pth) · [ONNX](f12.onnx) | 2,95798 | 2,60576 | 2,76184 | 2,49427 | 2,70496 | No |
| [f25](f25.pth) · [ONNX](f25.onnx) | 3,01556 | 2,65579 | 2,79502 | 2,53524 | 2,75041 | No |
| [v04](v04.pth) · [ONNX](v04.onnx) | 2,95668 | 2,60521 | 2,76107 | 2,49389 | 2,70422 | No |
| [libre300](libre300.pth) · [ONNX](libre300.onnx) | 2,88325 | 2,60507 | 2,62213 | 2,41052 | 2,63024 | No |
| [libre600](libre600.pth) · [ONNX](libre600.onnx) | 2,92502 | 2,63305 | 2,75167 | 2,50968 | 2,70486 | No |
| [libre900](libre900.pth) · [ONNX](libre900.onnx) | 2,91743 | 2,62268 | 2,73495 | 2,49711 | 2,69304 | No |
| [libre1200](libre1200.pth) · [ONNX](libre1200.onnx) | 2,92089 | 2,62937 | 2,74760 | 2,50524 | 2,70078 | No |
| [control300](control300.pth) · [ONNX](control300.onnx) | 2,88294 | 2,60598 | 2,62361 | 2,41114 | 2,63092 | No |
| [control600](control600.pth) · [ONNX](control600.onnx) | 2,91884 | 2,62925 | 2,74709 | 2,50889 | 2,70102 | No |
| [control900](control900.pth) · [ONNX](control900.onnx) | 2,91098 | 2,62277 | 2,73296 | 2,49846 | 2,69129 | No |
| [control1200](control1200.pth) · [ONNX](control1200.onnx) | 2,91348 | 2,62623 | 2,74495 | 2,50556 | 2,69755 | No |
| [bn10](bn10.pth) · [ONNX](bn10.onnx) | 2,95660 | 2,61293 | 2,74455 | 2,48680 | 2,70022 | No |
| [net10](net10.pth) · [ONNX](net10.onnx) | 2,97397 | 2,61970 | 2,77120 | 2,50684 | 2,71793 | No |
| [t02g](t02g.pth) · [ONNX](t02g.onnx) | 2,95585 | 2,60795 | 2,75136 | 2,48724 | 2,70060 | No |
| [tl10](tl10.pth) · [ONNX](tl10.onnx) | 2,94828 | 2,60919 | 2,74970 | 2,48919 | 2,69909 | No |
| [fc20](fc20.pth) · [ONNX](fc20.onnx) | 2,91445 | 2,59303 | 2,72294 | 2,47062 | 2,67526 | No |


### Objetivas

Pausa y cola expresadas en millonésimas RMS. Seca, voz, limpia y p232 en dB. Clip cuenta muestras con módulo ≥ 1 en las 953 salidas, antes de guardar audio.

| Sistema | Seca | Pausa | Cola | Voz | Limpia | p232 | Pico | Clip | Fuera de límite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vi | −6,8249 | 218,518 | 22,299 | −0,9489 | 26,7053 | 20,8655 | 1,231701 | 263 | pausa, cola, clip, limpia |
| fase60 | −6,8069 | 56,898 | 5,206 | −1,0004 | 39,3665 | 20,0305 | 0,977208 | 0 | Cumple |
| voz8 | −6,8144 | 92,298 | 7,245 | −1,2266 | 39,6139 | 20,0235 | 0,987778 | 0 | Cumple |
| tv50 | −6,7974 | 90,453 | 7,147 | −1,2452 | 39,5600 | 20,0670 | 0,989438 | 0 | Cumple |
| tono9 | −6,7815 | 88,658 | 7,067 | −1,2644 | 39,4993 | 20,1081 | 0,991091 | 0 | Cumple |
| t01 | −6,7844 | 93,679 | 7,417 | −1,3076 | 39,5221 | 20,1048 | 0,991046 | 0 | voz |
| t02 | −6,7875 | 98,980 | 7,807 | −1,3499 | 39,5439 | 20,1011 | 0,990998 | 0 | voz |
| t05 | −6,7982 | 116,711 | 9,310 | −1,4710 | 39,6038 | 20,0884 | 0,990871 | 0 | pausa, voz |
| t10 | −6,8183 | 152,284 | 14,302 | −1,6500 | 39,6859 | 20,0615 | 0,990705 | 0 | pausa, cola, voz |
| t20 | −6,8467 | 246,728 | 41,063 | −1,9122 | 39,7832 | 19,9861 | 0,990339 | 0 | pausa, cola, voz |
| t35 | −6,8396 | 427,214 | 105,060 | −2,1345 | 39,7885 | 19,8203 | 0,990954 | 0 | pausa, cola, voz, p232 |
| t50 | −6,7981 | 607,695 | 177,160 | −2,3311 | 39,6287 | 19,6055 | 0,991334 | 0 | pausa, cola, voz, p232 |
| t70 | −6,7134 | 784,979 | 251,645 | −2,7131 | 39,0694 | 19,3083 | 0,989917 | 0 | pausa, cola, voz, p232 |
| t85 | −6,6410 | 754,341 | 284,656 | −3,0861 | 38,3564 | 19,1107 | 0,987308 | 0 | pausa, cola, voz, p232 |
| rts | −6,5811 | 677,158 | 298,190 | −3,5000 | 37,2807 | 18,9363 | 0,983455 | 0 | pausa, cola, voz, limpia, p232 |
| f05 | −6,8080 | 76,424 | 6,192 | −1,2468 | 39,5311 | 20,0287 | 0,969191 | 0 | Cumple |
| f12 | −6,8270 | 113,932 | 8,948 | −1,5605 | 39,7072 | 20,0117 | 0,970522 | 0 | pausa, voz |
| f25 | −6,8712 | 232,133 | 34,784 | −1,9826 | 39,8879 | 19,9344 | 0,972995 | 0 | pausa, cola, voz |
| v04 | −6,8259 | 113,834 | 8,920 | −1,3937 | 39,7004 | 20,0129 | 0,987770 | 0 | pausa, voz |
| libre300 | −6,7667 | 311,441 | 28,682 | −1,2505 | 33,2755 | 19,6428 | 1,007256 | 1 | pausa, cola, clip, limpia, p232 |
| libre600 | −6,7711 | 539,882 | 10,689 | −1,1121 | 35,5903 | 20,1906 | 0,989167 | 0 | pausa, limpia |
| libre900 | −6,8704 | 214,512 | 7,203 | −0,8441 | 36,4549 | 20,2283 | 0,992861 | 0 | pausa, limpia |
| libre1200 | −6,8297 | 345,939 | 7,490 | −0,9057 | 36,1284 | 20,2526 | 0,992776 | 0 | pausa, limpia |
| control300 | −6,7730 | 309,101 | 25,266 | −1,2667 | 33,3815 | 19,6550 | 0,997974 | 0 | pausa, cola, limpia, p232 |
| control600 | −6,7600 | 512,432 | 6,614 | −1,1242 | 35,6438 | 20,2060 | 0,987788 | 0 | pausa, limpia |
| control900 | −6,8577 | 195,563 | 4,967 | −0,8473 | 36,4506 | 20,2247 | 0,997821 | 0 | pausa, limpia |
| control1200 | −6,8394 | 331,333 | 5,291 | −0,9170 | 36,1202 | 20,2512 | 0,990263 | 0 | pausa, limpia |
| bn10 | −6,7774 | 114,125 | 9,316 | −1,4243 | 39,0029 | 20,0551 | 0,989039 | 0 | pausa, voz |
| net10 | −6,8504 | 146,662 | 15,949 | −1,4737 | 39,9352 | 20,0480 | 0,992254 | 0 | pausa, cola, voz |
| t02g | −6,7875 | 99,666 | 7,861 | −1,2899 | 39,5439 | 20,1011 | 0,997867 | 0 | Cumple |
| tl10 | −6,7506 | 96,048 | 6,696 | −1,2480 | 39,1756 | 20,1758 | 0,989545 | 0 | Cumple |
| fc20 | −6,7451 | 79,362 | 4,736 | −1,0096 | 38,8332 | 20,1618 | 0,972831 | 0 | Cumple |


### Coste marginal sobre el recorrido tono9 → RTS

Una unidad de cola equivale a 0,000001 RMS. Cada cociente usa diferencias entre dos medias consecutivas. No se presupone linealidad entre estados. Cuando la cola cambia muy poco, la pendiente puede ser inestable. El recorrido conserva las escalas originales de los extremos.

| Tramo | Δ cola × 10⁶ | Δ SIG sala | Δ SIG mezcla | SIG sala por unidad | SIG mezcla por unidad |
| --- | ---: | ---: | ---: | ---: | ---: |
| tono9 → t01 | +0,3505 | +0,00208 | +0,00278 | +0,005941 | +0,007933 |
| t01 → t02 | +0,3897 | +0,00399 | +0,00351 | +0,010237 | +0,008996 |
| t02 → t05 | +1,5028 | +0,00906 | +0,00989 | +0,006026 | +0,006584 |
| t05 → t10 | +4,9924 | +0,02096 | +0,01263 | +0,004199 | +0,002529 |
| t10 → t20 | +26,7615 | +0,03764 | +0,03259 | +0,001407 | +0,001218 |
| t20 → t35 | +63,9964 | +0,03900 | +0,02968 | +0,000609 | +0,000464 |
| t35 → t50 | +72,1005 | +0,02690 | +0,01001 | +0,000373 | +0,000139 |
| t50 → t70 | +74,4850 | +0,01280 | +0,00200 | +0,000172 | +0,000027 |
| t70 → t85 | +33,0107 | −0,00245 | +0,00083 | −0,000074 | +0,000025 |
| t85 → rts | +13,5341 | −0,00719 | −0,02145 | −0,000531 | −0,001585 |


### Envolvente empírica de SIG en sala

Se ordenan todos los modelos por cola ascendente y se conservan solo los nuevos máximos de SIG en sala. Se excluye VI. Aquí se permiten incumplimientos de las demás restricciones para mostrar el coste de relajar los límites.

| Tramo | Δ cola × 10⁶ | Δ SIG sala | Δ SIG mezcla | SIG sala por unidad | SIG mezcla por unidad |
| --- | ---: | ---: | ---: | ---: | ---: |
| fc20 → f05 | +1,4562 | +0,01576 | +0,00562 | +0,010820 | +0,003859 |
| f05 → tl10 | +0,5040 | +0,01808 | +0,02115 | +0,035868 | +0,041964 |
| tl10 → tono9 | +0,3705 | +0,00167 | −0,00454 | +0,004497 | −0,012260 |
| tono9 → t01 | +0,3505 | +0,00208 | +0,00278 | +0,005941 | +0,007933 |
| t01 → t02 | +0,3897 | +0,00399 | +0,00351 | +0,010237 | +0,008996 |
| t02 → v04 | +1,1129 | +0,00066 | +0,00963 | +0,000596 | +0,008649 |
| v04 → f12 | +0,0281 | +0,00130 | +0,00076 | +0,046201 | +0,027154 |
| f12 → t05 | +0,3618 | +0,00709 | −0,00049 | +0,019607 | −0,001365 |
| t05 → t10 | +4,9924 | +0,02096 | +0,01263 | +0,004199 | +0,002529 |
| t10 → f25 | +20,4816 | +0,02952 | +0,02105 | +0,001441 | +0,001028 |
| f25 → t20 | +6,2799 | +0,00812 | +0,01153 | +0,001293 | +0,001837 |
| t20 → t35 | +63,9964 | +0,03900 | +0,02968 | +0,000609 | +0,000464 |
| t35 → t50 | +72,1005 | +0,02690 | +0,01001 | +0,000373 | +0,000139 |
| t50 → t70 | +74,4850 | +0,01280 | +0,00200 | +0,000172 | +0,000027 |


### Envolvente empírica de SIG en mezcla

| Tramo | Δ cola × 10⁶ | Δ SIG sala | Δ SIG mezcla | SIG sala por unidad | SIG mezcla por unidad |
| --- | ---: | ---: | ---: | ---: | ---: |
| fc20 → control900 | +0,2307 | −0,00347 | +0,01003 | −0,015036 | +0,043466 |
| control900 → control1200 | +0,3244 | +0,00250 | +0,01198 | +0,007702 | +0,036939 |
| control1200 → control600 | +1,3228 | +0,00536 | +0,00215 | +0,004052 | +0,001623 |
| control600 → tl10 | +0,0823 | +0,02944 | +0,00261 | +0,357737 | +0,031742 |
| tl10 → t02 | +1,1106 | +0,00774 | +0,00174 | +0,006967 | +0,001570 |
| t02 → v04 | +1,1129 | +0,00066 | +0,00963 | +0,000596 | +0,008649 |
| v04 → f12 | +0,0281 | +0,00130 | +0,00076 | +0,046201 | +0,027154 |
| f12 → t10 | +5,3542 | +0,02806 | +0,01213 | +0,005240 | +0,002266 |
| t10 → f25 | +20,4816 | +0,02952 | +0,02105 | +0,001441 | +0,001028 |
| f25 → t20 | +6,2799 | +0,00812 | +0,01153 | +0,001293 | +0,001837 |
| t20 → t35 | +63,9964 | +0,03900 | +0,02968 | +0,000609 | +0,000464 |
| t35 → t50 | +72,1005 | +0,02690 | +0,01001 | +0,000373 | +0,000139 |
| t50 → t70 | +74,4850 | +0,01280 | +0,00200 | +0,000172 | +0,000027 |
| t70 → t85 | +33,0107 | −0,00245 | +0,00083 | −0,000074 | +0,000025 |


## Comparaciones pareadas

Cada diferencia resta la referencia al candidato. Los intervalos percentiles del 95 % usan 10.000 remuestreos por grupo de sala con los mismos índices a ambos lados. No corrigen la selección en desarrollo ni cuantifican la variabilidad entre semillas de entrenamiento.

| Referencia | Medida | Δ | IC 95 % | Casos con Δ > 0 |
| --- | ---: | ---: | ---: | ---: |
| tono9 | SIG sala | +0,00590 | +0,00069 a +0,01227 | 32/48 |
| tono9 | OVRL sala | +0,00472 | −0,00018 a +0,01074 | 28/48 |
| tono9 | SIG mezcla | +0,00620 | +0,00079 a +0,01251 | 36/48 |
| tono9 | OVRL mezcla | +0,00684 | +0,00143 a +0,01264 | 33/48 |
| vi | SIG sala | −0,28416 | −0,37163 a −0,18820 | 13/48 |
| vi | OVRL sala | −0,38250 | −0,45997 a −0,30311 | 4/48 |
| vi | SIG mezcla | −0,35975 | −0,46730 a −0,27191 | 6/48 |
| vi | OVRL mezcla | −0,40540 | −0,50543 a −0,32370 | 3/48 |


## Diagnóstico del tramo posterior a la voz

Se conservaron las señales originales para todas las decisiones. Solo en este diagnóstico se usa el cierre conocido de la fuente, alineado al pico de la respuesta. Se aplica un fundido lineal de 5 ms justo antes del instante indicado y se ponen a cero las muestras restantes. El corte a +100 ms incluye toda la ventana evaluada y el final del archivo. El corte a 0 ms elimina también la primera parte de la caída. Se vuelve a calcular DNSMOS con las mismas 48 salas. Un Δ positivo indica mejora al retirar la caída. Es una intervención fuera de línea que no se incluye en el modelo.

| Sistema | Corte | Condición | Δ SIG | IC 95 % SIG | Δ OVRL | IC 95 % OVRL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vi | +100 ms | Sala | −0,00460 | −0,01493 a +0,00688 | −0,01750 | −0,03029 a −0,00247 |
| vi | +100 ms | Mezcla | −0,00574 | −0,02063 a +0,00959 | −0,02392 | −0,04452 a −0,00354 |
| vi | +0 ms | Sala | −0,03903 | −0,06007 a −0,01938 | −0,07607 | −0,10027 a −0,05135 |
| vi | +0 ms | Mezcla | −0,04424 | −0,07407 a −0,02000 | −0,07275 | −0,10653 a −0,04462 |
| rts | +100 ms | Sala | −0,03061 | −0,06073 a −0,00914 | −0,06136 | −0,09150 a −0,03927 |
| rts | +100 ms | Mezcla | −0,00703 | −0,03853 a +0,02500 | −0,05899 | −0,09070 a −0,02527 |
| rts | +0 ms | Sala | −0,13429 | −0,18277 a −0,09646 | −0,18340 | −0,23057 a −0,14639 |
| rts | +0 ms | Mezcla | −0,09961 | −0,13934 a −0,06287 | −0,15532 | −0,19965 a −0,11366 |
| tono9 | +100 ms | Sala | +0,00887 | −0,00085 a +0,01671 | −0,00696 | −0,01707 a +0,00118 |
| tono9 | +100 ms | Mezcla | +0,00268 | −0,01320 a +0,01605 | −0,01718 | −0,02983 a −0,00685 |
| tono9 | +0 ms | Sala | −0,06273 | −0,10782 a −0,03047 | −0,10881 | −0,15271 a −0,07554 |
| tono9 | +0 ms | Mezcla | −0,06772 | −0,09318 a −0,04708 | −0,09426 | −0,12126 a −0,07245 |
| t02g | +100 ms | Sala | +0,00708 | −0,00125 a +0,01395 | −0,00849 | −0,01880 a −0,00013 |
| t02g | +100 ms | Mezcla | +0,00089 | −0,01716 a +0,01534 | −0,01979 | −0,03512 a −0,00744 |
| t02g | +0 ms | Sala | −0,06809 | −0,11261 a −0,03655 | −0,11330 | −0,15709 a −0,07980 |
| t02g | +0 ms | Mezcla | −0,06796 | −0,09304 a −0,04744 | −0,09552 | −0,12289 a −0,07327 |


## Escucha comparada

WAV mono FLOAT de 48 kHz sin normalización. Se conservan los ejemplos de iter3, elegidos por percentiles de cola de entrada y de SI-SDR de entrada en p232.

| Caso | Entrada | Seca | VI | RTS | tono9 | t02g |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| room-054 | [WAV](audio/room-054-input.wav) | [WAV](audio/room-054-reference.wav) | [WAV](audio/room-054-vi.wav) | [WAV](audio/room-054-rts.wav) | [WAV](audio/room-054-tono9.wav) | [WAV](audio/room-054-t02g.wav) |
| mix-054 | [WAV](audio/mix-054-input.wav) | [WAV](audio/mix-054-reference.wav) | [WAV](audio/mix-054-vi.wav) | [WAV](audio/mix-054-rts.wav) | [WAV](audio/mix-054-tono9.wav) | [WAV](audio/mix-054-t02g.wav) |
| room-043 | [WAV](audio/room-043-input.wav) | [WAV](audio/room-043-reference.wav) | [WAV](audio/room-043-vi.wav) | [WAV](audio/room-043-rts.wav) | [WAV](audio/room-043-tono9.wav) | [WAV](audio/room-043-t02g.wav) |
| mix-043 | [WAV](audio/mix-043-input.wav) | [WAV](audio/mix-043-reference.wav) | [WAV](audio/mix-043-vi.wav) | [WAV](audio/mix-043-rts.wav) | [WAV](audio/mix-043-tono9.wav) | [WAV](audio/mix-043-t02g.wav) |
| room-067 | [WAV](audio/room-067-input.wav) | [WAV](audio/room-067-reference.wav) | [WAV](audio/room-067-vi.wav) | [WAV](audio/room-067-rts.wav) | [WAV](audio/room-067-tono9.wav) | [WAV](audio/room-067-t02g.wav) |
| mix-067 | [WAV](audio/mix-067-input.wav) | [WAV](audio/mix-067-reference.wav) | [WAV](audio/mix-067-vi.wav) | [WAV](audio/mix-067-rts.wav) | [WAV](audio/mix-067-tono9.wav) | [WAV](audio/mix-067-t02g.wav) |
| p232_010 | [WAV](audio/p232_010-input.wav) | [WAV](audio/p232_010-reference.wav) | [WAV](audio/p232_010-vi.wav) | [WAV](audio/p232_010-rts.wav) | [WAV](audio/p232_010-tono9.wav) | [WAV](audio/p232_010-t02g.wav) |
| p232_022 | [WAV](audio/p232_022-input.wav) | [WAV](audio/p232_022-reference.wav) | [WAV](audio/p232_022-vi.wav) | [WAV](audio/p232_022-rts.wav) | [WAV](audio/p232_022-tono9.wav) | [WAV](audio/p232_022-t02g.wav) |
| p232_226 | [WAV](audio/p232_226-input.wav) | [WAV](audio/p232_226-reference.wav) | [WAV](audio/p232_226-vi.wav) | [WAV](audio/p232_226-rts.wav) | [WAV](audio/p232_226-tono9.wav) | [WAV](audio/p232_226-t02g.wav) |

