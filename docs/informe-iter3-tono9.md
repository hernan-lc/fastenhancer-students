# FastEnhancer · Iteración 3

**[tono9.onnx](tono9.onnx) · [Pesos PyTorch](tono9.pth) · [Resultados por sistema](summary.json) · [Inventario SHA-256](MANIFEST.json)**

**tono9 supera las dos medias objetivo en este banco de desarrollo y cumple las restricciones.** En las 140 mezclas se obtienen -6,7815 dB de SI-SDR frente a la fuente seca, frente a -6,8249 de VI y -7,4240 de sala75. Las pausas con ruido quedan en 0,00008866 RMS, un 59,4 % por debajo de VI.

**La ventaja media en SI-SDR seca es pequeña.** Su IC del 95 % frente a VI incluye cero. Al retirar un caso a la vez, el cambio medio frente a VI va de -0,349 a 0,149 dB. Se han conservado todos los casos. La mejora frente a sala75 es de 0,642 dB. Las conclusiones se limitan a desarrollo.

**La brecha SIG sin ruido se reduce un 20,1 %.** Frente a sala75, SIG sube 0,0729 y OVRL 0,0725 en las 48 salas. En las mezclas con ruido los cambios son pequeños y sus intervalos incluyen cero. VI conserva mejores puntuaciones perceptuales y supera al candidato en p232 por 0,757 dB. El ruido aislado aumenta un 5,4 % frente a sala75 y su intervalo de diferencia incluye cero.

Se priorizó la mejora de SIG en ambas condiciones entre las exportaciones que cumplen los umbrales y las dos metas de mezcla. Pico75 destaca en SI-SDR seca, pero pierde SIG en la mezcla frente a sala75. Voz8 también cumple y ofrece algo más de margen en nivel de voz. tono9 mejora la SI-SDR seca, p232 y SIG sin ruido respecto a voz8. La comparación de pesos y la calibración se detallan en la sección de entrenamiento.

## Verificación de restricciones

Se evaluaron las medias antes de redondear. Para la cola se aplicó el más exigente de los dos límites. Se contó cada muestra con valor absoluto ≥ 1 en las 560 señales del banco y los 393 archivos de p232, antes de guardar los WAV.


| Medida | Umbral | Resultado | Estado |
| --- | ---: | ---: | ---: |
| Cola RMS | ≤ 0,000018500 | 0,000007067 | Cumple |
| Cola frente a sala75 | ≤ 1,500× | 0,641× | Cumple |
| Voz en sala | ≥ −1,300 dB | -1,264 dB | Cumple |
| Voz limpia | ≥ 38 dB | 39,499 dB | Cumple |
| p232 dev | ≥ 19,900 dB | 20,108 dB | Cumple |
| Ruido aislado, Δ RMS respecto a sala75 | IC 95 % sin aumento significativo | -0,00005244 a 0,00019923 | Cumple |
| Clipping | 0 muestras | 0 | Cumple |
| Salto / retardo | 320 / 704 muestras | 320 / 704 | Cumple |

## Calidad estimada de habla en sala
Se fijaron [48 casos](dns-bank.json) con semilla 93161225 antes de puntuar DNSMOS. Se sortearon ocho casos por SNR de la misma validación de 140 salas. Las dos condiciones usan el mismo audio de origen y los mismos índices para todos los sistemas. Sala sin ruido corresponde a la comparación perceptual anterior. Mezcla incluye el ruido continuo.

Se usaron las funciones de DNSMOS P.835 no personalizado que emplea el evaluador de sala75, sin lanzar sus trabajos históricos. Se remuestreó de 48 a 16 kHz con filtro polifásico. Cada señal de 2,6 s se duplicó hasta 10,4 s y el evaluador admitió una ventana de 9,01 s. Los tres índices calibrados puntúan mejor cuanto más altos son. SIG estima la calidad de la voz, BAK la del fondo y OVRL la calidad global. Los clips repetidos y el tamaño del subconjunto limitan la interpretación. Las puntuaciones son estimaciones del modelo y requieren contraste de escucha.

| Sistema | SIG sala | BAK sala | OVRL sala | SIG mezcla | BAK mezcla | OVRL mezcla |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Entrada | 2,8235 | 3,1143 | 2,2729 | 1,8850 | 1,6474 | 1,4846 |
| sala75 | 2,8771 | 3,7502 | 2,5308 | 2,7327 | 3,9214 | 2,4788 |
| Voice Isolator | 3,2400 | 4,0576 | 2,9904 | 3,1111 | 4,0948 | 2,8926 |
| rts | 3,0928 | 3,8483 | 2,7404 | 2,8276 | 3,9416 | 2,5556 |
| tono9 | 2,9499 | 3,7821 | 2,6032 | 2,7452 | 3,9137 | 2,4804 |
| voz8 | 2,9447 | 3,7750 | 2,5955 | 2,7450 | 3,9150 | 2,4801 |
| fase60 | 2,9140 | 3,7730 | 2,5733 | 2,6952 | 3,9146 | 2,4391 |
| pico75 | 2,8771 | 3,7796 | 2,5555 | 2,6855 | 3,9261 | 2,4371 |
| mitad | 2,8044 | 3,7289 | 2,4787 | 2,6783 | 3,9241 | 2,4315 |

Los siguientes contrastes restan la referencia a la puntuación del candidato. Los intervalos del 95 % se remuestrean por grupo de sala, manteniendo los pares.

| Condición | Medida | Δ sala75 | IC 95 % | Δ VI | IC 95 % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sala | SIG | 0,0729 | 0,0320 a 0,1153 | -0,2901 | -0,3788 a -0,1943 |
| Sala | OVRL | 0,0725 | 0,0363 a 0,1105 | -0,3872 | -0,4652 a -0,3072 |
| Mezcla | SIG | 0,0124 | -0,0228 a 0,0424 | -0,3659 | -0,4740 a -0,2787 |
| Mezcla | OVRL | 0,0016 | -0,0299 a 0,0297 | -0,4122 | -0,5122 a -0,3319 |

![Cambios pareados de DNSMOS](dnsmos.png)

[Resultados DNSMOS y diferencias](perception.json) · [Evaluador](scripts/iter3/dns.py)

## Banco reverberado de desarrollo

La semilla **93161215** fijó [140 casos](valid.json) antes del entrenamiento. Son las respuestas al impulso de validación v2 con nuevos sorteos de voz, ruido y cortes. Cada señal tiene dos segundos de fuente con habla al cierre, un fundido de 5 ms y 600 ms de silencio de fuente. Los SNR recorren −5, 0, 5, 10, 15 y 20 dB. El final de voz y la referencia seca se desplazan al pico absoluto de la respuesta de sala.

Las cuatro entradas se procesaron por separado a 48 kHz. Para los dos Medium se usó ONNX Runtime en CPU salto a salto, con reinicio y vaciado por archivo. VI se volvió a ejecutar en modo streaming CUDA FP16 con reintento FP32 ante valores no finitos. Se mantuvo la longitud original y se compensó el retardo del grafo. El cálculo de SI-SDR elimina la media por archivo y usa la alineación fijada, sin buscar retardos.

### Mezcla con ruido


| Sistema | SI-SDR seca dB | Mejora dB | SI-SDR sala dB | Pausa RMS | Mediana pausa | p95 pausa |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Entrada | -11,289 | 0,000 | 5,005 | 0,050049505 | 0,030164803 | 0,137456256 |
| sala75 | -7,424 | 3,865 | 8,171 | 0,000194013 | 0,000010960 | 0,000609729 |
| Voice Isolator | -6,825 | 4,464 | -3,723 | 0,000218518 | 0,000041244 | 0,000488184 |
| tono9 | -6,782 | 4,508 | 6,947 | 0,000088658 | 0,000004986 | 0,000203119 |

La primera referencia es la fuente seca. La segunda conserva la sala sin ruido. Pausa mide el RMS entre 100 y 500 ms después del cierre, con ruido continuo. Se promedian los RMS de los archivos con el mismo peso para cada caso.

### Sala sin ruido


| Sistema | Voz dB | Activa dB | SI-SDR seca dB | Cola RMS | p95 cola | Cola/voz | Voz < −3 dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Entrada | 0,000 | 0,000 | -7,822 | 0,006173486 | 0,017012552 | 0,06726121 | 0 |
| sala75 | -0,963 | -0,926 | -7,287 | 0,000011023 | 0,000042719 | 0,00016927 | 1 |
| Voice Isolator | -0,949 | -0,884 | -5,571 | 0,000022299 | 0,000096780 | 0,00038084 | 2 |
| tono9 | -1,264 | -1,221 | -6,338 | 0,000007067 | 0,000024593 | 0,00010216 | 8 |

Voz mide 20 log₁₀ del cociente RMS de salida y entrada hasta el final alineado. Activa restringe ese cálculo a ventanas de 40 ms con potencia de fuente seca por encima del máximo por archivo menos 25 dB. Cola usa el mismo intervalo que Pausa, sin ruido. Cola/voz divide por el RMS de salida durante el tramo de voz antes de promediar.

### Voz limpia, ruido aislado y picos de las cuatro entradas


| Sistema | SI-SDR limpia dB | Nivel limpio dB | Error RMS limpio | Ruido RMS | Clip | Pico |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Entrada | 150,120 | 0,000 | 0,00000000 | 0,08611215 | 0 | 0,980000 |
| sala75 | 40,076 | -0,270 | 0,00378124 | 0,00156549 | 0 | 0,957609 |
| Voice Isolator | 26,705 | -0,274 | 0,00670462 | 0,00119619 | 263 | 1,231701 |
| tono9 | 39,499 | 0,022 | 0,00218994 | 0,00165057 | 0 | 0,991091 |

El error limpio mide la diferencia de forma de onda. Ruido mide el RMS del archivo completo sin voz. El valor finito de SI-SDR de entrada frente a sí misma procede del suelo numérico del evaluador.

### Desglose por procedencia de la sala


| Sistema | Seca AIR dB | Seca simulada dB | Cola AIR | Cola simulada | Pausa AIR | Pausa simulada |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Entrada | -15,693 | -10,640 | 0,008399340 | 0,005845082 | 0,056188486 | 0,049143754 |
| sala75 | -11,496 | -6,823 | 0,000003574 | 0,000012122 | 0,000108196 | 0,000206675 |
| Voice Isolator | -6,819 | -6,826 | 0,000005821 | 0,000024730 | 0,000096101 | 0,000236579 |
| tono9 | -11,436 | -6,095 | 0,000002145 | 0,000007793 | 0,000044408 | 0,000095187 |

Seca se mide en la mezcla. Las 18 respuestas AIR proceden de un único grupo de oficina. Las otras 122 respuestas son simuladas.

## VoiceBank-DEMAND p232 dev a 48 kHz

Los [393 pares completos](p232.json) tienen el mismo peso. La referencia es la voz limpia correspondiente.


| Sistema | Media dB | Mediana dB | p5 dB | Clip | Pico |
| --- | ---: | ---: | ---: | ---: | ---: |
| Entrada | 8,398 | 6,992 | 0,286 | 0 | 0,994629 |
| sala75 | 20,039 | 20,844 | 12,516 | 0 | 0,580475 |
| Voice Isolator | 20,866 | 21,775 | 13,241 | 0 | 0,662340 |
| tono9 | 20,108 | 20,899 | 12,665 | 0 | 0,579877 |

![Distribuciones acumuladas](distribuciones.png)
## Diferencias pareadas

Cada diferencia resta al candidato el valor de la referencia. Los intervalos percentiles del 95 % usan 10 000 remuestreos por grupo de sala o por archivo de p232, con los mismos índices para ambos sistemas. En ruido aislado se consideró empeoramiento significativo si el extremo inferior del intervalo de la diferencia era positivo. Este contraste no demuestra equivalencia. Los intervalos describen el banco de desarrollo y no incluyen la variación entre entrenamientos ni corrigen la selección de pesos.


| Medida | Δ sala75 | IC 95 % | Δ VI | IC 95 % |
| --- | ---: | ---: | ---: | ---: |
| Seca en mezcla, dB | 0,642 | 0,434 a 0,912 | 0,043 | -1,576 a 2,082 |
| Pausa RMS | -0,000105355 | -0,000265107 a -0,000019892 | -0,000129859 | -0,000286253 a -0,000000177 |
| Cola RMS | -0,000003956 | -0,000005737 a -0,000002265 | -0,000015232 | -0,000029047 a -0,000006175 |
| Voz en sala, dB | -0,301 | -0,394 a -0,225 | -0,316 | -0,632 a 0,167 |
| Limpia, dB | -0,577 | -0,745 a -0,387 | 12,794 | 11,374 a 14,275 |
| Ruido RMS | 0,00008508 | -0,00005244 a 0,00019923 | 0,00045438 | -0,00013208 a 0,00113304 |
| p232, dB | 0,069 | 0,052 a 0,087 | -0,757 | -0,875 a -0,639 |

Frente a VI, tono9 gana en SI-SDR seca en 54 de 140 mezclas, reduce el RMS de pausa en 116 casos y mejora 57 de 393 archivos de p232. La mediana de la diferencia pareada en la mezcla es de -1,454 dB.

## Selección y entrenamiento

Se eligió ajuste fino porque sala75 ya conserva la voz limpia y controla la cola con la arquitectura de despliegue. Los recorridos directo y fase se iniciaron desde el mismo sala75.pth de la iteración 2. Los pasos cortos permiten controlar la deriva en p232 y limpio. No hubo reentrenamiento desde cero. Solo se usó train v2 para gradientes. Se verificó la disjunción por grupo con validación.

Los lotes contienen 16 segmentos de un segundo a 48 kHz. Hay cuatro mezclas reverberadas, tres salas sin ruido, siete voces secas con ruido, una voz limpia y un ruido aislado. En dos mezclas y dos salas se corta la fuente entre 460 y 700 ms con fundido de 5 ms antes de la convolución. Se penaliza la potencia desde 100 ms tras el cierre alineado hasta el final, con log1p y normalización por la potencia de entrada. El ruido continúa durante la pausa. Se sortearon niveles de −32 a −14 dB y SNR de −5 a 20 dB.

Se conservó el error espectral comprimido de magnitud y complejo, consistencia STFT y L1 temporal frente a RTS de 150 ms en sala y frente a la voz limpia en seco. Se añadió la distancia de correlación centrada (1 − coseno) de la onda frente a la fuente seca desplazada al pico de la RIR, con su polaridad y nivel RMS de sala. La segunda pérdida promedia errores L1 complejos y de magnitud, normalizados por la magnitud media de la referencia, con ventanas Hann de 512 y 2048 muestras y salto de un cuarto. Solo se aplica a ventanas de voz activa de 40 ms. Se protege el nivel en las salas sin ruido y se penalizan los errores de onda respecto al limpio y a v9 congelado en seco. VI intervino únicamente en la evaluación.

AdamP y AMP usan calentamiento lineal y descenso coseno hasta 10⁻⁶. El ajuste directo congeló las estadísticas de normalización y aplicó los dos términos secos solo a mezclas con ruido. El ajuste fase actualizó esas estadísticas, extendió ambos términos a las siete salas y reforzó la correlación y el anclaje en seco. La variante mitad es la interpolación del 50 % de directo600 con sala75. Las interpolaciones son estáticas y se calculan con torch.lerp en los tensores flotantes, incluidas las estadísticas de normalización. Los enteros proceden del segundo estado.

La variante fase60 combina 40 % de sala75 y 60 % de fase900. El recorrido pico parte del paso 1200 de fase. Añade una penalización sobre las 32 muestras de mayor módulo por ejemplo en las siete salas. Se divide por el pico de entrada y se penaliza el exceso cuadrático sobre 0,86. Este término solo interviene en el entrenamiento.

El recorrido graves parte de fase60 y conserva la penalización de picos. Añade una pérdida de SI-SDR regularizada en seco. En seis de las siete mezclas secas se emplean voces VCTK de entrenamiento con una componente grave aleatoria independiente y ruido blanco de bajo nivel, SNR de −2 a 19 dB y niveles de −26 a −15 dB. La prueba se motivó por un [diagnóstico de desarrollo](profile.json). En el primer segundo, la mediana de la fracción de potencia del ruido por debajo de 90 Hz era de −0,40 dB en p232, frente a −10,04 dB en una muestra de entrenamiento. No se incorporaron voces, ruidos ni respuestas de validación a los lotes.

Para pico75 se interpola el 75 % del estado pico800 con el 25 % de sala75, tras los 1200 pasos de fase y los 800 de pico. La rama con picos redujo la amplificación de transitorios pero no consiguió cero muestras recortadas por sí sola.

El reinicio de máquina interrumpió graves después de registrar el paso 350. Se recuperaron pesos, optimizador y escalador AMP del paso 250, el último guardado, y se recalcularon las actualizaciones sin estado persistido. Se conservó el registro previo al reinicio. Los 500 pasos del ajuste cuentan una sola vez. El registro inicial de pico y graves heredó la etiqueta genérica sala75 en el paso cero. El campo start de cada configuración identifica los pesos que se cargaron, fase1200 y fase60 respectivamente. Se corrigió la etiqueta para las ejecuciones siguientes. La evaluación de pico75 se retomó con los pesos y el ONNX ya exportados. Se comprobaron las 798 huellas externas y 395 huellas de caché previas al reinicio.

Tras añadir DNSMOS se exploró una interpolación con RTS de Fase A, también Medium. Los nombres terminados en rts-N indican el porcentaje de RTS. El control voz8 usa el 92 % de fase60 y el 8 % de RTS. Su entrada limpia perdía 0,167 dB de media. Para recuperar 0,16 dB se multiplicaron la escala y el sesgo ya existentes de la última convolución por 10 elevado a (0,3 × 0,16 / 20) antes de exportar. El exponente 0,3 compensa la expansión de la máscara. Esta calibración afecta a todas las señales. No añade operaciones ni saturación al grafo.

El ajuste habla parte de fase60. Mantiene el aumento con graves y añade una penalización de magnitud comprimida frente a la fuente en ventanas activas. Los déficits espectrales pesan el triple que los excesos de igual tamaño. La razón se normaliza por la potencia espectral comprimida de referencia. DNSMOS interviene en la selección de estados, nunca en los gradientes.

**Pesos seleccionados.** Para tono9 se tomó fase60 y se interpoló un 10 % hacia graves500. A ese resultado se le incorporó un 9 % de RTS. Antes de calibrar, los tensores flotantes proceden en un 32,76 % de sala75, 49,14 % de fase900, 9,10 % de graves500 y 9 % de RTS. Se compensaron 0,18 dB en la última capa con el mismo método de voz8. La arquitectura, la normalización en inferencia y el retardo se mantienen. Como contraste, tono8 usa 20 % de graves500 en la primera mezcla, 8 % de RTS en la segunda y 0,16 dB de compensación.

La [reconstrucción](scripts/iter3/rebuild.py) contrastó los 164 tensores [bit a bit](rebuild.json). Se incluyen los dos estados intermedios en [checkpoints](checkpoints/). Para reproducir solo esa comprobación, ejecutar desde la raíz de las fuentes incluidas `source scripts/iter3/env.sh` con FASE_A_DIR apuntando a la entrega y después `"$p" -m scripts.iter3.rebuild`. Se requieren los originales de sala75 y RTS identificados por SHA-256.

[Comprobaciones de datos y gradientes](check.json) · [Configuraciones y evolución](summary.json) · [Entrenamiento](scripts/iter3/train.py) · [Dependencias](inputs.json)


| Ajuste | Pasos | LR máximo | Semilla | Reintentos AMP | GB máximos |
| --- | ---: | ---: | ---: | ---: | ---: |
| directo | 600 | 3e-05 | 93161216 | 0 | 4,51 |
| fase | 1200 | 5.5e-05 | 93161217 | 0 | 4,51 |
| graves | 500 | 1.8e-05 | 93161220 | 0 | 4,51 |
| habla | 600 | 3.3e-05 | 93161226 | 0 | 4,54 |
| pico | 800 | 3e-05 | 93161219 | 0 | 4,51 |

### Comparación entre exportaciones completas

| Pesos | Seca dB | Pausa RMS | Cola RMS | Voz dB | Limpia dB | Ruido RMS | p232 dB | Clip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tono9 | -6,782 | 0,000088658 | 0,000007067 | -1,264 | 39,499 | 0,00165057 | 20,108 | 0 |
| voz8 | -6,814 | 0,000092298 | 0,000007245 | -1,227 | 39,614 | 0,00162877 | 20,024 | 0 |
| fase60 | -6,807 | 0,000056898 | 0,000005206 | -1,000 | 39,367 | 0,00146115 | 20,030 | 0 |
| pico75 | -6,704 | 0,000069864 | 0,000004622 | -1,162 | 39,652 | 0,00158439 | 20,000 | 0 |
| mitad | -7,220 | 0,000050174 | 0,000004842 | -0,782 | 41,081 | 0,00142813 | 20,006 | 0 |

### Controles de selección en PyTorch

La tabla incluye controles sobre las 140 salas y los 393 pares. AMP utiliza precisión mixta en la red. Los archivos `*.trial.json` contienen el cribado de sala y mezcla para proporciones adicionales de RTS. Los ficheros auxiliares `*.probe.json` utilizan las 140 mezclas y un subconjunto fijo de 99 archivos de p232 para explorar pesos. Las decisiones de cumplimiento usan las mediciones completas del ONNX.


| Pesos | AMP | Seca dB | Pausa RMS | Cola RMS | Voz dB | Limpia dB | Ruido RMS | p232 dB | Clip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| directo150 | no | -7,711 | 0,000002900 | 0,000004444 | -0,622 | 40,118 | 0,00115302 | 18,663 | 0 |
| directo300 | sí | -7,362 | 0,000022737 | 0,000003469 | -0,564 | 41,090 | 0,00154194 | 19,510 | 0 |
| directo600-pico200-80 | sí | -6,700 | 0,000025425 | 0,000003317 | -0,934 | 39,091 | 0,00131676 | 20,128 | 11 |
| fase1200 | sí | -6,258 | 0,000021480 | 0,000004705 | -0,023 | 37,721 | 0,00142663 | 19,978 | 599 |
| fase300 | sí | -6,837 | 0,000011785 | 0,000004631 | -0,649 | 38,754 | 0,00154826 | 19,867 | 20 |
| fase60-rts-8 | sí | -6,815 | 0,000089894 | 0,000007139 | -1,386 | 39,609 | 0,00159809 | 20,022 | 0 |
| fase600 | sí | -6,747 | 0,000042011 | 0,000004100 | -0,090 | 38,119 | 0,00151726 | 19,844 | 378 |
| fase900 | sí | -6,303 | 0,000027094 | 0,000004389 | -0,042 | 37,712 | 0,00145760 | 19,968 | 543 |
| graves500 | sí | -6,521 | 0,000021209 | 0,000004097 | -0,993 | 36,425 | 0,00143701 | 20,563 | 15 |
| habla200 | sí | -6,525 | 0,000071465 | 0,000001956 | -0,687 | 38,797 | 0,00198598 | 19,951 | 1 |
| habla400 | sí | -6,380 | 0,000137246 | 0,000003727 | -0,751 | 39,200 | 0,00221590 | 20,239 | 10 |
| habla600 | sí | -6,241 | 0,000137940 | 0,000004448 | -0,792 | 38,945 | 0,00211030 | 20,284 | 12 |
| pico200 | sí | -6,480 | 0,000036596 | 0,000003724 | -0,964 | 38,118 | 0,00135646 | 20,100 | 41 |
| pico400 | sí | -6,469 | 0,000035823 | 0,000004369 | -1,145 | 38,701 | 0,00161901 | 19,974 | 19 |
| pico75-rts-14 | sí | -6,741 | 0,000140310 | 0,000007809 | -1,779 | 40,081 | 0,00180921 | 19,991 | 0 |
| pico75-rts-6 | sí | -6,714 | 0,000092387 | 0,000005410 | -1,439 | 39,865 | 0,00167637 | 20,007 | 0 |
| pico800-rts-18 | sí | -6,523 | 0,000153473 | 0,000008343 | -2,052 | 39,784 | 0,00189537 | 19,959 | 0 |
| pico800 | sí | -6,447 | 0,000054697 | 0,000004369 | -1,031 | 38,823 | 0,00161927 | 19,957 | 33 |
| sala75-directo600-50 | sí | -7,220 | 0,000049716 | 0,000004851 | -0,781 | 41,069 | 0,00142932 | 20,006 | 0 |
| sala75-fase1200-60 | sí | -6,811 | 0,000047803 | 0,000005275 | -1,020 | 39,509 | 0,00143650 | 20,036 | 0 |
| sala75-fase900-60 | sí | -6,806 | 0,000056224 | 0,000005215 | -1,001 | 39,365 | 0,00146020 | 20,030 | 0 |
| sala75-pico200-80 | sí | -6,854 | 0,000048533 | 0,000003867 | -1,101 | 39,000 | 0,00136822 | 20,118 | 0 |
| sala75-pico800-75 | sí | -6,704 | 0,000069122 | 0,000004634 | -1,163 | 39,653 | 0,00158389 | 19,999 | 0 |
| sala75 | sí | -7,424 | 0,000192513 | 0,000011000 | -0,964 | 40,040 | 0,00156437 | 20,040 | 0 |
| tono8 | sí | -6,750 | 0,000073834 | 0,000006270 | -1,252 | 39,286 | 0,00162479 | 20,190 | 0 |
| tono9 | sí | -6,782 | 0,000088043 | 0,000007097 | -1,263 | 39,469 | 0,00164941 | 20,107 | 0 |

### Controles de calidad de habla durante la selección
Las exportaciones anteriores se midieron en streaming. Para explorar otros pesos se usó PyTorch FP32 alineado sobre los mismos 48 casos. Los datos por señal están en los archivos `*.dns.json`. Las variantes sala75-directo600-50, sala75-fase900-60 y sala75-pico800-75 aparecen arriba como mitad, fase60 y pico75.

| Pesos | SIG sala | OVRL sala | SIG mezcla | OVRL mezcla |
| --- | ---: | ---: | ---: | ---: |
| directo150 | 2,7293 | 2,4184 | 2,4911 | 2,2864 |
| directo300 | 2,7144 | 2,3910 | 2,5291 | 2,3056 |
| directo600 | 2,7506 | 2,4269 | 2,5418 | 2,3207 |
| directo600-pico200-80 | 2,8348 | 2,5121 | 2,6198 | 2,3726 |
| fase1200 | 2,7722 | 2,4815 | 2,6071 | 2,3710 |
| fase300 | 2,8022 | 2,4845 | 2,5976 | 2,3618 |
| fase60-rts-5 | 2,9302 | 2,5828 | 2,7285 | 2,4659 |
| fase60-rts-8 | 2,9445 | 2,5949 | 2,7451 | 2,4792 |
| fase600 | 2,7942 | 2,5006 | 2,5879 | 2,3575 |
| fase900 | 2,7969 | 2,4919 | 2,6245 | 2,3846 |
| graves500 | 2,8450 | 2,5476 | 2,6129 | 2,3782 |
| graves500-rts-9 | 2,9177 | 2,6024 | 2,6989 | 2,4476 |
| habla200 | 2,8265 | 2,4912 | 2,7084 | 2,4357 |
| habla400 | 2,8460 | 2,5176 | 2,7229 | 2,4545 |
| habla600 | 2,8503 | 2,5283 | 2,7181 | 2,4473 |
| pico200 | 2,8090 | 2,4874 | 2,6356 | 2,3829 |
| pico400 | 2,8235 | 2,5098 | 2,6614 | 2,4150 |
| pico75-rts-14 | 2,9599 | 2,6162 | 2,7586 | 2,4947 |
| pico75-rts-6 | 2,9091 | 2,5788 | 2,7300 | 2,4704 |
| pico800 | 2,8403 | 2,5248 | 2,6550 | 2,4146 |
| pico800-rts-18 | 2,9575 | 2,6215 | 2,7704 | 2,5089 |
| sala75-directo600-75 | 2,7781 | 2,4539 | 2,6097 | 2,3769 |
| sala75-fase1200-60 | 2,9110 | 2,5743 | 2,6840 | 2,4293 |
| sala75-pico200-80 | 2,8660 | 2,5390 | 2,6692 | 2,4154 |
| tono8 | 2,9440 | 2,6044 | 2,7331 | 2,4701 |

## Streaming y paridad

Se usaron `Model` y `optimize` de [export_onnx.py](scripts/export_onnx.py) mediante el [exportador](scripts/iter3/export.py) de la misma familia que sala75, con onnxsim y primera DFT en FP64. Medium conserva los 516147 parámetros, 88576 bytes de estado, salto de 320 muestras y retardo de 704 muestras (14,67 ms). Se ejecuta una sola red. La salida se mide sin normalización, limitador ni ganancia posterior.

En los [24 controles de paridad](tono9.parity.json) contra PyTorch el error absoluto máximo fue 0,0000333786 y el RMS máximo 0,0000026347. Los límites son 0,001 y 0,00001. El silencio desde estado inicial produjo ceros exactos y el reinicio repitió la salida bit a bit. Se cotejaron prefijos de 6, 11 y 21 saltos y se cambió el sufijo desde los saltos 8, 31 y 107, con igualdad exacta de las muestras ya emitidas. [Verificación](verify.log).

## Audio de ejemplo

WAV mono FLOAT a 48 kHz sin ajuste de nivel. Selección por la cola de entrada en los percentiles aproximados 50, 80 y 95, y por SI-SDR de entrada en los percentiles 10, 50 y 90 en p232. Cada mezcla y su sala sin ruido comparten referencia seca alineada.


| Caso | Entrada | Seca | sala75 | VI | tono9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mix-054 | [WAV](audio/mix-054-input.wav) | [WAV](audio/mix-054-reference.wav) | [WAV](audio/mix-054-sala75.wav) | [WAV](audio/mix-054-vi.wav) | [WAV](audio/mix-054-tono9.wav) |
| room-054 | [WAV](audio/room-054-input.wav) | [WAV](audio/room-054-reference.wav) | [WAV](audio/room-054-sala75.wav) | [WAV](audio/room-054-vi.wav) | [WAV](audio/room-054-tono9.wav) |
| mix-043 | [WAV](audio/mix-043-input.wav) | [WAV](audio/mix-043-reference.wav) | [WAV](audio/mix-043-sala75.wav) | [WAV](audio/mix-043-vi.wav) | [WAV](audio/mix-043-tono9.wav) |
| room-043 | [WAV](audio/room-043-input.wav) | [WAV](audio/room-043-reference.wav) | [WAV](audio/room-043-sala75.wav) | [WAV](audio/room-043-vi.wav) | [WAV](audio/room-043-tono9.wav) |
| mix-067 | [WAV](audio/mix-067-input.wav) | [WAV](audio/mix-067-reference.wav) | [WAV](audio/mix-067-sala75.wav) | [WAV](audio/mix-067-vi.wav) | [WAV](audio/mix-067-tono9.wav) |
| room-067 | [WAV](audio/room-067-input.wav) | [WAV](audio/room-067-reference.wav) | [WAV](audio/room-067-sala75.wav) | [WAV](audio/room-067-vi.wav) | [WAV](audio/room-067-tono9.wav) |
| p232_010 | [WAV](audio/p232_010-input.wav) | [WAV](audio/p232_010-reference.wav) | [WAV](audio/p232_010-sala75.wav) | [WAV](audio/p232_010-vi.wav) | [WAV](audio/p232_010-tono9.wav) |
| p232_022 | [WAV](audio/p232_022-input.wav) | [WAV](audio/p232_022-reference.wav) | [WAV](audio/p232_022-sala75.wav) | [WAV](audio/p232_022-vi.wav) | [WAV](audio/p232_022-tono9.wav) |
| p232_226 | [WAV](audio/p232_226-input.wav) | [WAV](audio/p232_226-reference.wav) | [WAV](audio/p232_226-sala75.wav) | [WAV](audio/p232_226-vi.wav) | [WAV](audio/p232_226-tono9.wav) |

## Reproducción

Desde la raíz de las fuentes incluidas, con los entornos indicados en el script y los datos externos de `inputs.json`, ejecutar `bash scripts/iter3/replay.sh`. La réplica usa rutas nuevas dentro del directorio de trabajo. La precisión mixta puede producir diferencias pequeñas. El manifiesto cubre los archivos de entrega. Excluye el manifiesto y los archivos de sesión del lanzador externo enumerados en su campo `excluded`.
