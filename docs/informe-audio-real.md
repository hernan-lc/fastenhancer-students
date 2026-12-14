# Validación en grabaciones reales

## Resultados principales

**El ranking sintético se mantiene solo en parte.** En los 38 clips reales con salida válida de los ocho sistemas, Voice Isolator obtuvo 2,920 de OVRL medio, seguido de Mix90 (2,773), RTS (2,768) y Medium Speech v9 (2,709). VI aventajó a Mix90 por 0,147 puntos (IC95 pareado por grupo de adquisición [0,079, 0,214]). En la submuestra p257 puntuada con el mismo DNSMOS, Mix90 (3,118), VI (3,101) y v9 (3,100) quedaron casi juntos. RTS pasó del octavo puesto sintético al tercero real. Su diferencia real frente a v9 fue +0,059 (IC95 [−0,003, +0,124]). Mix90 quedó primero entre los ONNX en ambos dominios, con una distancia real frente a RTS de solo +0,005 (IC95 [−0,033, +0,046]). El orden completo real y sintético tuvo Kendall τ = 0,500.

El mejor ONNX por OVRL varió por fuente. Mix90 lideró en DNS (2,860), RTS en las reuniones AMI (2,594) y v9 en las entrevistas de Lagos (2,864). Con solo clips reales de al menos 9,01 s, VI y Mix90 conservan sus respectivas primeras posiciones global y ONNX. Esta muestra abarca ruido ambiente y reverberación de sala, con diferencias de micrófono, nivel y codificación. El análisis acústico de sala se basa en los niveles residuales durante pausas detectadas.

### Bancos previos

En la validación estricta p257 de 431 clips, la SI-SDR media situó a `medium-speech-v9` (18,277 dB) y `mix90` (18,276 dB) prácticamente empatados, seguidos de VI (18,116 dB), `rts` (17,175 dB) y `dry` (16,062 dB). En el banco de sala de Iter Final (140 casos) la cola media después de voz reverberada sin ruido quedó en orden ascendente `mix90` (0,0000155 RMS), VI (0,0000267), `dry` (0,0000829), `rts` (0,0002039) y `medium-speech-v9` (0,0056518). Esas colas usaron el final de la voz alineado a partir de la señal fuente. En audio real se mide el residual de la pausa tras la marca acústica del VAD. La comparación de órdenes de calidad a igual métrica está en la tabla DNSMOS real–sintético. [Datos y rutas originales](bancos_previos.csv).

### Qué se mantuvo en las colas

Mix90 volvió a encabezar el grupo de sistemas comparables con el banco de sala cuando el residual se mide en relación con el nivel inmediatamente anterior a la pausa. Redujo ese contraste en una mediana de **47,44 dB** en el conjunto real y **39,44 dB** en AMI. En las 24 pausas de AMI, `dry` (−21,64 dB) y VI (−20,30 dB) quedaron próximos e invirtieron su orden del banco previo. `medium-speech-v9` (−11,56 dB) superó a `rts` (−6,03 dB) en ese mismo contraste. La magnitud de la cola del banco controlado y la del residual acústico real tienen ventanas y referencias distintas.

La diferencia entre comparar residual absoluto y controlarlo por la voz previa importa. En AMI, Base redujo el residual tardío absoluto en 60,93 dB, frente a 59,27 dB de Mix90. Al descontar la reducción del tramo previo, la ventaja sobre la entrada quedó en 4,54 dB para Base y 39,44 dB para Mix90. El ejemplo `ami03` muestra por qué una cola absoluta baja puede acompañar una pérdida de voz.

En el agregado real, Dry redujo el nivel de los cuadros con voz en **7,54 dB** de mediana, la mayor caída entre los ocho sistemas. Mix90 y RTS redujeron ese nivel en 1,10 y 1,40 dB, respectivamente. Estas cifras describen atenuación sobre la máscara de entrada, que puede incluir hablantes simultáneos.

### Casos de escucha y espectrogramas

- **Pasillo, `dns01b`.** Con la misma toma, RTS subió OVRL de 2,28 a 2,80. Sirve para contrastar cuánto dura el residual después de la voz con una escala común entre sistemas. [Escucha](ESCUCHA.html#dns01b) · [Espectrograma](espectrogramas/dns01b.png).
- **Cafetería, `dns10b`.** Tiny bajó SIG de 2,412 a 1,663 y OVRL de 1,650 a 1,516, aunque subió BAK de 1,939 a 3,605. Frente a las 19 muestras de entrada por encima de 0 dBFS, VI produjo 256 en el WAV flotante. Tiny reduce parte de los armónicos de unos 3,0–3,3 s y conserva actividad residual cerca de 5 s. [Escucha](ESCUCHA.html#dns10b) · [Espectrograma](espectrogramas/dns10b.png).
- **Micrófono de sala, `ami03`.** Base atenúa un tramo de 160 ms con alta probabilidad de voz según el VAD de entrada alrededor de 9,76 s. Su reducción es 66,7 dB más profunda que su caída global en cuadros con voz del mismo clip. A partir de unos 9,2 s la salida pierde varios trazos armónicos que conservan la entrada, v9 y VI. Es una señal de sobre-supresión localizada con micrófono distante. La atribución al locutor principal queda abierta por ausencia de referencia limpia. [Escucha](ESCUCHA.html#ami03) · [Espectrograma](espectrogramas/ami03.png).
- **Calle, `lagos04d` y `lagos05d`.** VI en su modo streaming FP16 predeterminado devolvió 361.024 muestras no finitas en cada clip (65,4 %), desde 3,979 s, también al repetir en streaming individual. Ese instante coincide con el comienzo de la primera transición entre ventanas, descontado el desplazamiento de síntesis. Con `window_frames=0` y los mismos pesos, CUDA y FP16, ambos WAV son finitos. Su OVRL de diagnóstico fue 3,143 y 3,209. Esta variante está disponible para escuchar y se mantiene fuera del ranking principal. [Escucha 04d](ESCUCHA.html#lagos04d) · [Escucha 05d](ESCUCHA.html#lagos05d) · [Espectrograma](espectrogramas/lagos04d.png) · [Métricas de la variante](dnsmos_vi_window0.csv) · [Registro de fallos](repro/vi-failures.json).

Los WAV preservan los picos en coma flotante. El nivel sobre 0 dBFS indica margen perdido para una conversión posterior a PCM. Las comparaciones son diagnósticos de señal y estimaciones perceptuales, sin panel de escucha.


## Muestra y medida

40 clips reales (24 DNS, 8 AMI y 8 Lagos), ocho sistemas y una entrada por clip. Los WAV están en [audio/](audio/) y se reproducen desde [ESCUCHA.html](ESCUCHA.html). La selección y las licencias están en [SOURCES.md](SOURCES.md).

Se procesó una sola pasada por clip, con reinicio de estado, en mono a 48 kHz y sin normalización. FastEnhancer usó `scripts/streaming.py` con CPUExecutionProvider y compensación de retardo de ese wrapper. Voice Isolator usó `denoiser_realtime.safetensors`, streaming CUDA FP16 en Tesla T4 con lookahead por defecto de 0 frames y salida alineada por su API. Se guardó WAV flotante para preservar niveles y picos.

DNSMOS P.835 no personalizado de Microsoft, en CPU. SIG estima la calidad de la voz, BAK la del fondo y OVRL la calidad global. Se evaluó a 16 kHz, con resampling SoXR HQ, ventanas completas de 9,01 s y salto de 1 s, duplicación hasta cubrir la ventana cuando el clip era corto y calibración polinómica oficial por ventana. Se incluyó cada inicio entero para el que cupo una ventana. Cada clip tiene el mismo peso. 20 clips reales necesitaron repetición. La tabla de sensibilidad usa solo las tomas que cubrieron la ventana con audio original. [DNSMOS P.835](https://arxiv.org/abs/2110.01763) · [Implementación de Microsoft](https://github.com/microsoft/DNS-Challenge/blob/785ab12275d5cf9341c5e946b0eee9f8825ece3b/DNSMOS/dnsmos_local.py).

## DNSMOS agregado

Δ OVRL frente a la entrada del mismo clip. IC95 percentil de 10.000 remuestreos pareados por grupo de adquisición dentro de cada fuente. DNS agrupa las dos tomas por condición original, AMI por reunión y Lagos por vídeo. Los grupos son unidades operativas y pueden compartir locutores. «Real común» restringe la comparación a clips con salida válida de todos los sistemas. Si una salida es no finita, figura sin métricas y las medias de ese sistema usan sus clips válidos. El tamaño de muestra y la dependencia entre tomas limitan la resolución de diferencias pequeñas. El nivel y la codificación de los originales se conservan como parte de cada condición.

|Sistema|n|SIG|BAK|OVRL|Δ OVRL|IC95 Δ|Clips que mejoran|
|---|---|---|---|---|---|---|---|
|vi|38|3.238|4.011|2.920|0.862|[0.708, 1.032]|38|
|mix90|40|3.091|4.004|2.788|0.739|[0.600, 0.899]|40|
|rts|40|3.102|3.949|2.772|0.723|[0.594, 0.879]|40|
|medium-speech-v9|40|3.061|3.882|2.724|0.675|[0.526, 0.847]|39|
|small|40|2.936|3.988|2.646|0.597|[0.449, 0.750]|37|
|base|40|2.915|4.000|2.630|0.581|[0.468, 0.704]|39|
|dry|40|2.834|3.990|2.534|0.485|[0.366, 0.614]|34|
|tiny|40|2.754|3.887|2.453|0.404|[0.289, 0.519]|37|
|entrada|40|2.746|2.373|2.049|0.000|[0.000, 0.000]|0|

### OVRL medio según fuente y banco

|Conjunto|n|entrada|tiny|base|small|medium-speech-v9|rts|dry|mix90|vi|
|---|---|---|---|---|---|---|---|---|---|---|
|DNS|24|2.256|2.527|2.740|2.651|2.782|2.846|2.560|2.860|2.942|
|AMI|8|1.699|2.258|2.291|2.548|2.409|2.594|2.464|2.520|2.715|
|Lagos|8|1.778|2.429|2.636|2.731|2.864|2.729|2.527|2.838|3.110|
|Real común|38|2.059|2.444|2.617|2.628|2.709|2.768|2.522|2.773|2.920|
|Real sin repetición|20|1.957|2.484|2.603|2.747|2.735|2.755|2.604|2.787|2.961|
|p257|24|2.682|3.009|3.079|3.093|3.100|2.975|2.980|3.118|3.101|

### Comparación con el sintético

Se repitió el mismo pipeline, incluidos los ocho pesos y DNSMOS, sobre 24 de los 431 clips de p257 seleccionados con muestreo aleatorio simple reproducible (`random.Random(835)`, nombres ordenados antes de muestrear). Las posiciones se calculan con las medias sin redondear. Los órdenes usan el subconjunto completo (38 reales y 24 sintéticos), común a los sistemas dentro de cada dominio. Kendall τ entre los ocho sistemas por OVRL real y OVRL sintético es **0.500**. La composición de p257 y la mezcla de entornos reales son distintas y esta comparación es descriptiva. [Lista p257](p257_selection.json) · [Resultados sintéticos por clip](dnsmos_p257.csv).

|Métrica|Real|Sintético p257|
|---|---|---|
|SIG|vi > rts > mix90 > medium-speech-v9 > small > base > dry > tiny|mix90 > vi > medium-speech-v9 > small > base > rts > dry > tiny|
|BAK|vi > mix90 > base > dry > small > rts > tiny > medium-speech-v9|base > small > medium-speech-v9 > tiny > mix90 > vi > dry > rts|
|OVRL|vi > mix90 > rts > medium-speech-v9 > small > base > dry > tiny|mix90 > vi > medium-speech-v9 > small > base > tiny > dry > rts|

## Energía de cola en pausas

Silero VAD en la entrada a 16 kHz, cuadros de 32 ms. Se midieron 83 pausas internas o finales en 37/40 clips. Cada pausa sigue actividad detectada de al menos 160 ms, dura al menos 320 ms observados y tiene una mediana de probabilidad de voz menor que 0,30. Se unen caídas aisladas del VAD de un cuadro. Se conservaron las mismas marcas para todos los renders. Respecto al fin de voz detectado, la ventana previa es −128 a −32 ms, la temprana +48 a +128 ms y la tardía +160 a +288 ms. Las bandas usan potencia FFT con Hann. La banda ancha usa RMS de las muestras. El CSV conserva valores absolutos y diferencias dentro de cada pausa.

La tabla muestra medianas por pausa de la energía tardía del sistema menos la entrada, en dB. Δ cola/previa resta primero el nivel previo de cada sistema y después el mismo contraste de la entrada, para controlar cambios de ganancia local. La columna de voz es mediana por clip del cambio de RMS en cuadros internos de actividad detectada en la entrada. Los picos cuentan muestras con amplitud absoluta superior a 1 en WAV flotante. El nivel durante pausas recoge reverberación, fondo y posibles voces fuera del objetivo. La estimación depende del VAD y de su marca temporal. [Datos por pausa y banda](colas.csv) · [Silero VAD](https://github.com/snakers4/silero-vad/tree/446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4).

|Sistema|Pausas|Tardía amplia|200–1000 Hz|1–4 kHz|4–8 kHz|Δ cola/previa|Nivel de voz|Muestras > 0 dBFS|
|---|---|---|---|---|---|---|---|---|
|entrada|83|0.00|0.00|0.00|0.00|0.00|0.00|25822|
|tiny|83|-26.49|-29.94|-28.13|-33.28|-18.17|-1.25|18071|
|base|83|-61.75|-56.29|-54.16|-50.08|-36.84|-1.10|17363|
|small|83|-49.52|-52.65|-50.49|-45.63|-33.76|-0.99|18802|
|medium-speech-v9|83|-39.04|-40.72|-40.97|-41.37|-27.27|-0.80|11435|
|rts|83|-28.53|-35.41|-30.87|-24.34|-15.09|-1.40|8135|
|dry|83|-45.78|-49.10|-44.63|-41.42|-24.73|-7.54|1219|
|mix90|83|-63.74|-58.59|-56.98|-46.06|-47.44|-1.10|7088|
|vi|76|-35.36|-34.64|-39.43|-37.07|-26.66|-0.30|30497|

### Micrófono de sala AMI

|Sistema|Pausas|Δ tardía amplia|Δ cola/previa|
|---|---|---|---|
|entrada|24|0.00|0.00|
|tiny|24|-13.38|-0.67|
|base|24|-60.93|-4.54|
|small|24|-29.18|-10.18|
|medium-speech-v9|24|-17.45|-11.56|
|rts|24|-14.93|-6.03|
|dry|24|-41.60|-21.64|
|mix90|24|-59.27|-39.44|
|vi|24|-24.50|-20.30|

## OVRL por clip

La tabla se abre con el enlace de escucha de cada fila. [DNSMOS SIG, BAK y OVRL por clip y sistema](dnsmos.csv) · [Agregado en CSV](agregado.csv) · [Reducciones locales detectadas](reducciones_locales.csv).

|Clip|Entorno|s|Pausas|entrada|tiny|base|small|medium-speech-v9|rts|dry|mix90|vi|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|[dns01a](ESCUCHA.html#dns01a)|pasillo|4.72|1|2.844|2.846|3.145|2.956|2.944|3.082|2.823|3.092|3.001|
|[dns01b](ESCUCHA.html#dns01b)|pasillo|4.84|1|2.279|2.491|2.672|2.621|2.494|2.802|2.478|2.686|2.597|
|[dns02a](ESCUCHA.html#dns02a)|cocina|4.66|0|1.997|2.592|2.696|2.515|2.178|2.668|2.202|2.842|2.848|
|[dns02b](ESCUCHA.html#dns02b)|cocina|4.00|1|2.241|1.967|2.378|2.635|2.641|2.607|2.069|2.449|2.783|
|[dns03a](ESCUCHA.html#dns03a)|oficina|5.00|1|1.321|1.900|2.323|2.396|2.817|3.013|2.067|2.905|3.018|
|[dns03b](ESCUCHA.html#dns03b)|oficina|5.02|0|1.160|1.683|2.160|2.563|2.675|2.626|2.411|2.671|2.559|
|[dns04a](ESCUCHA.html#dns04a)|oficina|5.64|1|2.579|2.646|3.086|3.054|3.203|3.061|2.519|3.138|3.218|
|[dns04b](ESCUCHA.html#dns04b)|oficina|5.64|1|1.568|2.414|2.558|1.258|2.819|2.779|2.226|2.723|2.781|
|[dns05a](ESCUCHA.html#dns05a)|impresora|5.34|1|2.369|2.914|2.814|2.333|3.035|3.107|2.865|3.056|3.209|
|[dns05b](ESCUCHA.html#dns05b)|impresora|4.22|1|2.254|2.677|2.656|1.529|2.699|2.812|2.630|2.578|3.046|
|[dns06a](ESCUCHA.html#dns06a)|copiadora|6.06|1|2.760|2.880|2.932|3.037|2.941|3.024|2.747|2.920|3.080|
|[dns06b](ESCUCHA.html#dns06b)|copiadora|5.12|1|2.292|1.876|2.219|2.382|2.472|2.500|2.137|2.482|2.728|
|[dns07a](ESCUCHA.html#dns07a)|copiadora|5.02|0|2.357|2.552|2.712|2.786|2.841|2.680|2.512|2.790|2.942|
|[dns07b](ESCUCHA.html#dns07b)|copiadora|5.00|1|2.047|2.425|2.574|2.716|2.601|2.524|2.611|2.469|2.976|
|[dns08a](ESCUCHA.html#dns08a)|teclado|6.52|1|2.358|3.053|3.152|3.165|2.973|3.104|3.009|3.152|2.913|
|[dns08b](ESCUCHA.html#dns08b)|teclado|4.66|1|2.259|3.092|2.948|2.916|3.021|3.025|2.769|2.975|3.186|
|[dns09a](ESCUCHA.html#dns09a)|cafetería|5.66|1|2.073|2.190|2.334|2.401|2.195|2.521|2.372|2.440|2.771|
|[dns09b](ESCUCHA.html#dns09b)|cafetería|4.16|1|1.810|2.130|2.578|2.635|2.746|2.698|2.229|2.903|2.829|
|[dns10a](ESCUCHA.html#dns10a)|cafetería|4.06|2|2.592|2.607|2.951|2.910|2.688|2.859|2.698|2.900|2.742|
|[dns10b](ESCUCHA.html#dns10b)|cafetería|6.24|2|1.650|1.516|2.229|2.089|2.274|2.300|1.915|2.595|2.448|
|[dns11a](ESCUCHA.html#dns11a)|cafetería|14.54|3|2.844|3.189|3.285|3.282|3.204|3.077|3.039|3.315|3.275|
|[dns11b](ESCUCHA.html#dns11b)|cafetería|11.82|3|2.930|3.243|3.363|3.379|3.323|3.268|3.238|3.420|3.417|
|[dns12a](ESCUCHA.html#dns12a)|teclado|10.08|4|2.466|2.626|2.797|2.903|2.850|2.938|2.777|2.907|3.016|
|[dns12b](ESCUCHA.html#dns12b)|teclado|10.86|2|3.092|3.127|3.205|3.150|3.145|3.239|3.093|3.235|3.218|
|[lagos02c](ESCUCHA.html#lagos02c)|entrevista en calle|11.50|3|1.123|2.222|2.518|2.648|2.828|2.595|2.255|2.654|3.307|
|[lagos02d](ESCUCHA.html#lagos02d)|entrevista en calle|11.50|4|1.121|2.034|2.341|2.359|2.680|2.379|2.197|2.584|3.045|
|[lagos03c](ESCUCHA.html#lagos03c)|entrevista en calle|11.50|3|2.402|2.464|2.759|2.727|2.923|2.687|2.326|2.750|3.227|
|[lagos03d](ESCUCHA.html#lagos03d)|entrevista en calle|11.50|4|2.283|2.735|2.929|3.063|3.092|2.998|2.924|3.031|3.261|
|[lagos04c](ESCUCHA.html#lagos04c)|entrevista en calle|11.50|6|1.325|2.362|2.383|2.577|2.698|2.574|2.431|2.716|2.841|
|[lagos04d](ESCUCHA.html#lagos04d)|entrevista en calle|11.50|4|1.756|2.631|2.823|2.946|2.982|2.753|2.670|3.080|—|
|[lagos05c](ESCUCHA.html#lagos05c)|entrevista en calle|11.50|1|2.251|2.354|2.431|2.492|2.660|2.888|2.545|2.844|2.976|
|[lagos05d](ESCUCHA.html#lagos05d)|entrevista en calle|11.50|3|1.966|2.627|2.907|3.040|3.048|2.961|2.865|3.041|—|
|[ami01](ESCUCHA.html#ami01)|sala de reunión|10.68|3|1.366|2.187|1.775|2.367|2.079|2.497|2.395|2.579|2.566|
|[ami02](ESCUCHA.html#ami02)|sala de reunión|10.85|3|1.338|2.405|2.537|2.646|2.721|2.779|2.566|2.832|2.798|
|[ami03](ESCUCHA.html#ami03)|sala de reunión|12.07|4|1.788|2.273|2.077|2.661|2.469|2.441|2.508|2.401|2.557|
|[ami04](ESCUCHA.html#ami04)|sala de reunión|14.46|2|2.011|2.422|2.196|2.786|2.758|2.784|2.848|2.638|2.984|
|[ami05](ESCUCHA.html#ami05)|sala de reunión|10.28|2|1.671|2.280|2.650|2.685|2.687|2.766|2.623|2.596|2.932|
|[ami06](ESCUCHA.html#ami06)|sala de reunión|17.61|2|1.907|2.750|2.848|2.918|3.094|2.905|2.874|3.025|3.025|
|[ami07](ESCUCHA.html#ami07)|sala de reunión|10.03|3|1.804|1.935|2.121|2.188|1.609|2.149|1.868|1.900|2.329|
|[ami08](ESCUCHA.html#ami08)|sala de reunión|11.10|5|1.705|1.814|2.121|2.129|1.853|2.429|2.032|2.192|2.527|

## Reproducción

Los scripts y las instrucciones para repetir la evaluación están en [repro/](repro/). [SHA-256 del paquete](MANIFEST.sha256).

