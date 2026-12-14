# FastEnhancer Medium v10 a 48 kHz

## Reproducción

Desde el commit de MANIFEST.json, rama astra/student-v10, ejecutar `bash scripts/v10/run.sh` en la raíz. Usa ~/nnnoiseless-train-venv y el entorno propio de ~/repos/voice-isolator para cronometrar el teacher. Crea ~/artifacts/student-v10-FECHA. Para reanudar, exportar STUDENT_V10_OUT con el nombre del directorio de réplica y repetir. Para una etapa aislada, cargar primero `source scripts/v10/env.sh` con la misma variable. Sin variable, env.sh apunta a la entrega original.

En la ejecución original se solaparon entrenamiento GPU y validaciones CPU. La réplica las serializa. Los tiempos por paso incluyen lecturas y excluyen el guardado. Se escribe estado de modelo, AdamW, RNG CUDA y paso cada 32 lotes. El reinicio comprueba los hashes del script de entrenamiento, pesos y lista con recortes. En caso de pasos repetidos en un log tras interrupción vale la última aparición. CUDA puede introducir pequeñas diferencias. El informe describe la ejecución original.

## Entradas y separación

controls.py fija por SHA-256 el manifiesto v9, copia valid.jsonl, evidencia por archivo, grafos de control y licencias. Verifica que la salida streaming guardada en student-v6/work/vi reproduce exactamente las métricas de los 505 clips comunes. inherited.json registra también los hashes de esas ondas. El productor original scripts/v6/teacher.py usó streaming CUDA FP16 con reintento FP32 para no finitos. Los alias en las tablas son small, medium-blend-9-pad, medium-spec-128, medium-guard-64 (balanced-v8) y medium-context-head-128 (speech-v9).

train.py fija por hash train.jsonl de v8 y medium-speech-v9.pth. El lector de v9 comprueba las mezclas, teacher y objetivos al leerlos. Solo admite índices 0–7679 de distill_mixtures_train y 8192–16383 de student-v3/work. Para mezclas nuevas lee sala y seco del estéreo en student-v8/targets en origen. En las antiguas solo hay target_orig y se reutiliza para el término espectral. En limpio ambas referencias temporales son la entrada. En ruido o silencio son cero. No se usan particiones reservadas. La separación por archivo heredada de v8 no garantiza separación por hablante.

## Recorridos completos

Cada brazo parte de speech-v9. Se barajan las mismas 15.872 filas con NumPy 10103 y se toman 48.000 muestras por fila desde una posición uniforme entre 0 y 47.744 inclusive. En pausa se empieza 12.000 muestras antes del hueco o en cero para incluirlo entero. Los 992 lotes de 16 se procesan con alineación causal, FP32, BN fija, recurrentes en entrenamiento y AdamW nuevo con betas 0,9 y 0,99, decaimiento 0,01 y norma máxima 1. LR lineal hasta 2e−7 en 32 pasos y constante después. Se rechazan gradientes no finitos.

* Con P = potencia de entrada + 1e−5, se combina log(1 + MSE/(0,025 P)) frente a sala y teacher con pesos 1−α y α, salvo ruido y silencio. T50, T70 y T85 usan α de 0,50, 0,70 y 0,85. Dry85 añade a T85 el mismo logaritmo contra onda seca por 0,5 solo en speech_noise y pause_mix nuevos. La fase seca puede diferir de la observada.
* Para esas dos clases en ambos orígenes se suman 2,4 veces las distancias coseno entre raíces de magnitud STFT de salida y objetivo espectral con suelo aditivo 1e−5, Hann de 512 y 2048 y salto de un cuarto.
* Se conserva la energía ponderada E de v9. En la pausa se multiplica la potencia de salida por F/(F + potencia de sala) por bloques de 10 ms con F = 0,001 P + 1e−7 y se divide la suma por el número completo de muestras en pausa. En ruido y silencio se toma toda la potencia de salida. Se suma 2,8 veces la suma de log(1 + E/(0,005 P + 1e−6)) y 45 (√(E + 1e−8) − 1e−4).
* En cada bloque de 10 ms se calcula el exceso positivo de RMS de salida sobre el teacher, con 1e−8 bajo ambas raíces. Se añade 1,5 veces la media de log(1 + exceso²/(0,0005 P + 1e−7)) ponderada por fracción de pausa. Así se sigue el decaimiento local sin exigir cero en los primeros 100 ms.
* Se añade 12 max(0, log(0,95/(g + 0,05)))² en limpio, con g cociente RMS salida/entrada con 1e−8 en ambas potencias. En todas las clases se añade 120 max(0, pico absoluto − 0,87)². No se aplica ganancia ni limitador en inferencia.

## Validación y coste

Se usa la cadena convert.py de v6, exportación Dynamo, eliminación de reparametrizaciones y onnxsim con etiqueta heredada student-v6. Stream lee salto H y retardo D de las dimensiones del grafo. Cada llamada ONNX recibe un salto y las cachés. Para L muestras se procesan ceil((L+D)/H) saltos, con ceros al final y cachés inicialmente vacías. Se devuelven L muestras desde D. check.py verifica el grafo, silencio, reinicio exacto, prefijos de 6, 11 y 21 saltos y paridad con PyTorch alineado sobre 25 p232 y 40 bordes completos. Los límites por archivo son máximo absoluto < 1e−3 y RMS < 1e−5.

measure.py procesa en ORT CPU a un hilo por sesión las 393 p232, 72 mezclas multirreferencia, 40 bordes y 512 pares adicionales de imitación. Comprueba hashes por lectura. report.py compara con VI en los primeros 505 y cuenta además clipping de cada estudiante en los 1.017 desde |y| ≥ 1. La SI-SDR está centrada y se promedia por archivo. Dry usa clean_dry sin buscar desfases. Gain resta la SI-SDR de entrada por archivo. El p5 se recalcula en cada brazo en cada remuestreo. Los IC percentiles del 95 % de paired.json usan 5.000 remuestreos pareados de archivos con reemplazo y semilla 481. Son descriptivos tras selección dev.

regions.py guarda RMS y potencia por archivo antes de voz (500 ms), post-voz temprano (100 ms) y tardío (400 ms). La pausa oficial incluye todos los ceros de la referencia de sala. En MT se miden además bloques de 10 ms con potencia seca < 1e−7 y de sala > 1e−6 que siguen a un bloque seco activo (> 1e−4) a distancia de 1–10 o 11–50 bloques. Se promedian RMS por archivo con al menos un bloque elegible. Es un indicador con ruido y posible voz débil. Los WAV flotantes en audio incluyen entradas, referencias, VI y modelos sin normalización.

Para tiempos, un hilo en CPU 7, el primer p232 de calentamiento y otros nueve cronometrados con vaciado. RTF es tiempo de cálculo dividido por duración y xRT su inverso usando la mediana. La API streaming de VI se cronometra en CPU FP32. La calidad corresponde al render GPU indicado arriba. Usar *.timing.json para velocidad y *.cpu.json para paridad.

## Contrastes adicionales

Los cuatro primeros brazos se ejecutaron con train.py en f860c79. La versión ampliada reproduce su lógica y añade Room95. Para reanudar los estados originales de esos cuatro brazos se necesita el script de ese commit por la firma de recuperación. Las réplicas nuevas usan el script ampliado desde el inicio.

Room95 cambia conjuntamente tres factores. Usa α de 0,95, sustituye las 2.807 mezclas speech_noise antiguas reverberantes por su pista de sala aislada como limpio de identidad y añade en las mezclas nuevas con seco 1,5 log((1,01 − ρ²)/(0,01 + ρ²)). Aquí ρ es la correlación centrada entre salida y seco con 1e−8 añadido a las varianzas. El término favorece SI-SDR alta sin exigir escala o polaridad concretas. Dry85 usa literalmente el seco de v8, con su nivel anterior a la mezcla. Se distingue este contraste del barrido controlado T50/T70/T85.

fft.sh ensaya la primera DFT en FP64 con retorno inmediato a FP32. Si pasa los 65 archivos se conserva el grafo bajo el sufijo -fft64 y se repiten todas las mediciones sin cambiar el checkpoint. En la entrega, MANIFEST.json registra commit, versiones y hashes de todos los archivos salvo el manifiesto. source.tar.gz contiene el código versionado.

Protect continúa desde el paso 992 de T85. Repite 3.072 filas de entrenamiento con recortes nuevos sin repetición interna, en 192 lotes con cuatro pistas de sala aisladas de las mezclas antiguas reverberantes, dos limpios, cuatro ruidos, tres pausas y tres mezclas. Usa la misma pérdida de T50 y un AdamW nuevo, semilla 10104, subida lineal hasta 2e−7 en 16 pasos. En las pausas se elige un inicio aleatorio que las incluya enteras. protect.jsonl contiene las filas efectivas. Esta etapa se reinicia desde T85 si se interrumpe. Se evalúa el último paso.
