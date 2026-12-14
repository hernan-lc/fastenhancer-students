# Medium v9 a 48 kHz

## Reproducción y recuperación

Desde la revisión de MANIFEST.json en astra/student-v9 ejecutar `bash scripts/v9/run.sh`. Usa ~/nnnoiseless-train-venv y un directorio nuevo con fecha UTC. El comando reproduce la selección documentada. CUDA puede cambiar ligeramente el resultado. En la ejecución inicial se solaparon algunas validaciones y entrenamientos. Los tiempos por paso incluyen lectura, cálculo y contención, excluyen guardado y arranque. Las mediciones de RTF se hacen por separado.

Para continuar una réplica definir STUDENT_V9_OUT con el nombre de su directorio, cargar `source scripts/v9/env.sh` y retomar la etapa pendiente de run.sh. Por ejemplo, `python scripts/v9/train.py balanced 992 >> "$V/work/balanced.log"`. Cada 32 pasos se reemplaza atómicamente un estado .resume con modelo, AdamW, RNG CUDA, paso y hashes de código, inicialización y lista de recortes. El resumen conserva la última entrada de cada paso. Las filas y sus recortes son deterministas. El control con reinicio usa work/reset. Los pesos intermedios, fragmentos de evaluación y audios se regeneran con run.sh. Conservar los estados para continuar.

## Datos

Se comprueba el manifiesto dev de student-v8 y los SHA-256 de los controles heredados, incluidas las referencias de escucha y valid.jsonl. Los 15.872 registros de train.jsonl de v8 se reordenan con NumPy 9103. Los índices 0–7679 proceden de datasets/v2/distill_mixtures_train y 8192–16383 de artifacts/student-v3/work. Cada lectura verifica mezcla y teacher. Para habla con ruido se verifica también target_orig antiguo o el WAV estéreo de sala y voz seca en student-v8/targets. Este último se lee directamente y no se copia. En los registros antiguos la referencia espectral es target_orig. Para limpio se usa la propia mezcla y para ruido y silencio se usa cero. El control de solapamiento de entradas admite solo las 199 coincidencias de silencio ya auditadas por v8. No garantiza separación por locutor.

Recorte de 48.000 muestras por fila con inicio uniforme de 0 a 47.744 inclusive. En pausas se comienza 12.000 muestras antes de la pausa o al comienzo del archivo si queda menos margen. Se incluye toda la pausa. scripts/v3/generate.py anula la voz seca y aplica fundidos de 480 muestras a ambos lados antes de mezclar con la RIR. La referencia de sala es mezcla flotante menos ruido escalado. El teacher es la salida del aislador para la mezcla. pause_train.csv resume RMS promedio por archivo y pesos a ambos lados de los primeros 100 ms de pausa.

## Optimización

Medium directo en FP32 con BN fija, recurrentes en entrenamiento y alineación de streaming. AdamW nuevo por inicio, betas 0,9 y 0,99, decaimiento 0,01, norma limitada a 1, rechazo de no finitos. Lote 16, LR lineal hasta 2e−7 en 32 pasos y constante después. Ninguna interpolación ni ganancia al exportar.

* P es potencia de entrada más 1e−5. Salvo ruido y silencio se combina log(1 + MSE/(0,025 P)) de sala e imitación con pesos 0,61 y 0,39.
* Para habla mezclada se añade 0,8 veces la distancia coseno de raíces de magnitud STFT con suelo aditivo 1e−5 por cada ventana Hann de 512 y 2048, salto de un cuarto. Evita exigir fase seca con una RIR desconocida.
* En pausa, para cada bloque de 480 muestras, w = F/(F + potencia de sala), con F = 0,001 P + 1e−7. La energía E es la suma de salida al cuadrado por w dividida por el número de muestras de pausa. Se mantiene el denominador incluso si toda la pausa contiene cola. En ruido y silencio E es la potencia total de salida. Se añade 1,45 veces la suma de log(1 + E/(0,005 P + 1e−6)) y 45 (√(E + 1e−8) − 1e−4). El ajuste a sala y teacher sigue activo en pausas.
* En limpio se añade por ejemplo 2,5 max(0, log(0,95/(g + 0,05)))², con g igual a RMS de salida dividido por RMS de entrada, sumando 1e−8 a ambas potencias. Se activa por debajo de 0,9. El término temporal penaliza distorsión incluso con nivel correcto.

## Contrastes

Ambos inicios usan exactamente los mismos 2.048 primeros registros y 128 pasos. Se prolonga Balanced hasta completar los 992 pasos. En el control reset se toma el mismo lote de Balanced durante 128 pasos y se aplica el modelo sobre 32 mitades independientes de 24.000 muestras. Se concatenan antes de evaluar la misma pérdida. Como 24.000 es múltiplo del salto, la rejilla coincide. El contraste mide la continuidad de todo el modelo, incluidas las ventanas y convoluciones en la frontera. No aísla únicamente el estado recurrente.

Después de observar saturación se continúa desde Balanced-992 con AdamW nuevo durante 192 pasos, semilla 9104, LR hasta 3e−7 en 16 pasos. Cada lote contiene cuatro ruidos, cuatro pausas completas con posición aleatoria, seis mezclas y dos limpios. Se reutilizan 3.072 filas de entrenamiento con nuevos recortes sin repetición dentro de la etapa. Se suma por ejemplo 180 max(0, pico absoluto − 0,85)². La inferencia permanece intacta.

Head parte de Peaks-192. Se congela todo excepto la proyección compleja dec_post.3 y se usan los primeros 2.048 registros tras barajar train.jsonl con semilla 9105. La referencia es la predicción congelada de Peaks-192, reducida proporcionalmente solo para ejemplos de entrenamiento cuyo pico supera 0,89. Se minimiza MSE dividido por potencia de la predicción congelada más 1e−6, más 0,1 max(0, pico − 0,92)². AdamW con LR 4e−5 durante 128 pasos. En inferencia se usa el modelo estándar. El control medium-public-v9-run repite la medición de velocidad del Medium publicado en la misma máquina.

scripts/v8/screen.py usa PyTorch CUDA y 178 archivos, con 66 p232, 72 mezclas y 40 bordes, en lotes de tres con relleno. En screen, medium-spec-128 es la continuación v9, ref-medium-spec-128 el modelo v8. En metrics y en la raíz los candidatos nuevos llevan el prefijo medium-context-. El resto de controles mantiene sus nombres originales. El alias medium-balanced-v8 coincide con medium-guard-64.

## Validación

Se reutilizan scripts/v6 y su etiqueta de productor. Cada ejecución ONNX obtiene salto H y retardo D del grafo, inicializa las cachés por archivo, procesa ceil((L+D)/H) saltos incluyendo relleno de ceros y conserva L muestras a partir de D. Se comprueban finitud, silencio digital, reinicio exacto y prefijos de 6, 11 y 21 saltos. La paridad exige máximo absoluto inferior a 1e−3 y RMS inferior a 1e−5 por archivo frente a PyTorch alineado en 25 p232 y los 40 bordes. fft.sh usa doble precisión solo para la primera DFT, vuelve a FP32 y repite los controles y toda la validación si pasa el diagnóstico. No cambia los pesos.

Cada sesión ORT usa un hilo. Se mide RSS incremental en otro proceso. Para RTF se fija afinidad a CPU 7 y un hilo para OMP, MKL, OpenBLAS y ORT. Después de un p232 de calentamiento se cronometran otros nueve con vaciado incluido. Se usa el inverso de la mediana para velocidad. Los tiempos de los controles heredados proceden de v8.

metrics/summary.csv incluye SI-SDR centrado por archivo en 393 p232 y 72 mezclas con tres referencias, RMS en 40 bordes y 512 pares de imitación para los estudiantes. VI cubre los 505 archivos comunes. Se cuenta clipping desde módulo 1 y se exige cero en los 1.017 archivos nuevos. clean.csv calcula 20 log10(RMS salida / RMS referencia) y el resumen cuenta pérdidas superiores a 6 dB. pause_regions.csv separa los 500 ms previos y los primeros 100 y últimos 400 ms posteriores a la voz. La métrica oficial incluye todas las muestras donde la referencia de sala vale cero, también ceros aislados. Los WAV son flotantes a 48 kHz.

Para paired.json y paired.csv se resta la referencia al candidato. Se remuestrean archivos con reemplazo 5.000 veces con semilla 481 y se recalcula el percentil 5 en cada brazo. Los intervalos percentiles del 95 % son descriptivos tras la selección dev. En errores y residuales favorecen los valores negativos. screen/context-paired.json aplica el mismo método a los 178 archivos del control de contexto.

MANIFEST.json incluye versiones, revisión y hashes SHA-256 de todos los ficheros salvo el manifiesto. source.tar.gz contiene el árbol versionado. Para verificar la entrega original desde el repositorio usar `source scripts/v9/env.sh` y `python scripts/v9/audit.py` sin redefinir STUDENT_V9_OUT.

El alias medium-speech-v9 corresponde a medium-context-head-128 en tablas, audios y métricas. En el resumen se usan los RTF de *.timing.json. El campo rtf de *.cpu.json se obtuvo durante la comprobación de paridad y está afectado por otros procesos. El informe de la revisión describe los resultados originales. Una réplica debe contrastar sus propios resultados antes de utilizar el alias.
