# Reproducción de FastEnhancer v12

Desde la raíz de la rama astra/student-v12, en el commit del manifiesto, ejecutar `bash scripts/v12/run.sh`. Se usa ~/nnnoiseless-train-venv. La réplica crea ~/artifacts/student-v12-FECHA. Para reanudar en el mismo destino exportar STUDENT_V12_OUT con el nombre de ese directorio. Para etapas individuales cargar `source scripts/v12/env.sh` después de exportarlo. Sin variable, env.sh apunta a student-v12. Se necesita una GPU CUDA para entrenar y el núcleo lógico 7 para los tiempos. No se usa el conjunto de prueba.

## Procedencia

inherit.py fija el SHA-256 del manifiesto v11 y verifica valid.jsonl, los índices de entrenamiento y de objetivos, las métricas, los audios y el estado de continuación Medium. inherited.json distingue ficheros copiados y dependencias externas. Las referencias Small v5, Speech v9 (medium-context-head-128), VI y los dos directos v11 se leen de esa evaluación. El teacher de dev corresponde al streaming GPU heredado. La entrada de Large es ~/artifacts/fastenhancer/ckpt/large/00500.pth, SHA-256 e0f5d61219a7ace130015f137a2403436e51a4137561a2e44f73f5637df2de51.

train.py abre train.jsonl de v11 en orden, con los mismos inicios de recorte de semilla 10103. Son 7.680 ejemplos antiguos y 8.192 nuevos de un segundo a 48 kHz. v9.example verifica los hashes de mezclas, teacher y referencias originales. v11.corrected verifica los 8.897 WAV FLOAT de student-v11/targets por SHA-256 al leerlos en su ubicación original. alignment.jsonl y legacy.jsonl dan los hashes. No se escribe ni se crea ningún enlace dentro de v11. La ventana ±96 muestras conserva la posición temporal del máximo absoluto de la RIR y la ganancia de la mezcla. PIPELINE-V11.md detalla la reconstrucción.

## Ajuste

Una pasada sin selección intermedia. El intento con lote 16 falló antes de la primera actualización y queda en work/train16.err. Para reproducir la ejecución válida se usan directamente dos microlotes de 8 por paso. Se acumula media pérdida de cada uno antes de recortar la norma a 1 y actualizar AdamW una sola vez. Son 1.984 microlotes y 992 pasos, con las mismas fronteras de actualización de v11. FP32, BN fija, recurrentes en entrenamiento, betas 0,9 y 0,99, decaimiento 0,01 y LR lineal hasta 2e−7 en 32 pasos y constante después. Los estados de reanudación guardan optimizador y RNG CUDA cada 32 pasos. Las medidas de tiempo incluyen lectura y sincronización CUDA y excluyen guardado. metrics/training.json suma el último registro de cada paso.

La función objective de v10 conserva 85 % teacher y 15 % sala, penalizaciones de silencio, pausa, nivel limpio, exceso sobre teacher y pico. Peso temporal directo 0,5 en las 6.090 mezclas nuevas de voz con ruido o pausa. Peso espectral 2,4 por escala a 512 y 2048 en las mezclas aplicables de ambos orígenes. Identidad en limpio y cero en ruido y silencio. Inferencia sin limitador ni ganancia fija.

## Streaming y control numérico

scripts/stream_reference.py ya calcula el desplazamiento N/2−H del STFT centrado con relleno constante. Para Large son 312 muestras a la izquierda y 512 a la derecha. La primera ventana empieza en −824. Se recorta desde 312 y se mantiene la longitud de entrada. Stream toma H=200 y D=824 del grafo, procesa ceil((L+D)/H) saltos con vaciado de ceros y devuelve L muestras desde D. tests/test_student_v12.py comprueba también el último salto, gradientes de recorte y acumulación del objetivo.

validate.sh exporta con Dynamo y onnxsim mediante v6/convert.py. Dado el diagnóstico numérico de Large de v8, aplica v8.precision.double_fft a los dos Large antes de evaluarlos. Solo la primera DFT usa doble precisión y vuelve a FP32. v6/check.py exige grafo válido, silencio, reinicio, prefijos de 6, 11 y 21 saltos y paridad PyTorch en 25 p232 y 40 bordes completos. Umbrales por archivo de 1e−3 absoluto y 1e−5 RMS, ambos estrictos. Los cinco procesos de v6/measure.py validan hashes de entradas y referencias. Cada sesión ORT usa un hilo. fit.py mide además los 179 ejemplos reverberantes auditados en v11 con el mismo criterio de pérdida y SI-SDR contra directo. Es una comprobación de ajuste dentro de entrenamiento.

## Estadística

Se evalúan 393 p232, 72 mezclas MT, 40 bordes y 512 pares de imitación. VI cubre los 505 comunes. SI-SDR centrada por archivo sin búsqueda de retardo. regions.py de v10 mide los 500 ms previos y dos ventanas tras el corte en 12 pausas. En MT se usan bloques de 10 ms con potencia seca inferior a 1e−7 y de sala superior a 1e−6, a 1–10 y 11–50 bloques del último seco activo por encima de 1e−4. Se promedia el RMS por archivo y, por separado, su cuadrado.

compare.py usa los lectores v10 y v11. paired.json incluye contrastes frente a Speech v9 y VI y los inicios propios. effects.json contiene cambios por tamaño y diferencias de cambios. Se restan primero las medidas del mismo archivo y se remuestrean archivos con reemplazo 5.000 veces con semilla 481. Para p5 se recalculan ambos percentiles por remuestra. Los intervalos percentiles del 95 % no incluyen variación entre entrenamientos. Los tiempos comparables están en metrics/timing.json, con una sola CPU lógica, un p232 de calentamiento y los nueve siguientes, sin lectura ni carga de sesión y con vaciado. Los archivos individuales conservan los tiempos de cada validación original.

sensitivity.py guarda los 72 contrastes en dry.csv. Compara además la mediana de los cambios por archivo, los extremos de la media dejando fuera un archivo cada vez y la media tras retirar siete cambios de cada extremo. Estas comprobaciones descriptivas mantienen intacta la comparación principal. Para el efecto propio, effects.json usa la misma secuencia de remuestreo que v11.compare para cada contraste. paired.json sigue el generador secuencial de v4.stats para todas las métricas. Por eso pueden variar ligeramente los extremos del intervalo.

## Segunda época y comprobación del paquete

Una vez terminada la comparación de los tres tamaños, ejecutar `bash scripts/v12/extend.sh` con el mismo STUDENT_V12_OUT. Se vuelve a usar el orden y los recortes de la primera época. Se parte de work/medium-direct.resume de v11 con los momentos AdamW y el estado RNG del paso 992. LR constante de 2e−7, 992 actualizaciones adicionales de lote 16. Se registra solo el coste adicional en la fila 1984. El exportador prueba primero FP32 para Medium y repite con la primera DFT en doble precisión si falla la paridad. Se repiten los tiempos de los cinco grafos tras finalizar la evaluación.

Con el entorno cargado ejecutar `python -m unittest discover -s tests -v >"$V/tests.log" 2>&1`. Para empaquetar desde un árbol limpio en astra/student-v12 usar `python scripts/v12/bundle.py`. MANIFEST.json identifica el commit, las versiones, el checkpoint fuente y los SHA-256 de los demás ficheros. El informe versionado describe la ejecución original. Las métricas y tiempos de las réplicas pueden variar por CUDA y carga de la máquina.
