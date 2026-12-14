# FastEnhancer v6 · 48 kHz mono

## Ejecución

Desde la raíz de un checkout limpio de la revisión de MANIFEST.json en astra/student-v6, ejecutar `bash scripts/v6/run.sh`. Crea un directorio nuevo y fechado en ~/artifacts. Para fijar el nombre se puede definir STUDENT_V6_OUT=student-v6-replica. El lanzador falla si existe el destino. El archivo source.tar.gz conserva el código de la revisión. INFORME.md describe la ejecución original. El lanzador reproduce una lista fija de controles y candidatos, sin seleccionar automáticamente.

Se necesitan los dos entornos locales existentes, ~/nnnoiseless-train-venv y ~/repos/voice-isolator/.venv, los datos y checkpoints originales, una GPU CUDA con capacidad equivalente a la T4 y el núcleo lógico 7 disponible para el cronometraje. La ejecución deshabilita bytecode y limita OMP, MKL, OpenBLAS y ORT a un hilo por proceso. Los procesos independientes se reparten clips durante la validación. No se cambia CUDA. Los tiempos y los resultados de los kernels CUDA pueden variar.

## Procedencia y particiones

* inputs.json fija los SHA-256 de los cinco modelos fuente, teacher, manifiestos de train y validación. audit.py verifica los archivos heredados contra el manifiesto v5 fijado. Tiny, Base y Small conservan exactamente los dos binarios v5. Medium y Large guardan solo el estado del modelo de 00500.pth y se comprueba cada tensor al empaquetar. Arquitecturas en configs/fastenhancer_48khz, inicial del tamaño en minúscula.
* valid.jsonl enumera los archivos y hashes de todas las señales. Se usan p232 dev (393), generated_mt/valid (72 con SNR), generated_edges/valid (12 por caso y 4 silencios) y distill_mixtures_train/valid_teacher (512). Las rutas se resuelven con la lista de directorios de scripts/v3/common.py. Todos los estudiantes procesan todas las muestras originales una vez por evaluación.
* teacher.py ejecuta denoiser_realtime en modo streaming CUDA fp16 sobre los primeros tres grupos, por lotes de hasta 16 ordenados por duración, con repetición fp32 si hay valores no finitos. Guarda la salida flotante sin limitador externo. La suite adicional de 512 mide semejanza con etiquetas históricas y queda fuera del contraste directo con Voice Isolator.
* Para entrenamiento, scripts/v4/pairs.py concatena train_noisy y train_clean (índices 0–7679) y student-v3/work/noisy y teacher (8192–16383). train.jsonl contiene los primeros 2048 registros de una permutación NumPy default_rng(6081) con los hashes de entrada y etiqueta, comprobados al leer. Large usa los primeros 768. Nunca se entrena sobre dev o valid.

## Contrato de streaming

Los grafos son estáticos por tamaño. El consumidor deduce H de wav_in y D de cache_in_0. Con N=1024, D=N−H. Se inicializan todas las cachés a cero al inicio de cada archivo. Por cada H muestras se entrega wav_in [1,H] float32 y se realimentan todas las cachés en orden. Para longitud L, completar con ceros hasta ceil((L+D)/H) llamadas, concatenar y extraer [D,D+L). El retardo en muestras no incluye captura del bloque, cómputo ni transporte. No se redondea D a saltos. En vivo, tras k bloques se pueden consumir max(0,kH−D) muestras.

En PyTorch se usa el mismo origen de trama, con padding constante. La STFT centrada añade N/2 a la izquierda, por lo que stream_reference.aligned antepone N/2−H ceros adicionales, añade N/2 a la derecha y recorta la salida desde N/2−H. Esto incluye el solapamiento de las últimas ventanas incluso con L no divisible por H. Para truncamiento opcional el lector v3 acepta el hop del grafo. v6 conserva L. Los tests de identidad recorren todas las fases del último bloque y comprueban el origen de las tramas.

## Ajuste y criba

Semilla PyTorch 6081. Partir del publicado en fp32 con estadísticas BN fijas, recurrentes en modo entrenamiento y todos los parámetros entrenables. Primeras 48 000 muestras de cada par. Objetivo de Voice Isolator en mezclas, señal de entrada en clean_only, cero en noise_only y silencio, y cero dentro de la pausa anotada en pause_mix. Se promedia por lote el error cuadrático medio temporal por clip dividido por la potencia de entrada más 1e−5. AdamW, tasa 4e−5, betas 0,9 y 0,99, decaimiento 0,01, norma limitada a 1. Lote 16, dividido en cuatro microlotes para Large. Se exige norma finita y estados finitos.

Se guardan pasos 16 y 48 y también 128 en Medium, con estado del optimizador y RNG CUDA. Para continuar en el mismo destino, exportar STUDENT_V6_OUT con el nombre existente, ejecutar `source scripts/v6/env.sh` y `python scripts/v6/adapt.py medium large`. Los estados .resume se sustituyen de forma atómica. Los fragmentos de métricas en work se escriben línea por línea. Para repetir un fragmento usar `python scripts/v6/measure.py large 4 0` y para consolidar los cuatro ejecutar `python scripts/v6/measure.py large 4 -1`.

blend.py interpola linealmente desde Medium publicado hacia el paso 128 con fracciones 1/8, 1/4 y 1/2, conservando tensores idénticos. En screen se guardan medidas PyTorch GPU de los 505 clips, ordenados por duración, lotes de 8 en Medium, 4 en interpolaciones y 2 en Large. Las cifras de despliegue en metrics proceden exclusivamente de ONNX CPU para los cinco estudiantes y las dos interpolaciones validadas al 12,5 % y 50 %. Los modelos de estas dos variantes se trasladan a work al empaquetar. Se prioriza una mejora de p232 y p5 compatible con la preservación, residual, pausas y coste de cada rol. No se asignan pesos a posteriori a una puntuación compuesta.

## Verificaciones

SI-SDR centrado en dB, media por archivo y percentil 5 entre archivos. En imitación se excluyen solo del SI-SDR referencias con RMS ≤0,001. En bordes se mide RMS del error, y en pausas RMS de salida sobre muestras con referencia exactamente cero. Se cuentan muestras de módulo ≥1 antes de cualquier limitación externa. El campo clean_below_minus6 cuenta pérdidas de RMS superiores a 6 dB sobre los 12 clean_only.

paired.json resta segundo modelo al primero, 5000 remuestreos de archivos pareados con semilla 481 e intervalos percentiles del 95 %. El p5 se recalcula por brazo. En RMS gana el menor valor. Estos intervalos son descriptivos de dev tras selección.

check.py verifica ONNX, repetición bit a bit tras silencio y reinicio, prefijos de 6, 11 y 21 saltos, finitud y paridad en 25 p232 y 40 bordes. El campo strict_parity exige máximo <1e−3 y RMS <1e−5 por archivo. Si falla se conserva el resultado y se avisa. diagnose.py compara además el peor archivo por RMS de Large con PyTorch en llamadas de un salto. phase.py mide por separado, sin elegir pesos, el efecto del relleno centrado y de la rejilla causal con cada p232 truncado al múltiplo inferior del hop, en PyTorch CUDA fp32. RSS incremental en proceso aparte desde antes de abrir ORT hasta después de p232_001. Los tiempos de cpu.json incluyen contención de otras tareas. Para comparar usar timing.json, con afinidad a CPU 7, p232_001 de calentamiento y los nueve archivos siguientes en orden léxico, incluyendo bucle Python, vaciado y comprobación de finitud, excluyendo lectura y carga de sesión.

MANIFEST.json contiene tamaños y hashes de los archivos de la entrega salvo el propio manifiesto. bundle.py vuelve a leerlos y comprueba su integridad. Los WAV de audio son float32 sin normalizar y comparten los cinco casos de check.py. Las predicciones y checkpoints intermedios en work son para auditoría.

clean.py vuelve a procesar los 12 clean_only de validación en cada grafo. Verifica igualdad exacta de entrada y referencia, retiene los WAV float32 en clean-audit y registra RIR, ganancia de nivel, correlación y error en metrics/clean.csv. Las dos variantes validadas conservan el prefijo medium-div8 o medium-div2 en audio y métricas. El manifiesto enlaza sus binarios en work. Los registros de la ejecución original incluyen el intento interrumpido de train.log y la interrupción del control inicial en check.log. Los registros de ajuste por tamaño y la repetición de controles completan esas etapas. En una repetición limpia se ejecutan directamente las etapas corregidas.

En el entorno del teacher se usaron Python 3.11.18, torch 2.11.0+cu130 y NumPy 2.4.6. La revisión local de voice-isolator era 888c4d4c8a74d7edd8ae9973e21de989060d0b3e. El SHA-256 de src/inworld/voice_isolation/isolator.py era 7680c445971d8d8c937d4327cfdba1ad79a78eebe08a90b9e1af4d0da91c83e9.
