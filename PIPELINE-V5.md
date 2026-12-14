# Estudiante FastEnhancer v5 a 48 kHz

Ejecutar `bash scripts/v5/run.sh` desde la raíz de la revisión de MANIFEST.json, en la máquina de desarrollo con el entorno existente nnnoiseless-train-venv, T4 y CPU 7 libre. Genera un directorio nuevo y fechado en ~/artifacts. Se puede fijar STUDENT_V5_OUT a un nombre nuevo con prefijo student-v5-. El informe empaquetado describe la ejecución original. Los tiempos y el ajuste CUDA pueden variar al repetir. La lista corta es fija para poder reproducir las comparaciones. El lanzador no toma decisiones de adopción.

## Datos y controles

Se fija el SHA-256 del manifiesto v4 y se comprueba cada checkpoint fuente antes de cargarlo. Se vuelven a calcular los hashes de las señales de validación incluidas en valid.jsonl de v4. Se enlazan los resultados streaming previos para v2, v3, v4 y Small publicado. Tiny y Base publicados se exportan desde los pesos convertidos en v4 y se miden de nuevo. Los enlaces absolutos requieren conservar los artefactos anteriores. Los YAML aportan la arquitectura.

Los dos manifiestos old y new de v3 se contrastan con audit.json de v4. El orden es el de scripts/v4/pairs.py, índices 0–7679 y 8192–16383. Se comprueban ambos SHA-256 de cada par seleccionado antes de leer la señal. La etiqueta solo se usa para verificar su hash. Los archivos uniform.json y balanced.json registran el orden exacto de índices y hashes. Primeras 49.152 muestras de entrada, 16 lotes de 32, sin aumento. NumPy default_rng(935) reiniciado para cada distribución, muestreo sin reemplazo.

| Muestra | speech_noise | clean_only | noise_only | pause_mix | silence |
|---|---:|---:|---:|---:|---:|
| Uniforme sobre pares | 360 | 54 | 50 | 35 | 13 |
| Estratificada por caso | 103 | 102 | 102 | 103 | 102 |

Se sortean los estratos en orden lexicográfico y se barajan juntos. En la ejecución inicial se probó también una estratificación de 100 por caso con 20 lotes de 25. Para controlar ese factor se repitió la rama con el mismo tamaño y número de lotes que la uniforme. Las cifras estratificadas válidas son las de matched.log y screen/metrics. El lanzador reproduce directamente la comparación igualada.

## Transformaciones

Para A, B y fracción f se usa torch.lerp(A,B,f) en todos los tensores de la región indicada. En parámetros se omiten medias, varianzas y contadores. En estadísticas solo se tocan running_mean y running_var. El resto se conserva desde A. Los prefijos enc, rf y dec incluyen proyecciones. No hay mezcla de salidas en despliegue.

* **Tiny** parte de tiny-rf50. half-enc y half-enc75 usan 50 % hacia tiny-shift-enc y tiny-shift-enc75 respectivamente. rfplus mueve RF 25 % hacia v3, dec10 mueve el decodificador 10 %. combo combina 40 % hacia shift-enc75 con 8 % posterior del decodificador hacia v3. Se mantienen los buffers v2.
* **Base** aplica a v2 la diferencia de parámetros de base-rf a escalas 0,5, 0,75, 1 y 1,25. Para el contraste BN se reinician todas las BN de base-rf con media acumulativa, sin gradientes y el resto en evaluación. Se transfiere 10 % de las estadísticas nuevas a una región por vez. proj, first y last vuelven a mitad de camino hacia v2 en rf_pre y rf_post juntos, rf_block.0 o rf_block.2 respectivamente.
* **Ajuste Base** tras fallar la búsqueda anterior. Semilla 481, fp32, solo parámetros RF, BN fijas, recurrentes en entrenamiento. AdamW 5e−6 con β (0,9, 0,99), decaimiento 0,01 y límite de norma 1. Se promedia el MSE temporal por clip dividido por potencia de entrada más 1e−5. En ruido y silencio el objetivo es cero, en pause_mix se anula solo [a,b) dentro del recorte. En las demás muestras se usa la predicción congelada de v2 desde scale75 durante 16 y 32 pasos (dos pasadas uniformes). En local se empieza en base-rf y se ancla a 75 % de su salida y 25 % de la v2 durante 16 pasos uniformes. **base-comp** restaura después 20 % hacia v2 de los parámetros del último bloque RF para compensar la pérdida de early. Los buffers siguen en v2.
* **Small** parte de small-cal-enc. back25 restaura 25 % de las estadísticas enc hacia v3. front restaura encoder.2 completo, deep restaura enc_pre y mid restaura 50 % de encoder.1. cross añade a back25 un 25 % de estadísticas RF hacia small-a4-partial50. dec interpola 25 % del decodificador desde el control hacia partial50. Las dos extrapolaciones front-rf y **front-dec** parten de front y se alejan de partial50 con f = −0,125 en RF o −0,5 en dec. Se verifican las varianzas positivas. small-cal-nodec se reutiliza directamente de v4.

## Evaluación

Se emplean scripts/v3/eval.py y scripts/v4/stream.py. Criba GPU de 537 clips por estado, con los 393 p232, los 72 multiobjetivo, los 40 bordes y uno de cada 16 pares de imitación ordenados por duración. En streaming se incluyen los 512 pares de imitación. Cada archivo inicia las cachés a cero. Se trunca a saltos de 512 muestras, se añade un salto de ceros y se descarta la primera salida. Retardo de un salto, 10,67 ms más captura y cómputo. Audio flotante sin normalización ni limitador.

SI-SDR centrado en dB con media por archivo. p5 es el percentil 5 de salida en p232. En multiobjetivo se usan las referencias preserve, early y dry. En imitación solo el SI-SDR excluye referencias con RMS ≤0,001. En bordes se usa el RMS del error en voz limpia y en ruido solo. El residual de pausa usa la salida donde la referencia vale exactamente cero. Se cuentan muestras de módulo ≥1 y se exige pico <1,25, finitud y cero exacto en silencio.

scripts/v4/stats.py remuestrea archivos pareados 5.000 veces con semilla 481 e intervalos percentiles del 95 %. Se resta la referencia al candidato. Para p5 se recalculan ambos percentiles por remuestreo. Los intervalos son descriptivos tras selección, sin corrección por búsqueda. Un único hablante en p232 y doce archivos por borde salvo cuatro silencios limitan la inferencia.

El banco CPU v3 calcula paridad en 25 p232 y 40 bordes y RTF mediano de los 24 p232 posteriores al calentamiento con un hilo ORT, incluido el bucle Python. RSS incremental en proceso aparte hasta procesar p232_001. Se comprueban igualdad de parámetros desplegados, cachés, recuento de operadores y dimensiones de inicializadores frente a v4, error máximo <1e−4 y velocidad >3×. Se repite una señal después de silencio y se comparan tres prefijos salvo el salto de vaciado. Los ejemplos WAV flotantes emplean los cinco casos fijos de scripts/v4/package.py.
