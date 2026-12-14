# Factibilidad: FastEnhancer-student en Rust

Fecha: 2026-12-14. Alcance: análisis y prueba aislada; no es una implementación de producción ni se modificó nnnoiseless. Fuentes: `fastenhancer-iter2` commit `c432ae664235cda977b864f9f6e17e35c1be03ae`, `models/fastenhancer/default/model.py`, `functional/audio_modules.py` y `configs/fastenhancer_48khz/{t,b,s,m}.yaml`; [pesos publicados](https://github.com/hernan-lc/fastenhancer-students), commit `8cbc6d1d714916c5f2945852f3bf22f9963de46f`. El objetivo es el issue #12 de nnnoiseless; no se presupone que sus criterios concretos hayan sido verificados aquí.

**Conclusión:** el port especializado en Rust es técnicamente viable, pero su rendimiento en tiempo real y paridad completa no están demostrados. La atención por frecuencia y la síntesis streaming son trabajo sustancial. Recomiendo primero referencia `ort` de desarrollo, luego backend Rust puro especializado y opcional, con decisión de integración tras medir CPU y calidad. No prometer Medium en tiempo real hasta el benchmark. Para entregar funcionalidad antes, un backend `ort` opcional sería más rápido, pero añade runtime nativo cuando se activa; no cumple la premisa de Rust puro. Un híbrido útil es `ort` como oráculo de pruebas y Rust puro en producción, no ejecutar simultáneamente ambos en cada trama.

## Arquitectura y shapes

Notación B lote, T tramas, N=1024, H salto. El grafo publicado consume una trama mono por llamada, B=T=1, fp32. El `forward` de `ONNXModel` recibe espectro; el ONNX publicado envuelve análisis, red y síntesis, como demuestra su interfaz `wav_in` y sus dos DFT. El `Model` de entrenamiento usa STFT centrada con reflexión: no confundir sus bordes con el wrapper streaming publicado.

| Modelo | Parámetros publicados | C encoder | kernels encoder | bloques | C GRU/atención | F atención | cabezas × dimensión | H | estados GRU |
|---|---:|---:|---|---:|---:|---:|---|---:|---|
| tiny | 28.078 | 24 | 8,3,3 | 2 | 20 | 24 | 4×5 | 512 | 2×[1,24,20] |
| base | 101.078 | 48 | 8,3,3 | 3 | 36 | 36 | 4×9 | 512 | 3×[1,36,36] |
| small | 207.282 | 64 | 8,3,3,3 | 3 | 48 | 48 | 4×12 | 512 | 3×[1,48,48] |
| medium/mix90 | 516.147 | 96 | 8,3,3,3 | 4 | 72 | 72 | 4×18 | 320 | 4×[1,72,72] |

Los recuentos proceden del README publicado y no se han vuelto a contar independientemente. Tamaños ONNX medidos: 145.200, 440.602, 866.956 y 2.089.274 bytes respectivamente. Los cuatro medium publicados comparten arquitectura pero no pesos. El dimensionado siguiente se generaliza reemplazando C, D, F y cantidad de bloques por la tabla.

### Recorrido Medium por trama

1. `wav_in [1,320]`; concatenar estado de análisis `[1,704]` => `[1,1024]`, guardar últimas 704 muestras. Hann **periódica** `0,5−0,5 cos(2πn/1024)`; RFFT sin normalizar => `[1,513,1,2]`. Descartar Nyquist => `[1,512,1,2]`; compresión compleja `z * max(|z|,1e-5)^(-0,7)`.
2. Reordenar `[B*T,2,512]`. `StridedConv1d`: padding frecuencia 2 a cada lado, reordenar stride 4 en canales `[BT,8,129]`, conv k=2 => `[BT,96,128]`; equivale a conv frecuencia k=8, stride=4, pad=2 con disposición de pesos especial. BatchNorm inferencia y SiLU. Tres conv frecuencia k=3, stride=1, pad=1, 96→96, cada una BN+SiLU, todas `[BT,96,128]`; guardar las cuatro salidas para skips. **No son convoluciones temporales causales**: la causalidad temporal proviene de procesar tramas y GRU.
3. `rf_pre`: lineal sobre frecuencia 128→72, por canal => `[BT,96,72]`; conv 1×1 canales 96→72 + BN => `[BT,72,72]`; permutar a `[T,B,72,72]`.
4. Cuatro RNNFormer idénticos en shape. GRU unidireccional 72→72 sobre T, frecuencias tratadas como batch: entrada `[T,B*72,72]`, estado `[1,B*72,72]`, salida igual a entrada. Proyección lineal 72→72 + BN y residual. Primer bloque solamente suma embedding entrenable `[72,72]`. Atención por frecuencia para cada trama: QKV lineal 72→216 sin bias en modelo original; `[TB,4,72,18]` por Q/K/V, scores `[TB,4,72,72]`, softmax estable sobre clave, escala `1/sqrt(18)`, producto con V, concatenación `[TB,72,72]`; proyección 72→72 + BN y residual. No hay SiLU en este bloque (`post_act=false`), ni pre-norm/dropout en inferencia. BN de bloque eps 1e-5. El embedding se suma antes del residual de atención y solo en bloque 0.
5. `rf_post`: lineal sobre frecuencia 72→128, luego conv 1×1 72→96 + BN => `[BT,96,128]`. Tres pasos decoder: concatenar skip `[BT,192,128]`; conv 1×1 192→96 + BN + SiLU, luego conv k=3 pad=1 96→96 + BN + SiLU => `[BT,96,128]`. No hay suma residual general (`resnet=false`).
6. Concatenar último skip => `[BT,192,128]`, conv 1×1 192→96 + BN + SiLU; conv transpuesta frecuencia 96→2, k=8, stride=4, pad=2 => `[BT,2,512]`. Máscara compleja sin activación (`mask=null`); multiplicar espectro comprimido complejo y descomprimir `z*|z|^(1/0,3−1)`. Restaurar Nyquist cero => `[1,513,1,2]`.
7. IRFFT 1024, ventana de síntesis Hann dividida por suma periódica de Hann² de ventanas solapadas; sumar cache síntesis `[1,704]`, emitir 320 muestras y guardar últimas 704. Dos caches de audio + cuatro GRU => 22.144 floats = 88.576 bytes por flujo, sin buffers temporales.

BN eval usa media/varianza móviles y gamma/beta; las BN exteriores usan eps PyTorch por defecto (1e-5). El exportador puede plegar BN en conv/lineal y materializar weight normalization: usar exactamente los tensores exportados, sin aplicar normalización dos veces. El GRU ONNX tiene `linear_before_reset=1`, orden puertas ONNX z,r,h; PyTorch usa r,z,n. Bias de entrada y recurrente se mantienen separados, especialmente en puerta candidata. La transposición del encoder reordena stride y canal: no copiar ciegamente el tensor como conv estándar. El peso de la última transpuesta incorpora normalización y escala una vez exportado.

El wrapper de referencia descarta 704 muestras iniciales en Medium y vacía con ceros al final; tiny/base/small descartan 512. H=320 equivale a 6,67 ms; H=512 a 10,67 ms. El retardo de alineación de muestra es 704/48k=14,67 ms o 512/48k=10,67 ms; la latencia de entrega por bloques depende de la posición en la trama y scheduling, y puede acercarse a 1024/48k=21,33 ms. No confundir con lookahead neural adicional. `nnnoiseless` usa normalmente frames de 480 muestras: adaptar con FIFO, sin truncar ni reiniciar estado, y medir latencia extremo a extremo.

## Prueba realizada

En `prototipo/`: `extraer.py` abre `mix90.onnx`, añade salidas intermedias al grafo y ejecuta ORT 1.32.0 CPU de un hilo con entrada y estados deterministas no nulos. Exporta entrada, W, R, B y estado de la primera GRU a un formato f32 little-endian simple; `gru.rs` los carga y calcula una trama para las 72 bandas, con kernel Rust escalar sin crates ni runtime nativo. El tensor y el estado final de ORT son idénticos para T=1. SHA-256 ONNX `5ccb219e92ca15ec3226d8f89745ef89f4c2abc4bf71465c1fd123ec9bf8b7e6`. Resultado medido en 5.184 valores: **max abs 0,000000477; RMSE 0,000000047**, tolerancia de prueba max < 1e-5. Esto verifica una única GRU con una única entrada, no el modelo completo, ni muchas tramas, ni rendimiento, ni calidad de audio. La lectura de ONNX corresponde al extractor Python/ORT; Rust carga sus tensores exportados, no parsea ONNX ni `.pth`. Los datos de prueba contienen pesos derivados publicados MIT.

Reproducir desde `prototipo/`, con Python que tenga `onnx`, `onnxruntime`, `numpy`, y copia del ONNX:

```sh
python extraer.py /ruta/a/mix90.onnx
rustc --edition=2021 -O gru.rs -o gru
./gru gru.bin referencia.bin
```

Se incluyen `gru.bin` y `referencia.bin` para reproducir la prueba Rust sin Python. El extractor modifica solo el grafo en memoria. No se han probado `.pth`, las otras GRU ni formas generales.

## Implementación y esfuerzo

Estimación de una persona con experiencia en DSP/Rust, días laborables efectivos; LOC es código aproximado incluyendo pruebas pertinentes, no compromiso. Rangos contienen incertidumbre, no se suman de forma estadística. No incluyen reentrenamiento.

| Componente | Kernel/trabajo | LOC aprox. | Días |
|---|---|---:|---:|
| Contrato y conversión reproducible | extraer ONNX, nombres/shapes/versiones, fusión, hashes/licencias, formato validado | 400–800 | 4–7 |
| Tensores y operaciones | layouts, affine, activaciones, softmax estable, buffers | 300–600 | 3–5 |
| Conv frecuencia | strided reordenada, k3, 1×1, transpuesta, skips; SIMD posterior | 500–900 | 5–9 |
| GRU temporal | puertas, bias, estado, múltiples tramas y unidades; prueba inicial ya disponible | 250–450 | 3–5 |
| Atención | QKV, matrices, softmax, PE y residual | 300–550 | 3–6 |
| STFT/ISTFT | FFT, Hann, overlap-add, límites, vaciado | 350–650 | 4–7 |
| Integración streaming | FIFO 320/480 o 512/480, reset, silencio y errores | 350–650 | 4–7 |
| Paridad/audio/CI | oráculo intermedio, tolerancias, señal larga, calidad, sistemas | 700–1300 | 7–12 |
| Perfilado/optimización | CPU x86/ARM, memoria, asignaciones, p95, SIMD | 400–1000 | 7–15 |
| **Total orientativo** | solapamientos y revisión incluidos | **3.550–6.900** | **40–73 días** |

Restante desde este prototipo: aproximadamente 39–72 días; la medición aislada reduce poco la incertidumbre. Un primer forward escalar sin requisitos de rendimiento podría estar en 15–25 días, condicionado a formato/exportación estable; producto real requiere el resto. `ndarray` facilita prototipo si se usa sin backend BLAS nativo; comprobar features transitivas y costes de copias. `rustfft` es [Rust puro y ofrece SIMD](https://docs.rs/rustfft/latest/rustfft/); `nnnoiseless` ya depende de `realfft`, que permite reutilizar FFT real y buffers. Pureza aquí significa sin runtime C/C++ externo, no ausencia de dependencias Cargo. Para despliegue, slices planos con buffers preasignados pueden ser más adecuados que operaciones genéricas; validar con perfilado. Un lector ONNX general en runtime no es necesario: conversión offline y formato binario versionado, con longitud, dimensiones y checksum, evitan un intérprete genérico. No cargar pickle `.pth` no confiable.

## Alternativa ORT y plataformas

[`ort`](https://docs.rs/ort/latest/ort/) es binding Rust de ONNX Runtime, no un motor Rust puro. Feature opt-in permitiría conservar el crate base puro, pero el consumidor que active esa feature debe distribuir o enlazar ORT; carga dinámica difiere la dependencia, no la elimina. ORT permite [compilaciones reducidas](https://onnxruntime.ai/docs/build/custom.html), sujetas a soportar todos los operadores y opset del grafo, especialmente DFT y GRU. Linux/macOS/Windows y móviles requieren comprobar cada combinación concreta de versión, arquitectura y proveedor; WASM y cross-compilation requieren estrategia propia, no asumir equivalencia. El tamaño incremental exacto del binario y RAM de `ort` no se midió: puede superar ampliamente los ~2 MB del modelo; medir builds dinámica/estática y reducida en cada destino. El README de los pesos publica para Medium RTF ~0,31 y ~12 MB RAM en Xeon 8259CL con ORT, un hilo: son cifras de sus autores, no medidas aquí ni extrapolables a Rust escalar.

| Ruta | Ventaja | Coste y riesgo |
|---|---|---|
| Rust especializado | sin runtime nativo; control de estado y distribución | 40–73 días, mantenimiento de kernels y riesgo CPU/paridad |
| `ort` opcional | paridad y entrega inicial más rápidas, estimación 5–10 días más CI por plataforma | dependencia C/C++, empaquetado, tamaño, compatibilidad, versiones |
| Híbrido de desarrollo | oráculo ORT más backend puro en release | mantener conversor y pruebas diferenciales; no elimina trabajo Rust |

## Riesgos y plan para #12

1. **Fijar contrato:** elegir `mix90` inicial, validar hashes, licencias MIT/atribuciones, opset y estado, versiones y plataformas. Entregable: fixtures reproducibles y criterios acordados.
2. **Oráculo diferencial:** registrar salidas de cada etapa, incluyendo bins complejos, cuatro GRU y cachés de análisis/síntesis; estímulos impulso, silencio, ruido, seno, estados no nulos y señales reales. Comprobar varias tramas y reinicio. Proponer max abs 1e-4 para capas y 1e-3 audio como metas iniciales, ajustables con evidencia, además de RMSE y error relativo; no presentarlas como resultados actuales.
3. **Forward fp32:** conversor con inventario y checksum, conv/affine/GRU/atención con buffers; comparar cada etapa y salida espectral. Medir deriva prolongada y no finitos.
4. **Streaming:** FFT/OLA con estados exactos, diferentes longitudes y chunking 320/480/512, vaciado y alineación; comparar audio y estados contra ONNX. Evaluar silencio exacto y bordes frente a wrapper de referencia.
5. **Rendimiento/calidad:** pruebas release 1 hilo en x86-64 y ARM64 objetivo, RTF mediana/p95/p99, duración, memoria, asignaciones en callback, carga y latencia; comparar baseline ORT bajo condiciones iguales. Escuchar y calcular métricas del corpus con licencias apropiadas. Objetivo orientativo RTF p95 < 1 con margen acordado para la máquina mínima; no suponer que se cumple.
6. **Integración opt-in:** API y elección explícita de modelo, licencias y distribución de pesos, CI, pruebas de reset, entrada, plataformas y WASM solo si se soporta. Aceptar Medium únicamente tras paridad, calidad y presupuesto medidos. Si falla tiempo real, optimizar o limitar inicialmente a tiny/base, no cambiar el modelo silenciosamente.

Riesgos principales: coste cuadrático de atención en F, errores por reordenación de conv/GRU y fusión, divergencia acumulada recurrente, diferencias de bordes y latencia del STFT centrado frente al streaming, exceso de CPU bajo carga, formatos y pesos cambiantes, regresiones de calidad y licencias de distribución. Mantener snapshots identificados por hash y evaluar precisión y rendimiento en cada plataforma.
