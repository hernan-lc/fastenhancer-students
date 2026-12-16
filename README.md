# FastEnhancer Students — pesos publicados

Modelos ligeros de reducción de ruido y eliminación de reverberación en streaming a 48 kHz, entrenados sobre la arquitectura [FastEnhancer](https://github.com/aask1357/fastenhancer) (MIT) usando [Inworld Voice Isolator](https://github.com/inworld-ai/voice-isolator) (Apache-2.0) como referencia/maestro de destilación.

## Modelos

Escalera completa de tamaños, todos streaming causal a 48 kHz con estado explícito, latencia algorítmica máxima ~21 ms y silencio digital exacto:

| Archivo | Parámetros | Tamaño ONNX | Calidad | Coste CPU (1 hilo) | Uso recomendado |
|---|---:|---:|---|---:|---|
| `tiny.onnx` / `tiny.pth` | 28.078 | 142 KB | buena en ruido ligero-medio | **21,5× tiempo real** | dispositivos muy limitados, muchas instancias paralelas |
| `base.onnx` / `base.pth` | 101.078 | 430 KB | equilibrada general | **14,0× tiempo real** | preset equilibrado de bajo coste |
| `small.onnx` / `small.pth` | 207.282 | 847 KB | muy buena en ruido | **10,2× tiempo real** | mejor calidad por debajo del medio MB |
| **`tono9.onnx` / `tono9.pth`** | 516.147 | 2,0 MB | **la mejor (v1.4): cierra las brechas de pausas y dry frente a VI — pausas 59% mejores que VI, cola 0,32× la de VI, dry en mezcla empata a VI, cero clipping** | **~2,5× tiempo real** | **recomendado por defecto** |
| **`duo/i10.onnx` / `duo/i10.pth`** | 516.147 | 2,0 MB | **v1.5 duo: aislamiento de locutor — en benchmark real reduce voces de fondo 87% y mejora WER 11,5 pts vs crudo; borrados casi nivel crudo** | **~2,5× tiempo real** | **llamadas/reuniones con hablantes compitiendo (call center, oficina)** |
| `duo/rb50.onnx` / `duo/rb50.pth` | 516.147 | 2,0 MB | alternativa duo: mejor WER real (29,1%) y menos fondo (7,4/min), algo más de borrados | ~2,5× tiempo real | mismo uso, si prima WER |
| `sala75.onnx` / `sala75.pth` | 516.147 | 2,0 MB | v1.3: supera a Voice Isolator streaming en p257 (+0,172 dB), cola 0,44× la de VI, voz en sala −0,9 dB casi igual que VI, cero clipping | **~2,5× tiempo real** | generación anterior — tono9 la mejora en pausas y dry |
| `mix90.onnx` / `mix90.pth` | 516.147 | 2,0 MB | generación anterior: empata a v9 en seco, más atenuación de voz en sala (−3,0 dB) | ~3,2× tiempo real | alternativa si sala75 da problemas |
| `medium-speech-v9.onnx` / `.pth` | 516.147 | 2,0 MB | máxima preservación de voz, sin dereverb real | ~3,2× tiempo real | cuando la voz reverberada debe conservarse intacta |
| `rts.onnx` / `rts.pth` | 516.147 | 2,0 MB | dereverb fuerte, sin anclaje en seco | ~3,2× tiempo real | referencia histórica (mix90 lo supera) |
| `dry.onnx` / `dry.pth` | 516.147 | 2,0 MB | máxima supresión de cola y ganancia dry; puede atenuar más voz reverberada y picos >1 en casos raros | ~3,2× tiempo real | experimentación / máxima dereverb |

tiny/base/small corresponden a la generación v5 (destilación de Voice Isolator sin dereverb fuerte); los medium (mix90/v9/rts/dry) añaden eliminación de reverberación real. Los `.pth` son los pesos PyTorch de entrenamiento.

## Uso

```bash
pip install numpy onnxruntime soundfile
python scripts/enhance_file.py weights/rts.onnx entrada.wav salida.wav
```

La entrada debe ser mono 48 kHz. Silencio digital de entrada produce silencio exacto; la salida no usa limitador ni ganancia fija.

## Resultados principales

### Banco interno de reverberación (140 casos, corpus v2)

| Sistema | Cola tardía RMS ↓ | Ganancia dry ↑ | Voz limpia SI-SDR ↑ | Clipping |
|---|---:|---:|---:|---:|
| Entrada | 0,00592 | — | — | 0 |
| Speech v9 | 0,00520 | +2,57 dB | 35,99 dB | 0 |
| Voice Isolator streaming | 0,00003 | +4,84 dB | 27,76 dB | 677 |
| **RTS** | **0,00030** | **+4,66 dB** | **38,56 dB** | **0** |
| **Seco (dry)** | **0,00011** | **+9,15 dB** | **35,94 dB** | **47** |

### Banco reverberado iter3 (140 casos dev, seed 93161215) — tono9 vs Voice Isolator

| Medida | tono9 (v1.4) | Voice Isolator | Ganador |
|---|---:|---:|---|
| Pausas con ruido RMS ↓ | **0,0000887** | 0,000219 | **tono9 (−59%)** |
| Cola tardía RMS ↓ | **0,0000071** | 0,0000223 | **tono9 (0,32×)** |
| SI-SDR dry en mezcla ↑ | −6,782 dB | −6,825 dB | empate (IC incluye cero) |
| Voz limpia SI-SDR ↑ | **39,5 dB** | 26,7 dB | **tono9 (+12,8)** |
| Clipping | **0 muestras** | 263 | **tono9** |
| Voz en sala (nivel) | −1,26 dB | −0,95 dB | empate (IC incluye cero) |
| DNSMOS SIG/OVRL en sala ↑ | 2,95 / 2,60 | 3,24 / 2,99 | VI (brecha perceptual conocida) |
| p232 dev SI-SDR ↑ | 20,11 dB | 20,87 dB | VI (ver nota metodológica abajo) |

tono9 cierra las dos brechas objetivas que quedaban en sala75 (pausas y dry). La brecha restante es perceptual (DNSMOS) y está documentada en [docs/informe-iter3-tono9.md](docs/informe-iter3-tono9.md) y [docs/informe-perceptual-sala75.md](docs/informe-perceptual-sala75.md). Nota: en la validación estricta p257 (metodología xcorr por archivo, abajo) el orden v9/VI es inverso al de p232 dev, lo que sugiere sensibilidad metodológica en esa comparación.

### Aislamiento de locutor — benchmark real Krisp (modelos duo, v1.5)

Validación en 30 grabaciones reales del benchmark público de Krisp (una pasada por finalista, datos nunca usados en entrenamiento):

| Modelo | WER real % ↓ | Borrados ↓ | Fondo/min ↓ |
|---|---:|---:|---:|
| Crudo | 41,29 | 63 | 69,04 |
| **i10 (recomendado)** | **29,81** | **79** | **8,72** |
| rb50 | 29,12 | 84 | 7,41 |
| Krisp Default (mismos clips) | 23,54 | 65 | 3,34 |

Detalles completos, método y lecciones en [docs/benchmarks/krisp-real.md](docs/benchmarks/krisp-real.md) e informes [iter6](docs/informe-iter6.md), [iter7](docs/informe-iter7.md) e [iter8](docs/informe-iter8-aislamiento.md). Los modelos duo mantienen todas las propiedades de la familia: silencio exacto, cero clipping en bancos internos, streaming causal.

### VoiceBank-DEMAND p257 (validación estricta externa, una sola pasada)

| Sistema | SI-SDR medio ↑ | p5 | Mediana |
|---|---:|---:|---:|
| Entrada ruidosa | 8,39 dB | 0,36 | 7,35 |
| **tono9 (v1.4)** | **18,32 dB** | **13,43** | **18,77** |
| sala75 (v1.3) | **18,29 dB** | **13,37** | **18,71** |
| mix90 (v1.1) | 18,28 dB | 13,53 | 18,70 |
| medium-speech-v9 | 18,28 dB | 13,39 | 18,78 |
| Voice Isolator streaming | 18,12 dB | 13,43 | 18,35 |
| RTS | 17,18 dB | 12,32 | 17,47 |
| Seco (dry) | 16,06 dB | 11,55 | 16,39 |

**tono9 (v1.4) es el mejor resultado externo del proyecto**: 18,32 dB — supera a v9 por +0,046 dB [+0,003, +0,092] (primer modelo estrictamente mejor que v9, sala75 solo empataba) y supera a Voice Isolator streaming por **+0,207 dB** [+0,118, +0,295], 278/431 victorias. Datos por archivo en [docs/strict-p257-tono9.json](docs/strict-p257-tono9.json).

Datos históricos de sala75 (v1.3): empataba con v9 (Δ +0,010 dB, IC95 [−0,035, +0,058], 244/431 victorias) y **supera a Voice Isolator streaming por +0,172 dB** [+0,079, +0,263], 272/431 victorias — una sola pasada estricta posterior a la selección. En el banco reverberado interno su cola tardía es **0,44× la de Voice Isolator** (0,0000123 vs 0,0000283 RMS), su atenuación de voz en sala es −0,91 dB —casi igual que VI (−0,68 dB)—, preservación de voz limpia 39,9 dB SI-SDR (VI: 28,0) y cero clipping (VI: 434 muestras). Única dimensión donde VI sigue mejor: SI-SDR dry en mezcla reverberada (−6,5 vs −7,8 dB) y pausas con ruido.

Datos históricos de mix90 (v1.1): empataba exactamente a v9 en p257 y ya superaba a VI por +0,161 dB. Detalle de la comparación original de mix90 (Δ −0,000 dB, IC95 [−0,067, +0,066], 237/431 victorias) y **supera a Voice Isolator streaming por +0,161 dB** [+0,059, +0,260], 256/431 victorias — todo en una sola pasada estricta posterior a la selección del modelo. Además, en el banco reverberado interno su cola tardía (0,0000155 RMS) es incluso menor que la de Voice Isolator (0,0000267), con cero clipping y la mejor preservación de voz limpia (40,15 dB SI-SDR). Compromiso restante: atenúa la voz reverberada −3,0 dB de media (VI: −0,78 dB).

Comparación pareada bootstrap (431 archivos, IC 95%): **medium-speech-v9 supera a Voice Isolator streaming por +0,16 dB** [+0,08, +0,25], 289/431 victorias de v9; en la práctica es un empate técnico con ligera ventaja de media para v9 y de p5 para Voice Isolator. RTS queda −1,10 dB bajo v9 [−1,24, −0,97] y Seco −2,22 dB [−2,38, −2,06]: ese es el coste externo de la eliminación fuerte de reverberación en habla seca ruidosa (VoiceBank apenas tiene reverberación). Voice Isolator paga el mismo coste: queda −0,16 bajo v9 aquí aunque en bancos reverberados gana por amplio margen.

Lectura práctica: en audio seco con ruido (lo más común en micrófonos cercanos), `medium-speech-v9` rinde al nivel de Voice Isolator streaming con ~29× menos coste CPU y 2 MB de tamaño. En audio reverberado, `rts`/`dry` eliminan la cola casi al nivel de Voice Isolator (ver tabla interna) a costa de 1-2 dB en seco.

## Validación y reproducibilidad

- 126/126 hashes SHA-256 verificados independientemente en el paquete de entrenamiento.
- Paridad ONNX/PyTorch < 1e-3 absoluto sobre 24 audios; causalidad y reinicio verificados.
- Entrenamiento: inicialización desde v9 destilado, AdamP lr 2e-4, 10.000 pasos, batch 16×1 s, corpus v2 (95,4 h voz LibriTTS+VCTK, 34,4 h ruido, 1.414 RIRs). Target RTS: reverberación acortada exponencialmente a 150 ms; target seco: delta alineado en n₀.

## Limitaciones conocidas

- Los modelos fueron validados principalmente en distribución del corpus v2 y VoiceBank-DEMAND; salas reales muy diferentes pueden comportarse peor.
- El modelo `dry` produjo 47 muestras de módulo ≥1 en tres de 140 casos internos; considerar `rts` cuando importe la garantía de pico.
- Atenuación de voz reverberada: RTS −3,49 dB, seco −4,55 dB de cambio de nivel medio durante habla (Voice Isolator: −0,89 dB).
- No se hizo escucha ciega formal ni métricas perceptuales (PESQ/DNSMOS).

## Rendimiento CPU y tiempo real en detalle

**Qué significa "× tiempo real".** Si un modelo corre a 3,2× tiempo real, procesar 1 segundo de audio cuesta ~0,31 s de CPU en **un solo hilo** (Intel Xeon Platinum 8259CL @ 2,5 GHz, ONNX Runtime, fp32). Es decir, un solo núcleo sostiene ~3 flujos de audio simultáneos en directo, y un chip de 8 núcleos del orden de 20-25 flujos medium o ~170 flujos tiny. Las medias son medianas de RTF (tiempo de proceso / duración de audio) con el orden de modelos alternado, incluyendo análisis, red, síntesis, estado y vaciado final.

| Modelo | RTF (1 hilo) | × tiempo real | Flujos por núcleo | RAM en uso | Estado interno |
|---|---:|---:|---:|---:|---:|
| tiny | 0,046 | 21,5× | ~21 | ~11 MB | 7,9 KB |
| base | 0,071 | 14,0× | ~14 | ~12 MB | 19,6 KB |
| small | 0,098 | 10,2× | ~10 | ~12 MB | 31,7 KB |
| medium (todos) | ~0,31 | ~3,2× | ~3 | ~12 MB | 88,6 KB |
| Voice Isolator streaming (referencia) | ~8,2 | **0,12× — inviable en CPU** | ninguno | — | — |

**Puntos prácticos de rendimiento:**

- **Latencia algorítmica ~21 ms en todos**: ventana de análisis + retardo de lookahead (tiny/base/small: salto 512 muestras/10,7 ms, retardo 512; medium: salto 320/6,7 ms, retardo 704/14,7 ms). Es latencia fija del algoritmo, no de cómputo — adecuada para comunicaciones en vivo (el presupuesto típico es <40 ms).
- **Un hilo basta**: los grafos ONNX están pensados para un hilo por flujo; la paralelización escala linealmente por núcleo al repartir flujos, no al acelerar uno solo.
- **Coste constante por muestra**: no depende del contenido (voz/ruido/silencio cuestan lo mismo); el estado es pequeño (8-89 KB) y la memoria total por instancia ~10-12 MB.
- **p95 y picos**: en mediciones bajo carga de máquina compartida se observaron percentiles 95 de RTF hasta ~2× la mediana y picos puntuales cerca de 1,0 en medium; en máquina dedicada los medium se mantienen en ~3,2×. Para producción en tiempo real con medium, reservar núcleo o usar tiny/base/small si el host está muy cargado.
- **fp16/int8 no aplicados**: la exportación es fp32; cuantización reduciría coste pero no está validada — no la uses sin verificar calidad.
- **GPU no necesaria**: estos modelos están diseñados para CPU edge; en GPU apenas ganan por el tamaño pequeño de los lotes streaming.
- **Comparación con la referencia**: Voice Isolator de Inworld en CPU streaming es 0,12× tiempo real (8× más lento que el audio) — inviable en directo sin GPU. sala75/mix90 son ~27× más baratos que VI en CPU con mejor o igual calidad medida en los bancos publicados.

## Documentación y reproducibilidad

- [docs/informe-iter2-sala75.md](docs/informe-iter2-sala75.md) — informe completo de la iteración final (receta, bancos, tablas, frontera de interpolaciones).
- [docs/informe-iterfinal-mix90.md](docs/informe-iterfinal-mix90.md) — iteración anterior con el objetivo mixto seco/reverberado.
- [docs/informe-validacion-perceptual.md](docs/informe-validacion-perceptual.md) — PESQ-WB/DNSMOS en p257 y bancos reverberados.
- [docs/informe-audio-real.md](docs/informe-audio-real.md) — validación en 40 grabaciones reales (DNS Challenge, AMI, entrevistas).
- [docs/factibilidad-rust.md](docs/factibilidad-rust.md) — análisis del port a Rust puro con la arquitectura documentada capa por capa y prototipo de GRU verificado (carpeta `rust-prototype/`).
- [docs/strict-p257.json](docs/strict-p257.json) — validación estricta por archivo.
- La rama `training-code` de este repositorio contiene el estado completo del código de entrenamiento (FastEnhancer MIT + scripts de las iteraciones).

## Licencias y atribución

- Arquitectura y pesos base: FastEnhancer, licencia MIT (`LICENSE-fastenhancer`).
- Maestro de destilación: Inworld Voice Isolator, Apache-2.0 (`LICENSE-voice-isolator`).
- Los pesos publicados aquí son trabajos derivados entrenados por [@nglmercer](https://github.com/nglmercer) con Devin/Codex; se publican bajo licencia MIT.
- Datos de entrenamiento: LibriTTS (CC BY 4.0), VCTK, ruidos y RIRs de fuentes públicas — ver informes de corpus para detalle.

## Aviso

Estos pesos son artefactos de investigación reproducible. No son un producto de Inworld ni de los autores de FastEnhancer.
