# FastEnhancer Students — pesos publicados

Modelos ligeros de reducción de ruido y eliminación de reverberación en streaming a 48 kHz, entrenados sobre la arquitectura [FastEnhancer](https://github.com/aask1357/fastenhancer) (MIT) usando [Inworld Voice Isolator](https://github.com/inworld-ai/voice-isolator) (Apache-2.0) como referencia/maestro de destilación.

## Modelos

| Archivo | Parámetros | Propósito | Coste CPU (1 hilo) |
|---|---:|---|---:|
| **`mix90.onnx` / `mix90.pth`** | 516.147 | **Recomendado (v1.1)**: empata a v9 en voz seca ruidosa, supera a Voice Isolator streaming en p257 y elimina la cola de reverberación incluso más que VI; cero clipping | ~3,2× tiempo real (misma arquitectura que rts/dry) |
| `rts.onnx` / `rts.pth` | 516.147 | Equilibrado alternativo: elimina reverberación y ruido, cero clipping, excelente preservación de voz limpia | ~3,2× tiempo real |
| `dry.onnx` / `dry.pth` | 516.147 | **Máxima supresión**: la menor cola de reverberación y mayor ganancia dry; puede atenuar más la voz reverberada y producir picos >1 en casos raros | ~3,2× tiempo real |
| `medium-speech-v9.onnx` / `medium-speech-v9.pth` | 516.147 | **Conservador**: prioriza preservación de voz, elimina menos reverberación | ~3,6× tiempo real |

Los `.onnx` son grafos de streaming causal con estado explícito (ventana 1024, salto 320, retardo 704 muestras = 14,7 ms). Los `.pth` son los pesos PyTorch de entrenamiento.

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

### VoiceBank-DEMAND p257 (validación estricta externa, una sola pasada)

| Sistema | SI-SDR medio ↑ | p5 | Mediana |
|---|---:|---:|---:|
| Entrada ruidosa | 8,39 dB | 0,36 | 7,35 |
| **mix90 (v1.1)** | **18,28 dB** | **13,53** | **18,70** |
| medium-speech-v9 | 18,28 dB | 13,39 | 18,78 |
| Voice Isolator streaming | 18,12 dB | 13,43 | 18,35 |
| RTS | 17,18 dB | 12,32 | 17,47 |
| Seco (dry) | 16,06 dB | 11,55 | 16,39 |

**mix90 empata exactamente a v9** (Δ −0,000 dB, IC95 [−0,067, +0,066], 237/431 victorias) y **supera a Voice Isolator streaming por +0,161 dB** [+0,059, +0,260], 256/431 victorias — todo en una sola pasada estricta posterior a la selección del modelo. Además, en el banco reverberado interno su cola tardía (0,0000155 RMS) es incluso menor que la de Voice Isolator (0,0000267), con cero clipping y la mejor preservación de voz limpia (40,15 dB SI-SDR). Compromiso restante: atenúa la voz reverberada −3,0 dB de media (VI: −0,78 dB).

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

## Licencias y atribución

- Arquitectura y pesos base: FastEnhancer, licencia MIT (`LICENSE-fastenhancer`).
- Maestro de destilación: Inworld Voice Isolator, Apache-2.0 (`LICENSE-voice-isolator`).
- Los pesos publicados aquí son trabajos derivados entrenados por [@nglmercer](https://github.com/nglmercer) con Devin/Codex; se publican bajo licencia MIT.
- Datos de entrenamiento: LibriTTS (CC BY 4.0), VCTK, ruidos y RIRs de fuentes públicas — ver informes de corpus para detalle.

## Aviso

Estos pesos son artefactos de investigación reproducible. No son un producto de Inworld ni de los autores de FastEnhancer.
