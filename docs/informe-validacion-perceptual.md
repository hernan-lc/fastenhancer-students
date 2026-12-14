# Validación perceptual de FastEnhancer-student

**Mix90 es la opción mejor respaldada para habla seca con ruido en p257.** Tiene el mejor PESQ-WB medio de los modelos evaluados (3,069) y queda prácticamente empatado con medium-speech-v9 en DNSMOS OVRL (3,102 frente a 3,100) y SI-SDR (18,247 frente a 18,202 dB). En los ejemplos de sala, **Voice Isolator streaming** lidera OVRL en ambos bancos. **RTS** alcanza el mayor OVRL medio entre los estudiantes archivados en cada banco. **Small v5** lidera su familia en PESQ-WB, OVRL y SI-SDR.

## Interpretación

- **p257 confirma la mejora frente a la entrada.** Los siete modelos suben en OVRL, PESQ-WB y SI-SDR. Mix90 pasa de 1,818 a 3,069 en PESQ-WB y de 2,676 a 3,102 en OVRL. Entre los v5, tiny < base < small en esas tres métricas. BAK favorece a base v5 (4,031), mientras que small v5 puntúa más alto en SIG (3,345 frente a 3,325) y OVRL (3,070 frente a 3,054).
- **La clasificación perceptual y la de fidelidad divergen en algunos pares.** RTS queda 1,008 dB por debajo de v9 en SI-SDR y 0,092 por debajo en OVRL, con PESQ-WB prácticamente igual (2,962 frente a 2,951). Dry queda 1,510 dB por debajo de base v5 en SI-SDR, pero lo supera levemente en PESQ-WB (2,772 frente a 2,759) y queda por debajo en OVRL. El test histórico completo de p257 ya dejaba empatados a v9 y mix90 en SI-SDR (18,277 y 18,276 dB, respectivamente), por delante de RTS (17,175 dB) y dry (16,062 dB). Allí sí se midió SI-SDR de VI (18,116 dB). El cálculo histórico incluía búsqueda de retardo y abarcaba los 431 pares.
- **Sala confirma que retirar reverberación puede mejorar OVRL, pero DNSMOS y las medidas de cola ordenan distinto a los sistemas.** En iter-final, la cola media de mix90 es de 0,014 × 10⁻³ RMS frente a 0,117 × 10⁻³ de RTS, mientras que su OVRL medio es de 2,534 frente a 2,732. Dry da la mejor SI-SDR frente a la voz seca en los dos tríos de sala (−0,982 y −0,842 dB), pero su OVRL queda por debajo de RTS en ambos. En Fase A, VI combina el mejor OVRL (2,894) con la menor cola media (0,008 × 10⁻³ RMS), aunque su SI-SDR frente a la referencia seca (−5,856 dB) es inferior a la de dry. Una cola más corta y una forma de onda más próxima al seco pueden coexistir con un SIG menor.
- **Comparación pareada de mix90 y v9.** Mix90 supera a v9 en PESQ-WB en 74 de 100 archivos, con una diferencia media de +0,119 (IC 95 % de +0,089 a +0,150). La diferencia en OVRL es de +0,002 (IC 95 % de −0,014 a +0,017) y la de SI-SDR, de +0,045 dB (IC 95 % de −0,088 a +0,196 dB).

## VoiceBank-DEMAND p257

Medias de los primeros 100 pares. La limpia se puntúa contra sí misma para controlar PESQ. Cada guion indica una medición no disponible o no aplicable.

| Sistema | n | SIG | BAK | OVRL | PESQ-WB | SI-SDR 48 kHz (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Entrada | 100 | 3,283 | 3,128 | 2,676 | 1,818 | 8,518 |
| tiny-v5 | 100 | 3,246 | 4,003 | 2,972 | 2,432 | 17,185 |
| base-v5 | 100 | 3,325 | 4,031 | 3,054 | 2,759 | 17,561 |
| small-v5 | 100 | 3,345 | 4,024 | 3,070 | 2,871 | 17,857 |
| medium-speech-v9 | 100 | 3,383 | 4,021 | 3,100 | 2,951 | 18,202 |
| rts | 100 | 3,324 | 3,935 | 3,008 | 2,962 | 17,193 |
| dry | 100 | 3,292 | 3,967 | 2,993 | 2,772 | 16,052 |
| mix90 | 100 | 3,390 | 4,016 | 3,102 | 3,069 | 18,247 |
| Voice Isolator streaming | 0 | — | — | — | — | — |
| Limpia (control) | 100 | 3,496 | 4,019 | 3,195 | 4,644 | — |

## Sala de iter-final

Casos room-082, room-124 y room-125, con reverberación sin ruido añadido. VI lidera OVRL en 082 y 124, y RTS en 125.

| Sistema | n | SIG | BAK | OVRL | SI-SDR ref. seca (dB) | Cola RMS (×10⁻³) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Entrada | 3 | 2,490 | 2,712 | 1,827 | -11,289 | 12,346 |
| tiny-v5 | 0 | — | — | — | — | — |
| base-v5 | 0 | — | — | — | — | — |
| small-v5 | 0 | — | — | — | — | — |
| medium-speech-v9 | 3 | 2,633 | 2,753 | 1,929 | -10,950 | 11,433 |
| rts | 3 | 3,094 | 3,808 | 2,732 | -7,358 | 0,117 |
| dry | 3 | 2,438 | 4,038 | 2,293 | -0,982 | 0,038 |
| mix90 | 3 | 2,860 | 3,772 | 2,534 | -8,033 | 0,014 |
| Voice Isolator streaming | 3 | 3,262 | 4,063 | 3,009 | -4,360 | 0,107 |
| mixed | 3 | 2,898 | 3,840 | 2,590 | -7,864 | 0,020 |
| mix70 | 3 | 2,855 | 3,738 | 2,512 | -8,554 | 0,042 |
| Limpia (control) | 3 | 3,463 | 3,979 | 3,139 | — | — |

## Sala de Fase A

Casos 081, 094 y 123, con reverberación sin ruido añadido. VI lidera OVRL en los tres. Se puntuaron los WAV flotantes tal como se conservaron. Dos renders de VI, 081 de Fase A y room-125 de iter-final, tienen tres muestras cada uno con módulo ≥1.

| Sistema | n | SIG | BAK | OVRL | SI-SDR ref. seca (dB) | Cola RMS (×10⁻³) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Entrada | 3 | 2,485 | 2,686 | 1,981 | -7,193 | 10,774 |
| tiny-v5 | 0 | — | — | — | — | — |
| base-v5 | 0 | — | — | — | — | — |
| small-v5 | 0 | — | — | — | — | — |
| medium-speech-v9 | 3 | 2,545 | 2,821 | 2,043 | -7,086 | 10,222 |
| rts | 3 | 2,842 | 3,768 | 2,522 | -5,586 | 0,121 |
| dry | 3 | 2,561 | 3,962 | 2,368 | -0,842 | 0,072 |
| mix90 | 0 | — | — | — | — | — |
| Voice Isolator streaming | 3 | 3,083 | 4,125 | 2,894 | -5,856 | 0,008 |
| cascade | 3 | 2,718 | 3,749 | 2,403 | -5,546 | 0,221 |
| fir | 3 | 2,824 | 3,789 | 2,513 | -5,575 | 0,164 |
| fir-off | 3 | 2,805 | 3,770 | 2,496 | -5,572 | 0,164 |
| fir-dry | 3 | 2,568 | 3,954 | 2,371 | -0,896 | 0,112 |
| fir-dry-off | 3 | 2,547 | 3,956 | 2,356 | -0,900 | 0,112 |
| Limpia (control) | 3 | 3,337 | 3,734 | 2,904 | — | — |

## Ejemplos archivados de habla seca con ruido en p232

Se incluyó DNSMOS de los tres ejemplos adicionales p232_010, p232_022 y p232_226. VI tiene el mayor OVRL de los procesadores en los tres. El banco p232 completo es de desarrollo y tiene 393 pares.

| Sistema | n | SIG | BAK | OVRL |
| --- | ---: | ---: | ---: | ---: |
| Entrada | 3 | 2,856 | 2,842 | 2,475 |
| medium-speech-v9 | 3 | 3,375 | 4,041 | 3,131 |
| rts | 3 | 3,305 | 3,981 | 3,034 |
| dry | 3 | 3,285 | 4,013 | 3,039 |
| mix90 | 3 | 3,410 | 4,068 | 3,158 |
| Voice Isolator streaming | 3 | 3,610 | 4,184 | 3,406 |
| mixed | 3 | 3,415 | 4,042 | 3,153 |
| mix70 | 3 | 3,419 | 4,074 | 3,171 |
| Limpia (control) | 3 | 3,620 | 4,100 | 3,353 |

## Protocolo

- **VoiceBank-DEMAND p257.** Primeros 100 pares de 431, ordenados lexicográficamente por el nombre de archivo, de `p257_001.wav` a `p257_102.wav`. La lista y las huellas de cada WAV limpio y ruidoso están en [subset-p257.csv](subset-p257.csv). Los 431 pares del mismo hablante ya se usaron como test estricto de SI-SDR. Esta medición es una lectura retrospectiva y se destina solo al informe. No hubo ajuste ni selección de mezclas o pesos con p257.
- **Inferencia.** Siete ONNX publicados, procesados a 48 kHz mono mediante `Stream` de `fastenhancer-faseA/scripts/streaming.py`. ONNX Runtime usó CPU, con cinco procesos y un hilo de inferencia por sesión. Cada archivo arranca con el estado inicial, vacía la cola, compensa el retardo declarado y conserva la longitud de la entrada. Los 700 renders se guardaron como WAV de 32 bits flotantes. Se preservó la amplitud y se evitó el recorte al guardar. Los tres renders históricos que aún incluyen VI en p257 corresponden a los casos 303, 308 y 326, fuera de los primeros 100 pares. VI está disponible en los ejemplos archivados y se omitió en la comparación p257.
- **DNSMOS P.835.** ONNX público de Microsoft `sig_bak_ovr.onnx`, versión no personalizada, commit `785ab12275d5cf9341c5e946b0eee9f8825ece3b`. SIG estima la calidad del habla, BAK la calidad del fondo (más alto indica un fondo menos molesto) y OVRL la calidad global. Se aplicó la calibración polinómica oficial por ventana de 9,01 s y luego se promediaron las ventanas de cada WAV, siguiendo el salto de 1 s y el recuento del evaluador local de Microsoft. Los audios cortos se duplicaron hasta cubrir una ventana completa. El CSV registra tanto el número de ventanas nominal como el efectivamente puntuado tras descartar ventanas incompletas. Se cotejó el resultado con el código oficial en cuatro WAV reales usando exactamente la misma señal de 16 kHz. [Evaluador de Microsoft](https://github.com/microsoft/DNS-Challenge/blob/785ab12275d5cf9341c5e946b0eee9f8825ece3b/DNSMOS/dnsmos_local.py)
- **Remuestreo y PESQ.** Ambas métricas reciben el mismo remuestreo 48 → 16 kHz con antialias polifásico `scipy.signal.resample_poly(up=1, down=3)`, aplicado por igual a la señal evaluada y a la referencia cuando corresponde. PESQ se calculó en modo wideband a 16 kHz con `pesq 0.0.4` (P.862.2, MOS-LQO) y con su alineación interna. PESQ admite también modo narrowband a 8 kHz. La banda por encima de 8 kHz queda fuera de la evaluación de ambos estimadores. [Implementación de PESQ](https://pypi.org/project/pesq/0.0.4/)
- **SI-SDR y agregación.** SI-SDR centrada sobre la señal original a 48 kHz y su referencia, con la compensación de streaming que aplica `Stream` y sin búsqueda de retardo adicional. Cada archivo pesa lo mismo. Las tablas muestran medias y el CSV incluye medianas. Los IC del 95 % para diferencias p257 remuestrean por pares 10 000 veces con semilla 0. Describen variación entre archivos de este hablante. En los ejemplos de sala se cotejó la SI-SDR de cada WAV contra su referencia seca con los resultados originales `room_dry`, y se recuperó el RMS de cola de los mismos casos entre 100 y 500 ms tras el final alineado.
- **Alcance perceptual.** DNSMOS es un predictor entrenado para evaluar supresión de ruido. Las puntuaciones en sala dependen del dominio y los clips de 2,6 s se repiten para completar la ventana. OVRL no mide la duración de la cola directamente. PESQ compara con la voz limpia en la banda de evaluación y SI-SDR mide fidelidad de onda. Una diferencia pequeña en cualquiera de las métricas puede carecer de relevancia audible. Los resultados de p257 representan un hablante y los de sala proceden de tres ejemplos elegidos por la cola de entrada en cada banco. Las series carecen de una prueba de escucha humana.

## Resultados y reproducción

- [Medias, medianas y recuentos](resumen.csv), [puntuaciones y huellas por WAV](por_archivo.csv), [diferencias pareadas de p257](deltas-p257.csv) y [SI-SDR y cola de los ejemplos de sala](objetivas-sala.csv).
- [Procedencia de modelos y versiones](procedencia.json), [controles de verificación](verificacion.json), [renders a 48 kHz](renders-p257/) y [manifiesto SHA-256](MANIFEST.sha256).
- Comparaciones históricas de SI-SDR de p257 completo. [Test estricto de Fase A](../fase-a-strict-p257/strict-p257.json) · [Test estricto de mix90](../fase-a-strict-p257/strict-p257-mix90.json)
- Protocolos de los bancos archivados. [Iteración final](../iter-final/INFORME.md) · [Fase A](../fase-a/INFORME.md)

Para comprobar la entrega, ejecutar `sha256sum --check --quiet MANIFEST.sha256` desde el directorio de artefactos. Para reproducir las puntuaciones desde ese mismo directorio con el entorno original disponible, ejecutar:

```bash
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/home/ubuntu/nnnoiseless-train-venv/bin/python
"$py" evaluar.py --workers 5
"$py" comparar.py
```
