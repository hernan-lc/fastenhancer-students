# Validación externa: benchmark real de aislamiento de voz (Krisp VoiceIsolation)

Resultados de los modelos "duo" (aislamiento de locutor) contra el benchmark público [Krisp-AI/VoiceIsolation-Benchmark](https://huggingface.co/spaces/Krisp-AI/VoiceIsolation-Competitor-Benchmark), usando la infraestructura de medición de [nglmercer/nnnoiseless](https://github.com/nglmercer/nnnoiseless) (`benchmarks/krisp.py`).

## Método

- 30 grabaciones reales (10 por escenario: call center, oficina, teléfono) del dataset procesado, una sola pasada por modelo finalista, selección de finalistas fijada antes de la pasada.
- WER con faster-whisper tiny.en int8 CPU. "Fondo/min" = palabras de hablantes secundarios por minuto en tramos etiquetados. "Borrados" = palabras del hablante principal que el ASR deja de reconocer.
- Los datos del benchmark **nunca** se usaron para entrenar ni seleccionar hiperparámetros — solo validación de una pasada por finalista. Licencia CC BY-NC 4.0.
- Muestra de 30, no el corpus completo de 265: las referencias publicadas de corpus completo (tono9 31,8% WER, Krisp 20,0%) tienen denominadores distintos y no son directamente comparables; sí lo es el "crudo" dentro de la misma muestra.

## Resultados (misma muestra de 30 grabaciones)

| Modelo | WER real % | Borrados | Fondo/min | Teléfono % |
|---|---:|---:|---:|---:|
| Crudo (sin procesar) | 41,29 | 63 | 69,04 | 18,46 |
| duo2 (iter6) | 50,30 ❌ | 588 | 2,75 | 54,45 |
| rt15 (iter7) | 35,11 | 134 | 6,45 | 23,82 |
| **i10 (iter8, recomendado)** | **29,81** | **79** | 8,72 | **19,76** |
| rb50 (alternativa, mejor WER) | **29,12** | 84 | **7,41** | 20,42 |
| Krisp Default (mismos 30 clips) | 23,54 | 65 | 3,34 | 17,67 |

- i10 mejora al crudo en 11,5 puntos de WER con reducción del 87% de voces de fondo, y sus borrados (79) se acercan al nivel del crudo (63-65 en controles simultáneos).
- Mejora i10 vs rt15 significativa: WER −5,29 pts [IC95% −8,40 a −2,52]; 22 grabaciones mejoran, 3 empatan, 5 empeoran.
- Brecha restante: oficina concentra 72/73 palabras de fondo de i10 (17,8/min en ese escenario); teléfono aún +1,3 pts sobre el crudo (IC incluye cero).
- Krisp sigue mejor en todo, pero es un servicio comercial cerrado; i10 corre a ~2,5× tiempo real en 1 vCPU con 2 MB de pesos.

## Lecciones del proceso

1. **El dev sintético no predice el mundo real.** duo2 "ganaba" en el dev interno (WER 30,9%) pero era peor que el crudo en grabaciones reales (50,3%) por sobre-supresión de la voz principal. Toda candidatura de aislamiento debe validarse contra grabaciones reales.
2. **La interpolación estática de pesos es una herramienta de optimización real.** i10 es 90% rt15 + 10% tono9 sin entrenamiento nuevo, y superó a los fine-tunes en el benchmark real.
3. **La receta que importó:** mezclas multi-hablante con el hablante principal reverberado y target de voz seca — así el modelo distingue "eco de mi voz" de "segundo hablante".

## Artefactos

- Informes completos: [iter6](../informe-iter6.md) · [iter7](../informe-iter7.md) · [iter8](../informe-iter8-aislamiento.md)
- JSONs crudos del benchmark: `docs/benchmarks/iter8-real/`
- Pesos: `weights/duo/i10.onnx` (2,0 MB, streaming: hop 320, delay 704 muestras @48k, 516K parámetros)

## iter9 — comprobación final: punto de parada

Tres finalistas adicionales (of300 contra la brecha de oficina, tel300 contra telefonía, i15 interpolación más cargada a tono9) fueron fijados antes de una única pasada real. **Ninguno mejoró a i10**: of300 redujo borrados a 65 pero triplicó el fondo (23,2/min); los demás quedaron estrictamente peores o iguales. Conclusión: i10 es el punto de parada de esta línea con estas variantes — sin demostrar un límite de la arquitectura. Detalles en [informe-iter9](../informe-iter9.md).

| Finalista iter9 | WER % | Borrados | Fondo/min | Veredicto |
|---|---:|---:|---:|---|
| of300 | 30,85 | 65 | 23,17 | borrados crudo, fondo 3× peor ❌ |
| i15 | 30,57 | 79 | 12,90 | dominado por i10 ❌ |
| tel300 | 30,13 | 79 | 12,42 | dominado por i10 ❌ |

## iter10 — entrenamiento profundo: confirmación del punto de parada

Dos entrenamientos largos (2 h 31 min de T4, 4.800 actualizaciones, 24.000 mezclas de oficina multi-interferente nuevas) produjeron tres finalistas evaluados con una pasada real cada uno. **Ninguno desplazó a i10.** El mejor, rc05, bajó el WER a 28,36% y el fondo a 7,17/min pero con 87 borrados (límite 79) — y los intervalos de confianza de todas sus diferencias frente a i10 incluyen cero. La mejora de oficina (WER 53,0→47,7%) existe pero se paga en borrados. rc05 se conserva en `weights/duo/` como alternativa documentada. Segunda confirmación independiente del punto de parada, ahora con entrenamiento largo. Detalles en [informe-iter10](../informe-iter10.md).

| Finalista iter10 | WER % | Borrados | Fondo/min | Veredicto |
|---|---:|---:|---:|---|
| rc05 | 28,36 | 87 | 7,17 | mejor WER pero excede borrados, IC incluye cero |
| if35 | 30,07 | 96 | 5,61 | menos fondo, muchos más borrados ❌ |
| if25 | 31,39 | 132 | 9,32 | dominado ❌ |

## iter11 — comprobación final: NO AVANZA, fin de la línea

Barrido de diez interpolaciones rc05↔i10/tono9, tres finalistas (ir30/ir40/ir50) fijados antes de una pasada real cada uno. **Ninguno cumplió las tres cotas simultáneamente** (WER ≤ 29,5%, borrados ≤ 79, fondo ≤ 8,5/min): todos movieron el balance hacia más borrados y más fondo. El frente borrados↔aislamiento es cerrado en esta región para esta arquitectura y datos. **i10 es el modelo definitivo del proyecto.** Cerrar la brecha restante con Krisp requiere cambios estructurales — datos reales de llamadas, mayor capacidad, o separación explícita de dos voces — no más iteraciones de esta línea. Detalles en [informe-iter11](../informe-iter11.md).
