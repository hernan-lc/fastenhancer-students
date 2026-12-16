# Iter9 · Punto de parada

**El modelo final del proyecto es i10** ([ONNX](best.onnx) · [pesos](best.pth)), idéntico al de iter8. Ningún finalista consiguió WER ≤ 29 %, fondo ≤ 8 palabras/min y ≤ 79 borrados. Ninguno igualó al crudo en teléfono. [rb50](rb50.onnx) sigue siendo la alternativa para reducir WER y fondo a costa de cinco borrados adicionales.

## Resultado real en 30 grabaciones

| Modelo | WER % | Borrados | Fondo/min | Fondo en oficina/min | Teléfono % | Errores tel. |
|---|---:|---:|---:|---:|---:|---:|
| Crudo histórico | 41,29 | 63 | 69,04 | 75,62 | 18,46 | 141 |
| Krisp Default | 23,54 | 65 | 3,34 | 5,93 | 17,67 | 135 |
| i10 | 29,81 | 79 | 8,72 | 17,79 | 19,76 | 151 |
| rb50 | 29,12 | 84 | 7,41 | 14,83 | 20,42 | 156 |
| of300 | 30,85 | 65 | 23,17 | 27,93 | 20,81 | 159 |
| i15 | 30,57 | 79 | 12,90 | 26,20 | 19,90 | 152 |
| tel300 | 30,13 | 79 | 12,42 | 19,52 | 20,68 | 158 |

- **Oficina.** of300 evitó 14 borrados frente a i10, pero añadió 121 palabras de fondo. En oficina pasaron de 72 a 113 y en call center de 1 a 80. El aumento global fue de 14,45/min, con IC pareado del 95 % de +1,92 a +30,55. El IC del 95 % de la diferencia de borrados abarca de −36 a +7.
- **Teléfono.** i15, con 15 % de tono9 en vez del 10 % de i10 sobre rt15, sumó un error más que i10. tel300 mejoró el dev con códec frente a rb50 pero sumó dos errores más en las llamadas reales. El crudo simultáneo dio 141 errores sobre 764 palabras en las tres pasadas. i10 queda a diez errores, +1,31 puntos [−1,50 a +4,12]. Que el intervalo incluya cero no acredita empate.
- **Decisión.** i10 iguala los borrados de i15 y tel300 con menos fondo y menor WER. of300 permanece en el [frente](frente.png) por sus 65 borrados, muy lejos del límite de fondo. El resultado justifica parar en esta muestra y con estas variantes. No demuestra un límite de la arquitectura.

## Desarrollo y restricciones

| Modelo | WER mezcla % | Borrados | Fondo/min | Teléfono % | Códec % | Voz en sala dB | Limpia dB | p232 dB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| i10 | 29,75 | 27 | 30,70 | 2,83 | 4,82 | -1,01 | 41,22 | 20,30 |
| rb50 | 28,61 | 41 | 21,17 | 1,98 | 3,26 | -1,05 | 42,62 | 20,30 |
| of300 | 32,72 | 36 | 39,17 | 2,27 | 2,83 | -0,57 | 43,78 | 20,30 |
| i15 | 29,04 | 30 | 31,23 | 2,55 | 4,39 | -1,00 | 41,20 | 20,31 |
| tel300 | 29,18 | 34 | 25,94 | 2,12 | 2,69 | -0,99 | 44,39 | 20,22 |

El dev fijo usa 60 mezclas y 60 llamadas sintéticas, con 706 palabras de referencia. La prueba de códec se puntúa aparte. Las tasas de fondo de dev y real usan intervalos distintos.

Los cinco ONNX pasaron los [controles](dev.csv) de 140 salas y 393 pares p232. Máximos de cola y pausa RMS de 5,89 × 10⁻⁶ y 9,24 × 10⁻⁵, ambos bajo sus límites de 1,1 × 10⁻⁵ y 10⁻⁴. Cero recortes en bancos internos, silencio exacto y paridad de streaming a 48 kHz con salto de 320 y retardo de 704 muestras. Sin limitador ni ganancia fija. El ejecutor real no registra recortes.

## Alcance de la comprobación

Dos ajustes de 300 pasos en T4 sumaron 11 min 10 s de entrenamiento. [of300](of.audit.json) partió de i10 con LR máximo de 3 × 10⁻⁶ y 1.500 mezclas de oficina, dos o tres interferentes simultáneos a distancias simuladas, SNR de 0 a 12 dB y RT60 de 0,57 a 0,75 s. [tel300](tel.config.json) partió de rb50 con LR máximo de 2 × 10⁻⁶ y 1.800 ejemplos de identidad telefónica. Solo se entrenó con v2 train, con [272 voces disjuntas de las 38 de validación](splits.json) y sin datos del benchmark.

[Finalistas y criterios](finalists.json) fijados antes de la pasada única por modelo, con seis workers y los mismos diez identificadores por escenario. Se reutilizaron [i10](benchmark/i10-i8.json), [rb50](benchmark/rb50-i8.json) y las [referencias históricas](benchmark/rt15-sample.json) de iter8. El WER global del crudo simultáneo varió entre 40,81 % y 44,25 %. Los [intervalos pareados](real.json) de 20.000 remuestreos por grabación y escenario describen la muestra, sin corregir esa variación del reconocedor.

[Resultados por escenario](real.csv) · [Decisión y sensibilidad](selection.json) · [Verificación](verified.json) · [SHA-256](MANIFEST.sha256)
