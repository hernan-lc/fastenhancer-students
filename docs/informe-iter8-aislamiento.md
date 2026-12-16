# Iter8 · 79 borrados reales con 8,72 palabras de fondo/min

**Elijo [i10.onnx](i10.onnx) y [sus pesos](i10.pth)** para minimizar los borrados con WER ≤ 35 % y fondo ≤ 10/min. Es la interpolación de 90 % de rt15 y 10 % de tono9. En las 30 grabaciones reales evita 55 de los 71 borrados que separaban rt15 del crudo histórico, un 77,5 %. Quedan 16. Es el mejor finalista en teléfono real, aunque **ninguno iguala al crudo en las diez llamadas**. i10 también incumple la meta telefónica del dev.

**[rb50](rb50.onnx) es la alternativa si prima el WER o se exige teléfono dev ≤ 2 %.** Reduce el WER global a 29,12 % y admite 7,41 palabras de fondo/min. Con i10 se evitan otros cinco borrados, a cambio de 12 sustituciones y 15 inserciones adicionales. rb50 acierta siete palabras más. Las copias [best.onnx](best.onnx) y [best.pth](best.pth) son idénticas a i10.

| Modelo | WER real % | Borrados reales | Fondo real/min | Tel. real % | Tel. dev % |
|---|---:|---:|---:|---:|---:|
| Crudo histórico | 41,29 | 63 | 69,04 | 18,46 | 1,98 |
| duo2 | 50,30 | 588 | 2,75 | 54,45 | 4,39 |
| rt15 | 35,11 | 134 | 6,45 | 23,82 | 2,41 |
| [a300](benchmark/a300-i8.json) | 30,35 | 86 | 11,59 | 23,17 | **1,27** |
| [rb50](benchmark/rb50-i8.json) | **29,12** | 84 | **7,41** | 20,42 | 1,98 |
| [i10](benchmark/i10-i8.json) | 29,81 | **79** | 8,72 | **19,76** | 2,83 |
| Krisp Default en los 30 clips | 23,54 | 65 | 3,34 | 17,67 | — |

Los destacados comparan los tres finalistas. Cada uno se procesó una vez, con seis workers e idénticos 30 IDs. Las filas de crudo histórico y Krisp Default usan el [informe previo de rt15](benchmark/rt15-sample.json). Los controles que recalcula el ejecutor varían ligeramente entre pasadas. Sobre las mismas entradas crudas se miden 62, 62 y 65 borrados con a300, rb50 e i10, respectivamente. Con el crudo simultáneo de i10 la diferencia es de 14 borrados. El crudo telefónico da siempre 141 errores sobre 764 palabras. Se mantienen los tres informes originales y se usan los controles simultáneos en las diferencias pareadas. Las referencias publicadas de corpus completo no entran en esta comparación.

![Frente de desarrollo y resultados reales](frente.png)

La línea verde une los puntos no dominados en borrados y fondo dentro del intervalo mostrado. Las cruces incumplen las pausas. La línea discontinua del dev recorre la interpolación. La zona verde del benchmark indica el límite de fondo. Las escalas y los denominadores cambian entre paneles.

## Veredicto sobre el límite

**Se puede mejorar sustancialmente el punto de rt15. La saturación observada es local a estas variantes.** En el frente real, de rt15 a rb50 se evitan 50 borrados por 0,96 palabras de fondo/min adicionales. La pendiente es de 52,32 borrados evitados por unidad de fondo/min. De rb50 a i10 cae a 3,81, con cinco borrados menos y 1,31 palabras de fondo/min más. a300 admite más fondo y tiene más borrados que ambos. Son cocientes descriptivos entre modelos distintos. Intentar extrapolarlos hasta 63 borrados sería injustificado. No hay demostración de un límite estructural de la arquitectura.

- **Mejora global de i10.** Frente a rt15 hay 55 borrados, 104 sustituciones y 9 inserciones menos. El WER baja 5,29 puntos, con intervalo pareado del 95 % de −8,40 a −2,52. El cambio de borrados es −55 [−100 a −14] y el de fondo es +2,27/min [−1,43 a +6,53]. Mejoran 22 grabaciones, empatan tres y empeoran cinco. Entre i10 y rb50 el cambio de borrados es −5 [−18 a +8]. La posición relativa es incierta.
- **Robustez y distribución.** Al retirar una grabación cada vez, i10 y rb50 cumplen ambos límites globales en las 30 variantes de 29 archivos. En i10 el WER varía de 28,02 a 30,94 % y el fondo de 5,18 a 9,39/min. Se recuperan 41 borrados en call center, 11 en teléfono y tres en oficina frente a rt15. Oficina aporta 72 de las 73 palabras de fondo de i10 y registra 17,79/min. Si el límite se exigiera por escenario, ningún finalista pasaría. [Sensibilidad](sensitivity.json)
- **Telefonía.** i10 corrige 31 de los 41 errores de exceso de rt15, un 75,6 %. Empata al crudo en 27 borrados y produce cuatro inserciones menos, pero suma 14 sustituciones más. Quedan 151 errores frente a 141, una diferencia de +1,31 puntos [−1,50 a +4,12]. Frente al crudo, dos llamadas mejoran, tres empatan y cinco empeoran. Al retirar una llamada cada vez la desventaja persiste entre +0,58 y +2,32 puntos. La evidencia permite hablar de mejora parcial. El objetivo de no empeorar el audio telefónico sigue abierto.
- **El dev no ordena bien la telefonía real.** El mejor resultado de teléfono sintético, a300, da el peor resultado telefónico real de los tres. El ganador real por borrados y por telefonía es una interpolación sin entrenamiento nuevo. Los ajustes con códec sí mejoran la fidelidad de las señales simuladas. No se puede atribuir causalmente a la simulación la reducción de errores reales de rb50.

**Parada.** El barrido de 5 a 25 % dejó de mejorar conjuntamente a partir del 10 %. Se exploraron dos ajustes desde rt15, sus pasos intermedios y combinaciones de pesos. Los tres finalistas quedaron fijados antes de la única pasada real por cada uno. No se buscó un cuarto modelo tras conocer los resultados. Para comprobar una mejora posterior se necesitará validación independiente.

[Escucha comparada](ejemplos/index.html) · [Tabla del dev](comparacion.csv) · [Resultados reales](real.csv) · [Pendientes](pendientes.csv) · [Selección previa](finalists.json) · [SHA-256](MANIFEST.json)

**Comprobación del modelo seleccionado.** i10 da −1,013 dB de voz en sala, cola RMS 0,000002695, pausa RMS 0,000066156, limpia 41,22 dB y p232 20,30 dB. Cero muestras recortadas en los bancos internos y silencio exactamente nulo. El máximo absoluto frente a PyTorch es 0,00003604 y el RMS máximo 0,00000275. Se verificaron el estado, la causalidad y el reinicio del ONNX. [Controles de i10](i10.gates.json) · [Paridad](i10.parity.json)
