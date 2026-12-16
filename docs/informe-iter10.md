# Iter10 · Menos errores en oficina, con más borrados

**Mantengo i10.** Tras dos entrenamientos largos y una pasada real por cada uno de los tres finalistas, ninguno cumplió el criterio de sustitución. [best.onnx](best.onnx) y [best.pth](best.pth) son copias idénticas de i10. Se conserva también el finalista con menor WER global, [rc05.onnx](rc05.onnx) y [rc05.pth](rc05.pth), para comparar el coste en borrados.

**rc05** registró **28,36 % de WER, 7,17 palabras de fondo/min y 87 borrados**. Cumple los dos primeros objetivos, pero excede en ocho el máximo de 79. Frente a i10 ahorró 30 sustituciones y 24 inserciones a cambio de esos ocho borrados, un saldo de 46 errores menos sobre 3.173 palabras. Ningún finalista igualó al crudo en teléfono ni mejoró dos de las tres métricas globales sin empeorar la restante. Se cierra iter10 sin probar más candidatos.

## Benchmark real de 30 grabaciones

| Modelo | WER % | Borr. | Ins. | Sust. | Fondo/min | Ofic. WER % | Ofic. fondo/min | Tel. % | Err. tel. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crudo histórico | 41,29 | 63 | 717 | 530 | 69,04 | 67,79 | 75,62 | 18,46 | 141 |
| Krisp Default | 23,54 | 65 | 164 | 518 | 3,34 | 38,63 | 5,93 | 17,67 | 135 |
| **i10** | 29,81 | 79 | 226 | 641 | 8,72 | 53,01 | 17,79 | 19,76 | 151 |
| rb50 | 29,12 | 84 | 211 | 629 | 7,41 | 50,15 | 14,83 | 20,42 | 156 |
| rc05 | 28,36 | 87 | 202 | 611 | 7,17 | 47,71 | 14,33 | 20,68 | 158 |
| if35 | 30,07 | 96 | 212 | 646 | 5,61 | 51,68 | 11,12 | 22,25 | 170 |
| if25 | 31,39 | 132 | 247 | 617 | 9,32 | 53,92 | 18,29 | 21,86 | 167 |

Los [tres finalistas](finalists.json) y el [motivo de selección](criterio.md) quedaron fijados a las 19:49:32 UTC del 16 de diciembre de 2026. La primera pasada comenzó a las 19:49:39. Se verificaron las huellas, los mismos diez identificadores por escenario, seis trabajadores y cero grabaciones reanudadas por candidato. Los controles proceden de [i10](benchmark/i10-i8.json), [rb50](benchmark/rb50-i8.json) y [crudo y Krisp Default](benchmark/rt15-sample.json) de iter8.

- **Oficina explica la ventaja de rc05.** El WER descendió de 53,01 % a 47,71 %. Hubo 36 sustituciones y 26 inserciones menos, pero 10 borrados más. El fondo pasó de 72 a 58 palabras. En el centro de llamadas hubo dos borrados menos y en teléfono se mantuvieron los 27. Frente a rb50, rc05 redujo el WER global en 0,76 puntos y el fondo en 0,24/min, con tres borrados adicionales.
- **if35 fue el finalista que dejó pasar menos fondo.** En oficina bajó de 72 a 45 palabras y en el total de 73 a 47. Sumó 17 borrados frente a i10, de los cuales diez corresponden al centro de llamadas, cinco a teléfono y dos a oficina. if25 empeoró las tres métricas globales. De sus 53 borrados adicionales, 39 se produjeron en el centro de llamadas.
- **Teléfono sigue abierto.** El crudo simultáneo tuvo 141 errores sobre 764 palabras en las tres pasadas. El mejor finalista en llamadas, rc05, tuvo 158. Sus siete errores adicionales frente a i10 fueron sustituciones. if25 pasó del mejor WER telefónico sintético entre los finalistas al segundo puesto real.

### Incertidumbre frente a i10

Las diferencias se calculan antes del redondeo. Un valor negativo indica una reducción. Los corchetes muestran intervalos pareados del 95 % con 20.000 remuestreos estratificados por escenario. La última columna cuenta grabaciones según el cambio en errores totales.

| Modelo | Δ WER (pp) | Δ borrados | Δ fondo/min | Menos / igual / más errores |
|---|---:|---:|---:|---:|
| rc05 | -1,45 [-4,39 a 1,02] | 8 [-16 a 30] | -1,55 [-5,55 a 2,26] | 11 / 7 / 12 |
| if35 | 0,25 [-3,07 a 3,02] | 17 [-6 a 44] | -3,11 [-11,56 a 2,82] | 9 / 6 / 15 |
| if25 | 1,58 [-1,16 a 4,12] | 53 [5 a 123] | 0,60 [-1,97 a 3,24] | 10 / 9 / 11 |

![Cambios de WER, fondo y borrados frente a i10](diferencias.png)

Al omitir una grabación cada vez, rc05 mantuvo menor WER (−1,88 a −0,46 puntos) y menos fondo (−2,40 a −0,12/min), siempre con más borrados (+3 a +15). Los tres intervalos de remuestreo de rc05 incluyen cero. El WER global del crudo simultáneo varió entre 40,97 % y 42,07 %. Los intervalos describen esta muestra y no corrigen la variabilidad del reconocedor entre ejecuciones ni el uso previo de estas grabaciones en otras iteraciones.

[Recuentos por escenario](real.csv) · [Comparaciones pareadas](real.json) · [Decisión y sensibilidad](selection.json) · [Verificación de las pasadas](verified.json)

## Desarrollo y entrenamiento

Se completaron dos entrenamientos con inicializaciones distintas en la Tesla T4 con 4.800 actualizaciones y 24.000 mezclas nuevas de oficina. Las trayectorias finales suman 2 h 31 min 23 s. Los dos reinicios de la VM obligaron a repetir unos cinco minutos adicionales, dentro del presupuesto de seis horas. Se recuperaron la red, AdamP y la escala de precisión mixta desde los pasos 800 de curso y 400 de foco. Las interrupciones ocurrieron antes del benchmark. Se repitió la evaluación interna incompleta de ic05 y se comprobaron los hashes de los resultados anteriores. [Recuperación](recovery.json)

- **curso** arrancó desde tono9 y progresó de uno a cuatro interferentes en 2.600 pasos. Usó 13.000 mezclas de oficina con 267 voces distintas, SNR de 0 a 15 dB y respuestas de sala independientes con RT60 de 0,19 a 0,75 s. Los pasos directos dejaron pasar demasiado fondo. rc05 combina 95 % de rb50 y 5 % del paso 2.000.
- **foco** arrancó desde rb50 y usó de dos a cuatro interferentes durante 2.200 pasos, con 11.000 mezclas y 269 voces. Se reforzó la protección de la principal cuando los niveles eran parecidos y se penalizó el fondo residual durante el solape. El último paso redujo el fondo de oficina simulado a 9,49/min con 51 borrados. if35 combina 65 % de i10 y 35 % del paso 1.200. if25 combina 75 % de i10 y 25 % del paso 2.200.

Solo se usó v2 train para gradientes. Sus 272 hablantes son disjuntos de los 38 de validación. El benchmark quedó fuera del entrenamiento y de la selección interna. [Particiones](splits.json) · [Auditoría de curso](curso.audit.json) · [Auditoría de foco](foco.audit.json) · [Método](metodo.md)

### Bancos internos

Las tres primeras métricas corresponden a las 60 mezclas históricas. Las tres siguientes corresponden a las 60 mezclas de oficina con dos a cuatro interferentes. Comparten 706 palabras de referencia y usan decodificadores distintos para WER. Fondo/min cuenta palabras durante intervalos de solo secundaria. Teléfono y códec se evalúan por separado. La negrita identifica los finalistas. La última columna indica si el modelo cumple las restricciones técnicas o qué prueba falló.

| Modelo | WER % | Borr. | Fondo/min | Ofic. WER % | Borr. | Fondo/min | Tel. % | Códec % | Pasa |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Crudo | 50,42 | 19 | 98,45 | 58,92 | 50 | 55,44 | 1,98 | 2,83 | — |
| i10 | 29,75 | 27 | 30,70 | 50,14 | 20 | 20,98 | 2,83 | 4,82 | Sí |
| rb50 | 28,61 | 41 | 21,17 | 50,00 | 32 | 23,97 | 1,98 | 3,26 | Sí |
| curso600 | 37,39 | 31 | 45,52 | 55,38 | 37 | 36,46 | 1,84 | 2,69 | Sí |
| curso1200 | 37,11 | 37 | 45,52 | 55,67 | 36 | 32,97 | 2,27 | 2,97 | Recorte |
| curso2000 | 36,54 | 28 | 38,11 | 53,26 | 38 | 31,47 | 2,12 | 2,97 | Sí |
| curso2600 | 33,00 | 39 | 35,99 | 51,56 | 24 | 28,47 | 2,27 | 2,69 | Sí |
| foco600 | 26,35 | 64 | 4,23 | 50,00 | 25 | 10,49 | 2,97 | 3,12 | Sí |
| foco1200 | 26,63 | 56 | 12,17 | 48,73 | 51 | 12,49 | 2,41 | 2,97 | Sí |
| foco1800 | 29,18 | 50 | 12,17 | 46,32 | 50 | 7,49 | 2,69 | 2,83 | Pausa |
| foco2200 | 28,19 | 52 | 10,59 | 47,73 | 51 | 9,49 | 1,56 | 2,83 | Sí |
| **rc05** | 27,90 | 36 | 22,76 | 47,17 | 45 | 12,99 | 2,41 | 2,97 | Sí |
| rc07 | 29,75 | 31 | 21,70 | 50,42 | 34 | 18,48 | 2,41 | 3,40 | Sí |
| rc10 | 29,60 | 35 | 28,05 | 51,84 | 24 | 21,98 | 2,27 | 3,40 | Sí |
| ic05 | 28,61 | 33 | 37,05 | 52,27 | 19 | 23,48 | 2,12 | 4,25 | Sí |
| if20 | 29,04 | 32 | 31,23 | 49,43 | 31 | 19,98 | 2,55 | 3,12 | Sí |
| **if35** | 27,90 | 38 | 22,23 | 50,57 | 32 | 18,48 | 2,41 | 2,69 | Sí |
| ft12 | 31,59 | 38 | 23,29 | 46,88 | 46 | 9,49 | 2,12 | 2,55 | Pausa |
| **if25** | 29,04 | 32 | 23,29 | 50,85 | 38 | 22,48 | 1,84 | 3,12 | Sí |

### Restricciones de streaming

Los límites son voz en sala ≥ −1,3 dB, cola y pausa RMS ≤ 11 y 100 respectivamente en millonésimas, SI-SDR limpia ≥ 38 dB, p232 ≥ 19,9 dB y cero recortes. Se evaluaron 140 salas y 393 pares p232.

| Modelo | Voz sala dB | Cola × 10⁶ | Pausa × 10⁶ | Limpia dB | p232 dB | Recortes |
|---|---:|---:|---:|---:|---:|---:|
| i10 | -1,01 | 2,69 | 66,16 | 41,22 | 20,30 | 0 |
| rb50 | -1,05 | 2,43 | 92,37 | 42,62 | 20,30 | 0 |
| rc05 | -1,01 | 2,31 | 82,85 | 42,80 | 20,31 | 0 |
| if35 | -0,94 | 1,94 | 62,29 | 42,23 | 20,33 | 0 |
| if25 | -0,97 | 1,99 | 65,84 | 41,90 | 20,33 | 0 |

Los tres ONNX pasan silencio exacto, reinicio, causalidad y paridad con PyTorch a 48 kHz con salto de 320 y retardo de 704 muestras. Cero recortes en los bancos internos. El ejecutor real no registra recortes. No se aplicó ganancia posterior ni limitador.

[Tabla completa de dev](dev.csv) · [Informe rc05](benchmark/rc05-i10x.json) · [Informe if35](benchmark/if35-i10x.json) · [Informe if25](benchmark/if25-i10x.json) · [SHA-256](MANIFEST.sha256)
