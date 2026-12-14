# Validación perceptual de sala75 frente a Voice Isolator

En los **seis casos históricos de sala**, sala75 obtuvo **2,433 OVRL** frente a **2,951** de Voice Isolator (VI), una diferencia de **−0,518** puntos. Sala75 obtuvo mayor OVRL en **0/6** casos. En **audio real**, sala75 obtuvo **2,755** frente a **2,920** en los 38 clips comparables, con una diferencia de **−0,166** (IC95 [−0,230, −0,101]) y mayor OVRL en **6/38**. Sala75 produjo 40 salidas finitas y VI 38.

| Conjunto | n | Δ SIG | Δ BAK | Δ OVRL |
| --- | --- | --- | --- | --- |
| Iter Final | 3 | −0,494 | −0,302 | −0,586 |
| Fase A | 3 | −0,356 | −0,263 | −0,451 |
| Histórico (6 casos) | 6 | −0,425 | −0,282 | −0,518 |
| Iter2 (semilla 82161214) | 3 | −0,497 | −0,078 | −0,529 |
| Real común | 38 | −0,169 | −0,038 | −0,166 |

Δ = sala75 − VI en los mismos clips. SIG estima la calidad del habla, BAK la del fondo y OVRL la calidad global.

## Sala reverberada

Los bancos históricos contienen los mismos WAV sin ruido añadido del estudio perceptual anterior. Iter Final usa room-082, room-124 y room-125. Fase A usa 081, 094 y 123. Se renderizó sala75 sobre las entradas archivadas y se cotejaron las puntuaciones de VI y las referencias con el CSV histórico. Mix90 tiene renders en Iter Final, de modo que su fila del agregado histórico representa esos tres casos. Los tres ejemplos de Iter2 son adicionales y se mantienen fuera del agregado histórico. [Estudio perceptual anterior](../perceptual/INFORME.md) · [Banco de Iter2](../iter2/INFORME.md)

### Iter Final

| Sistema | n | SIG | BAK | OVRL |
| --- | --- | --- | --- | --- |
| Entrada | 3 | 2,490 | 2,712 | 1,827 |
| sala75 | 3 | 2,769 | 3,761 | 2,422 |
| Voice Isolator | 3 | 3,262 | 4,063 | 3,009 |
| mix90 | 3 | 2,860 | 3,772 | 2,534 |
| Medium Speech v9 | 3 | 2,633 | 2,753 | 1,929 |
| RTS | 3 | 3,094 | 3,808 | 2,732 |
| Limpia (control) | 3 | 3,463 | 3,979 | 3,139 |

### Fase A

| Sistema | n | SIG | BAK | OVRL |
| --- | --- | --- | --- | --- |
| Entrada | 3 | 2,485 | 2,686 | 1,981 |
| sala75 | 3 | 2,728 | 3,862 | 2,443 |
| Voice Isolator | 3 | 3,083 | 4,125 | 2,894 |
| Medium Speech v9 | 3 | 2,545 | 2,821 | 2,043 |
| RTS | 3 | 2,842 | 3,768 | 2,522 |
| Limpia (control) | 3 | 3,337 | 3,734 | 2,904 |

### Histórico (6 casos)

| Sistema | n | SIG | BAK | OVRL |
| --- | --- | --- | --- | --- |
| Entrada | 6 | 2,487 | 2,699 | 1,904 |
| sala75 | 6 | 2,748 | 3,812 | 2,433 |
| Voice Isolator | 6 | 3,173 | 4,094 | 2,951 |
| mix90 | 3 | 2,860 | 3,772 | 2,534 |
| Medium Speech v9 | 6 | 2,589 | 2,787 | 1,986 |
| RTS | 6 | 2,968 | 3,788 | 2,627 |
| Limpia (control) | 6 | 3,400 | 3,856 | 3,021 |

### Iter2 (semilla 82161214)

| Sistema | n | SIG | BAK | OVRL |
| --- | --- | --- | --- | --- |
| Entrada | 3 | 2,305 | 2,637 | 1,901 |
| sala75 | 3 | 2,871 | 4,026 | 2,605 |
| Voice Isolator | 3 | 3,368 | 4,103 | 3,134 |
| mix90 | 3 | 3,104 | 4,109 | 2,841 |
| Medium Speech v9 | 3 | 2,932 | 3,925 | 2,634 |
| RTS | 3 | 3,181 | 4,108 | 2,921 |
| Limpia (control) | 3 | 3,397 | 3,941 | 3,063 |

## PESQ-WB en voz seca con ruido

Se usaron exclusivamente **p232_010, p232_022 y p232_226** del bloque p232 del informe anterior. Los WAV archivados de entrada y referencia coinciden muestra por muestra con los pares del conjunto de desarrollo p232. PESQ-WB se calculó para todos los sistemas contra la misma referencia limpia a 16 kHz. La diferencia sala75 − VI fue **−0,045**. El bloque histórico de 100 pares p257 se hizo en el test prohibido por esta validación y queda excluido. El estudio anterior publicó DNSMOS para los tres p232 y aquí se añade PESQ-WB. [Selección histórica](../perceptual/INFORME.md#ejemplos-archivados-de-habla-seca-con-ruido-en-p232)

| Sistema | n | PESQ-WB | SIG | BAK | OVRL |
| --- | --- | --- | --- | --- | --- |
| Entrada | 3 | 2,110 | 2,856 | 2,842 | 2,475 |
| sala75 | 3 | 2,974 | 3,384 | 4,047 | 3,130 |
| Voice Isolator | 3 | 3,018 | 3,610 | 4,184 | 3,406 |
| mix90 | 3 | 2,982 | 3,410 | 4,068 | 3,158 |
| Medium Speech v9 | 3 | 2,876 | 3,375 | 4,041 | 3,131 |
| RTS | 3 | 2,974 | 3,305 | 3,981 | 3,034 |
| Limpia (control) | 3 | 4,644 | 3,620 | 4,100 | 3,353 |

## Audio real

Los 40 clips son los mismos del estudio real anterior. Hay 24 de DNS Challenge, 8 de reuniones AMI y 8 de entrevistas en Lagos. Las salidas archivadas de VI se generaron en CUDA con el modelo realtime en streaming FP16 y la configuración por defecto. La comparación pareada usa los 38 clips con salida válida de VI. El segundo agregado usa todos los WAV válidos de cada sistema. [Estudio real y protocolo de VI](../realworld/INFORME.md)

### Real común

| Sistema | n | SIG | BAK | OVRL |
| --- | --- | --- | --- | --- |
| Entrada | 38 | 2,737 | 2,407 | 2,059 |
| sala75 | 38 | 3,070 | 3,973 | 2,755 |
| Voice Isolator | 38 | 3,238 | 4,011 | 2,920 |
| mix90 | 38 | 3,080 | 4,001 | 2,773 |
| Medium Speech v9 | 38 | 3,052 | 3,873 | 2,709 |
| RTS | 38 | 3,102 | 3,948 | 2,768 |

### Real: todos los válidos

| Sistema | n | SIG | BAK | OVRL |
| --- | --- | --- | --- | --- |
| Entrada | 40 | 2,746 | 2,373 | 2,049 |
| sala75 | 40 | 3,078 | 3,975 | 2,766 |
| Voice Isolator | 38 | 3,238 | 4,011 | 2,920 |
| mix90 | 40 | 3,091 | 4,004 | 2,788 |
| Medium Speech v9 | 40 | 3,061 | 3,882 | 2,724 |
| RTS | 40 | 3,102 | 3,949 | 2,772 |

### Diferencias por fuente

| Fuente | n | SIG sala75 / VI | BAK sala75 / VI | OVRL sala75 / VI | Δ OVRL |
| --- | --- | --- | --- | --- | --- |
| DNS | 24 | 3,123 / 3,254 | 3,953 / 3,960 | 2,825 / 2,942 | −0,117 |
| AMI | 8 | 2,958 / 3,113 | 4,037 / 4,113 | 2,542 / 2,715 | −0,173 |
| Lagos | 6 | 3,003 / 3,342 | 3,965 / 4,078 | 2,759 / 3,110 | −0,351 |
| Real común sin repetición | 18 | 3,085 / 3,275 | 4,026 / 4,092 | 2,762 / 2,961 | −0,200 |

IC95 por percentiles de 10.000 remuestreos pareados de grupos de adquisición dentro de cada fuente, con semilla 0. Cada clip válido pesa lo mismo en las medias. «Sin repetición» exige al menos 9,01 s de audio original.

### Fallos, picos y atenuación de voz

VI devolvió **361.024 muestras no finitas** en cada uno de los clips **lagos04d y lagos05d**, desde **3,979 s** (65,4 % de cada salida). Se conservaron los estados y recuentos del registro FP16 original. [Registro histórico de fallos](../realworld/repro/vi-failures.json)

| Sistema | WAV válidos | Clips no finitos | Muestras no finitas | Clips > 0 dBFS | Muestras > 0 dBFS | Pico absoluto máximo | Mediana voz (dB) | Alertas globales | Alertas locales |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Entrada | 40 | 0 | 0 | 11 | 25822 | 1,298 (lagos03c) | 0,000 | — | — |
| sala75 | 40 | 0 | 0 | 10 | 8968 | 1,302 (lagos04c) | −1,004 | ami07 | dns03b, dns04b, dns09b, lagos02c, lagos02d, lagos05d, ami02, ami03, ami08 |
| Voice Isolator | 38 | 2 | 722048 | 8 | 30497 | 1,682 (lagos04c) | −0,303 | — | dns04b, dns09b, dns10a, dns10b, ami02, ami03, ami04 |
| mix90 | 40 | 0 | 0 | 10 | 7088 | 1,271 (lagos04c) | −1,098 | ami07 | dns02a, dns03b, dns04b, dns09b, lagos02c, lagos02d, lagos05c, lagos05d, ami01, ami02, ami03, ami05, ami08 |
| Medium Speech v9 | 40 | 0 | 0 | 8 | 11435 | 1,259 (lagos04c) | −0,797 | ami07 | dns03b, dns04b, lagos02c, lagos02d, lagos05d, ami02, ami03, ami05 |
| RTS | 40 | 0 | 0 | 10 | 8135 | 1,308 (lagos05c) | −1,404 | ami07 | dns02a, dns03b, dns04b, dns09b, lagos02c, lagos02d, lagos03c, lagos04c, lagos05c, ami01, ami02, ami03, ami05 |

Picos y voz sobre los mismos 38 clips válidos para la comparación pareada.

| Sistema | Clips > 0 dBFS | Muestras > 0 dBFS | Mediana voz (dB) |
| --- | --- | --- | --- |
| Entrada | 9 | 22564 | 0,000 |
| sala75 | 8 | 7886 | −1,004 |
| Voice Isolator | 8 | 30497 | −0,303 |

Los picos en WAV flotante por encima de 0 dBFS indican muestras que se recortarían al convertir directamente a PCM sin ajustar ganancia. La mediana de voz resume el cambio de RMS por clip en los cuadros interiores marcados por Silero VAD sobre la entrada. La alerta global marca una caída de al menos 6 dB. La local usa el peor tramo de 160 ms con probabilidad de voz de al menos 0,85 y con RMS de entrada por encima del nivel de voz del clip menos 20 dB. Se activa con una caída de al menos 12 dB y de al menos 6 dB adicionales frente a la caída global. Son indicios acústicos de atenuación y pueden incluir voz secundaria o fondo dentro de la máscara.

| Sistema | Clip | Inicio (s) | Ganancia del tramo (dB) | Caída adicional (dB) |
| --- | --- | --- | --- | --- |
| sala75 | dns03b | 4,192 | −15,4 | −11,9 |
| sala75 | dns04b | 4,320 | −76,3 | −75,2 |
| Voice Isolator | dns04b | 4,288 | −38,1 | −38,7 |
| sala75 | dns09b | 2,336 | −12,7 | −11,6 |
| Voice Isolator | dns09b | 2,336 | −17,5 | −17,9 |
| Voice Isolator | dns10a | 1,536 | −32,3 | −29,7 |
| Voice Isolator | dns10b | 1,600 | −14,2 | −13,0 |
| sala75 | lagos02c | 3,008 | −13,3 | −11,7 |
| sala75 | lagos02d | 4,256 | −12,3 | −8,5 |
| sala75 | lagos05d | 10,304 | −20,3 | −19,3 |
| sala75 | ami02 | 7,392 | −20,5 | −17,0 |
| Voice Isolator | ami02 | 7,360 | −16,9 | −14,3 |
| sala75 | ami03 | 8,512 | −24,6 | −21,8 |
| Voice Isolator | ami03 | 9,888 | −13,4 | −11,9 |
| Voice Isolator | ami04 | 9,088 | −23,8 | −23,1 |
| sala75 | ami08 | 10,144 | −13,1 | −8,6 |

En sala75, la alerta global se dio en **ami07** (−12,5 dB). El tramo de mayor caída se detectó en **dns04b**, a 4,320 s (−76,3 dB). En los 38 clips comunes, sala75 tuvo 8 alertas locales y VI 7.

## Protocolo y reproducción

- Sala75 ONNX se ejecutó en CPU, en mono a 48 kHz, con el wrapper de Iter2 (salto de 320 muestras, retardo compensado de 704, estado reiniciado y vaciado por clip). Se preservaron longitud y ganancia. Se puntuaron los WAV flotantes archivados de Iter2 para su banco adicional. [Modelo y wrapper](../iter2/INFORME.md)
- Sala y p232 usan el mismo DNSMOS P.835 no personalizado y remuestreo polifásico 48 → 16 kHz del informe perceptual, con su regla exacta de ventanas. PESQ 0.0.4 se ejecutó a 16 kHz en modo wideband con alineamiento interno. Audio real usa el mismo DNSMOS con SoXR HQ y todos los inicios enteros admisibles del informe real. Los clips cortos se duplican hasta alcanzar 9,01 s y la calibración se aplica por ventana.
- Los bancos de sala son muestras descriptivas pequeñas de clips seleccionados por cola de reverberación. DNSMOS estima calidad y está entrenado para supresión de ruido. Los clips cortos de sala se repiten para puntuarlos. Los resultados carecen de panel de escucha.
- CSVs por archivo con métricas, rutas y huellas. [Sala](dnsmos-sala.csv) · [PESQ p232](pesq-p232-dev.csv) · [Audio real y diagnóstico](real-por-archivo.csv)
- [Medias](resumen.csv) · [Diferencias por clip](deltas-pareadas.csv) · [Medias pareadas e intervalos](resumen-deltas.csv) · [Procedencia y versiones](procedencia.json) · [Integridad](MANIFEST.sha256)

Para comprobar la integridad de esta entrega, ejecutar `sha256sum --check --quiet MANIFEST.sha256` desde este directorio. El siguiente bloque regenera la entrega con los archivos locales de procedencia.

```bash
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
py=/home/ubuntu/nnnoiseless-train-venv/bin/python
"$py" evaluar.py
"$py" comparar.py
```
