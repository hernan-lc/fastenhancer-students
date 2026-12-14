# Plan coordinado de datos y entrenamiento del estudiante v2

Fecha: 2026-12-12. Estado: plan de trabajo verificado documentalmente; todavía no es evidencia de calidad del modelo.

## Decisión arquitectónica

La línea base del estudiante v2 será **FastEnhancer**, no RNNoise ni el estudiante experimental anterior. Razones verificadas:

- arquitectura streaming causal ya publicada y exportable a ONNX;
- banda completa de 48 kHz con STFT de 1024 y salto de 512;
- reconstrucción compleja de espectro, adecuada para fase;
- tamaños Tiny/Base de aproximadamente 28K/101K parámetros a 48 kHz;
- licencia MIT del código;
- latencia algorítmica comparable a RNNoise: 1024-512 = 512 muestras, 10,67 ms a 48 kHz, más el coste de cómputo.

Los pesos publicados por FastEnhancer son solo referencia. No se asume que estén libres de restricciones de datos porque parte de la receta oficial usa AI-Hub de Corea con restricciones de exportación. El objetivo es entrenar o finetunear pesos propios con corpus trazable.

## Fuentes seleccionadas para el primer corpus

### Voz limpia: usar primero

1. **LibriTTS train-clean-100**, CC BY 4.0, 24 kHz WAV, 53,78 h y 247 hablantes. Uso: train; separar por hablante/libro. Limitación: banda útil máxima 12 kHz aunque se remuestree a 48 kHz.
2. **VCTK 0.92**, CC BY 4.0, 48 kHz FLAC, 110 hablantes en cámara hemianecoica. Uso: train/validación interna por hablante; reservar `p232` y `p257` si se usa VoiceBank-DEMAND.
3. **Common Voice Scripted v27**, CC0 con términos de acceso Mozilla Data Collective. Uso posterior y selectivo por idioma/dispositivo, no como descarga indiscriminada. Requiere cuenta/aceptación, control de `client_id`, ancho de banda y ruido de fondo.
4. **AISHELL-3**, candidato de mandarín a 44,1 kHz. OpenSLR declara Apache 2.0 pero el portal del titular contiene una nota más restrictiva; queda bloqueado para uso comercial hasta resolver la discrepancia.

No usar como prueba externa LibriSpeech/LibriTTS/MLS/HiFiTTS si entran en train: todos pertenecen a la familia LibriVox.

### Ruido: usar primero

1. **RealDESED train/validation**, licencias por WAV CC0 o CC BY en `metadata.csv`; resto CC BY 4.0. 37,85 h totales, hogares reales, recolectores disjuntos. Usar train y parte de validation; mantener test oficial separado o reservar toda la familia si se quiere prueba externa.
2. **SONYC-UST v2.3**, CC BY 4.0, 48 kHz, escenas urbanas reales. Empezar por `audio-0.tar.gz` y metadatos. Filtrar voz/música/anuncios; ponderar por sensor y vecindario.
3. **freefield1010**, colección CC BY 3.0 y pistas CC0/CC BY. Empezar por metadata y lote 01. Filtrar voz, música y duplicados por ID/huella Freesound.
4. **FSD50K CC0/CC BY** como ampliación de transitorios y efectos. Descargar metadatos primero; excluir CC BY-NC y Sampling Plus del piloto comercial; deduplicar contra freefield/BSD/FUSS.
5. **MUSAN noise** como auxiliar de eventos, pero limitado a 16 kHz; no contarlo como diversidad fullband.
6. **DNS5 Freesound CC0** solo si puede reconstruirse procedencia por grabación; AudioSet/YouTube queda en cuarentena por trazabilidad insuficiente.

**SINGA:PURA etiquetado** se reserva preferentemente como test urbano externo. **DEMAND** queda fuera del train inicial si VoiceBank-DEMAND se usa como ancla de evaluación; además su licencia operativa conservadora es CC BY-SA 3.0. **ESC-50, WHAM, TAU/MAESTRO y AudioSet crudo** no se usan para train comercial por NC, trazabilidad o restricciones.

### Reverberación/RIR

1. **pyroomacoustics**, MIT, como generador principal de RIR fullband, con salas/geometrías/semillas separadas por split.
2. **Aachen AIR 1.4**, paquete con licencia MIT declarada; usar como RIR real, separando salas completas.
3. **OpenSLR 28**, Apache 2.0 declarado, 16 kHz. Usar solo tras auditoría de procedencia porque contiene RWCP/REVERB/AIR/MUSAN; nunca como evaluación independiente de esas fuentes.
4. **BUT ReverbDB RIR-only**, CC BY 4.0, 9 salas, como ampliación posterior. No descargar el paquete de voz de 117 GB.
5. Evitar train con ACE/SurrRoom/MIT IR Survey/REVERB original hasta resolver ND, NC, licencia o contrato.

## Evaluación externa y controles

- **Xiph validation**: solo control de regresión y desarrollo. No es test externo nuevo.
- **final3/final2 anteriores**: consumidos; no usar para entrenar, seleccionar, calibrar ni diseñar v2.
- **VoiceBank-DEMAND test**: primera comprobación ligera con referencia a 48 kHz, sin entrenar con esos hablantes/ruidos. No usarlo para transferencia definitiva.
- **FLEURS validation/test**: validación/test externas de idiomas y hablantes; usar validation para diagnóstico y test bloqueado una sola vez si el resultado lo justifica.
- **AMI/CHiME-6**: condiciones reales de reunión y micrófono distante, principalmente escucha/WER/pérdida de voz, porque no hay referencia limpia exacta en todos los canales.
- **SINGA:PURA**: test urbano externo de ruido real si se reserva completo desde el inicio.
- **EARS/DAPS/URGENT**: útiles para investigación no comercial o condiciones específicas, pero no entran en la ruta comercial por licencias NC/NC-SA.

## Contrato de señal

Objetivo inicial: reducción de ruido monofónica a 48 kHz que preserve voz, consonantes, habla suave, acústica temprana y nivel natural. No entrenar dereverberación completa por defecto.

- Entrada: voz convolucionada con RIR + ruido, con degradaciones de canal/códec aplicadas coherentemente.
- Objetivo conservador principal: la misma voz con RIR completo y sin ruido.
- Ablación posterior: objetivo directo+primeros 50 ms para dereverberación parcial.
- Solo ruido: objetivo cero.
- Voz limpia: objetivo igual a la entrada antes de degradación de canal si el canal forma parte del dispositivo; si la degradación es daño a eliminar, el objetivo queda lineal y se evalúa por separado.
- Solape de voces: fuera del objetivo inicial salvo que el producto defina conservar todas las voces o seleccionar una voz por proximidad/identidad.

## Particiones obligatorias

1. Separar antes de mezclar, nunca después.
2. Voz por hablante/libro/sesión; ruido por grabación original/recolector/sensor/entorno; RIR por sala física y semilla/geometría.
3. Toda variante recortada, remuestreada, comprimida o duplicada hereda el grupo de la grabación madre.
4. Validation y test se congelan con hashes, manifiestos y semillas antes de entrenar.
5. Si una licencia, procedencia o identidad es incierta, el archivo va a cuarentena; no se reparte como split independiente.
6. VoiceBank-DEMAND implica excluir DEMAND de train o demostrar que las grabaciones exactas no se solapan; la opción conservadora inicial es excluir DEMAND.

## Receta inicial de aumentación

Punto de partida, no resultado medido:

- 10 % voz limpia sin ruido;
- 10 % solo ruido;
- 5 % silencio o pausas largas;
- 75 % mezcla voz+ruido;
- dentro de mezclas: 20 % SNR [-5,0), 50 % [0,15), 30 % [15,30] dB;
- 50 % de escenas con RIR; la mitad reales y la mitad sintéticas cuando haya suficientes reales;
- low-pass dinámico a 8/16/22,05/24/32/44,1 kHz en una minoría, aplicado a entrada y objetivo;
- EQ causal suave aplicado coherentemente a mezcla y objetivo;
- una sola ronda de Opus/AAC/MP3 en una minoría posterior, compensando retardo por calibración;
- clipping/AGC/pitch solo en experimentos acotados, porque pueden crear etiquetas ambiguas.

## Implementación pendiente

1. Terminar descargas y verificar checksums/tamaños.
2. Extraer y normalizar inventario a 48 kHz mono FLAC/WAV con manifest por archivo: fuente, licencia, autor/atribución, URL, hash, frecuencia original, grupo de partición, duración y banda efectiva.
3. Implementar en FastEnhancer:
   - mezcla con RIR y objetivo configurable;
   - cuotas de limpio/solo ruido/silencio;
   - manifiestos de train/validation/test por grupo;
   - validación congelada reproducible;
   - aumentación de canal y posteriormente códecs.
4. Entrenar primero FastEnhancer-Tiny/Base en una corrida corta de humo y medir iteraciones/segundo, memoria y pérdida.
5. Entrenar candidato serio solo después de que el inventario y las particiones pasen auditoría.
6. Comparar contra RNNoise best+phase, GTCRN, FastEnhancer publicado y Voice Isolator en coste, latencia, preservación y ruido residual. No integrar en nnnoiseless sin ganar en validación externa y sin revisar licencias finales.

## Riesgos principales

- LibriTTS y MLS son lectura LibriVox; no cubren conversación real sin augmentación suficiente.
- La mayoría de ruido Freesound exige filtrado de voz/música y deduplicación transversal.
- El campo `Rights` de DEMAND es contradictorio; usar lectura BY-SA conservadora o evitarlo.
- Las RIR a 16 kHz no aportan banda completa; pyroomacoustics no sustituye completamente salas reales.
- La licencia MIT de FastEnhancer cubre el código, no automáticamente los pesos publicados ni los datos usados por terceros.
- El cuello de entrenamiento puede ser E/S de audio; el pipeline debe medir utilización de GPU y no ocultarla.
