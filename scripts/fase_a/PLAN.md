# Control de dereverberación a 48 kHz

Partimos del commit 60f9807. El entrenamiento consume exclusivamente los manifiestos
train de v2. Los diagnósticos y todas las comparaciones utilizan valid. Las semillas
son 67130413 (Tiny), 414 con el mismo prefijo (prueba de pares), 415 (inicialización,
sorteos de entrenamiento), 416 y 417 (monitor), 418 (comparación), 419 y 420
(pruebas de red), 421 (bootstrap). El banco de 140 casos reserva un final
de 600 ms sin voz fuente. Se aplica un fundido de salida de 5 ms antes de convolucionar.
Las pruebas internas de A1 y del monitor pueden compartir salas de validación con A3.

## Decisión previa al resultado de A2

* Comparar arranques con 150 actualizaciones sobre los mismos segmentos de 2 s.
  Elegir por pérdida de validación RTS, comprobando que se conserve la voz.
  El piloto compara recetas de arranque, cada una con su LR. Reiniciar para
  los brazos largos. Usar 10 000 pasos de 16 × 1 s (contexto de v9) por brazo.
* Comparación principal en streaming. Media de RMS por caso en la ventana
  [100,500) ms desde el final seco alineado, en sala sin ruido. Bootstrap
  pareado por split_group de la RIR, 10 000 remuestreos. También informar
  nivel de voz activa y cociente de cola normalizado por voz para controlar
  la posible atenuación global.
* Avanzar a B si el IC 95 % del cambio de cola frente a v9 queda bajo
  cero y se conserva voz. Interpretamos «sin destrozar» como error RMS
  medio limpio ≤0,022 (referencia de v10), mediana de nivel limpio por encima
  de −3 dB y menos del 5 % de voces limpias con caída superior a 6 dB.
  Comprobar y comunicar también la distorsión y las pérdidas en mezclas.
  Estos umbrales operativos sirven para investigar la cabeza, no para
  recomendar despliegue. Mantener como objetivo de B el mejor de A según
  cola y preservación. Una semilla de entrenamiento por brazo.
* Casos de escucha elegidos por energía de entrada cerca de los percentiles
  50, 80 y 95. Salidas flotantes, sin limitación ni ajuste de ganancia.

## Fase B

Al cumplir RTS el criterio se activó B. El control seco seguía en curso.
El piloto FIR sobre RTS eligió conservar la máscara. Para el entrenamiento
completo, cambiar a seco solo si mejora tanto la cola normalizada como la
preservación de voz limpia y la ganancia dry frente a RTS. Dar prioridad a RTS
cuando haya conflicto entre esas vistas. Misma inicialización desde v9 y
mismos índices desde el primer paso, sin continuar desde el piloto.

El filtro utiliza 128 bandas de cuatro bins, ocho coeficientes complejos por banda
y retardos de 10 a 3 saltos de 320 muestras. Resta la predicción en STFT lineal
y aplica la máscara de la rama habitual al residuo comprimido. La prueba de
dos pasadas añade v9 congelado en serie antes del filtro y comparte análisis
y síntesis. Lleva estados y pesos separados. No es una réplica de DeepFilterNet.

El control seco a 10 000 pasos superó a RTS en cola y ganancia seca, con
más error limpio y clipping. Por ese conflicto se mantiene el brazo con
RTS y se añade un brazo completo con seco para probar también el objetivo
ganador en cola. La cascada usa RTS. La comparación con seco se añadió
después de observar A. Sus intervalos son exploratorios.
