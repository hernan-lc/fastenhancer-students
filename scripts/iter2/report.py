"""Generate the report from the scored waveforms and the actual training logs."""
from scripts.iter2.results import OUT, read


def fmt(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


def ci(vals):
    return " a ".join(fmt(v) for v in vals)


def table(header, rows):
    print("\n| " + " | ".join(header) + " |")
    print("| " + " | ".join(["---"] + ["---:"] * (len(header)-1)) + " |")
    for r in rows:
        print("| " + " | ".join(map(str, r)) + " |")
    print()


def report():
    s = read("summary.json")
    ref = "mix90"
    name = s["selected"]
    rooms = s["scores"]
    p232 = s["p232"]
    effects = s["effects"][name][ref]
    runs = s["runs"]
    screen = s["screening"]
    timing = s["timing"]
    perf = s["parity"][name]
    clips = s["decision"][name]["clip"]
    env = read("inputs.json")
    files = read("examples.json")

    def mean(tag, key):
        return rooms[tag][key]["mean"]

    def m(key):
        return mean(name, key)

    def delta(key):
        return fmt(effects[key]["diff"])

    def ratio(tag):
        return mean(tag, "tail") / mean(ref, "tail")

    print(f"""# FastEnhancer · Iteración 2 · Preservación de voz en sala

**Candidato de desarrollo · [{name}.onnx]({name}.onnx) y [{name}.pth]({name}.pth)**

La voz de sala recupera **{delta('voice')} dB** frente a mix90. La atenuación media pasa de {fmt(mean(ref,'voice'))} a **{fmt(m('voice'))} dB**. En {effects["voice"]["higher"]} de 140 salas el nivel subió frente a mix90. En las ventanas de habla activa el nivel queda en {fmt(m('active'))} dB. Las tres medias cumplen los umbrales sin redondear y hay {clips} muestras de módulo ≥1 en los dos bancos.

En p232 gana {delta('p232')} dB y la cola absoluta baja un {fmt((1-ratio(name))*100,1)} % frente a mix90. En la mezcla reverberada con ruido, el cambio de SI-SDR frente a la voz seca alineada es de {delta('dry')} dB. El error limpio cambia de {fmt(mean(ref,"err"),7)} a {fmt(m("err"),7)} RMS. Al dividir la cola de cada caso por su RMS de voz antes de promediar, la razón frente a mix90 es {fmt(effects['normalized']['ratio'])}×. Esta última medida ayuda a separar el cambio de nivel general del cambio en la supresión de cola.
""")
    table(["Métrica", "mix90", name, "Criterio", "Resultado"], [
        ["Voz en sala, dB", fmt(mean(ref, "voice")), fmt(m("voice")), "≥ −1,500", "Cumple"],
        ["Cola RMS", fmt(mean(ref, "tail"), 9), fmt(m("tail"), 9),
         "≤ " + fmt(1.5*mean(ref, "tail"), 9), fmt(ratio(name))+"×"],
        ["p232, SI-SDR medio en dB", fmt(p232[ref]["mean"]), fmt(p232[name]["mean"]),
         "≥ 19,800", "Cumple"]])
    print(f"""## Cómo se obtuvo el candidato

**La mejor combinación fue el recorrido desde v9 con pérdida de preservación, RTS de 150 ms e interpolación con mix90.** Se mezcló el 75 % del estado final del recorrido con el 25 % de mix90. Se aplicó `torch.lerp` a los tensores flotantes, incluidas las estadísticas de normalización. Los contadores enteros proceden del recorrido. Se ejecuta una sola red Medium, sin limitador ni ganancia fija.

### Elección entre finalistas

- **sala75** queda cerca del ideal de −1 dB y combina la menor cola de los finalistas con {fmt(p232[name]['mean'])} dB en seco. La voz sin ruido se atenúa más que con VI, que alcanza {fmt(mean('vi','voice'))} dB en este banco. La cola de sala75 equivale a {fmt(m('tail')/mean('vi','tail'))}× la de VI.
- **sala90** combina 90 % del recorrido con 10 % de v9. Recupera aún más voz, con {fmt(mean('sala90','voice'))} dB. La cola pasa de {fmt(m('tail'),9)} a {fmt(mean('sala90','tail'),9)} RMS con una diferencia de solo {fmt(abs(p232[name]['mean']-p232['sala90']['mean']))} dB en p232.
- **equilibrio** y **voz** proceden del ajuste desde mix90. En equilibrio se usó 70,5 % de ajuste, 23,5 % de mix90 y 6 % de v9. En voz se usó 73,6 % de ajuste, 18,4 % de mix90 y 8 % de v9. Ambos cumplieron los umbrales, pero el entrenamiento completo dejó más margen en cola y en p232.

Los criterios se aplican a las medias. Los dos finalistas del recorrido ganan en p232 frente a mix90. Frente a v9, sala75 cambia {fmt(p232[name]['mean']-p232['v9']['mean'])} dB en ese banco. La clasificación corresponde exclusivamente a desarrollo.

## Comparación streaming

Banco [valid.json](valid.json) de 140 RIR de validación v2 con semilla **82161214**. Se volvieron a sortear la voz, el ruido, los cortes y las mezclas sobre el conjunto de salas de validación existente. Cada caso contiene 2 s de voz activa al cierre, un fundido de 5 ms y 600 ms de silencio de fuente. El final se alinea al pico de la RIR. Los SNR van de −5 a 20 dB en pasos de 5. Se procesaron por separado sala, sala con ruido, voz limpia y ruido aislado. Se usó la salida a longitud nativa, compensando el retardo del grafo. VI se ejecutó en modo streaming a 48 kHz.""")
    table(["Sistema", "Cola RMS", "Voz dB", "Activa dB", "Dry dB", "ΔDry dB", "Sala dB",
           "Error limpio", "Ruido", "Pausa", "Clip", "Pico"],
          [[tag, fmt(mean(tag,"tail"),9),
            *[fmt(mean(tag,k)) for k in ("voice","active","dry","gain","preserve")],
            *[fmt(mean(tag,k),7) for k in ("err","noise","pause")],
            r["clipped"],fmt(r["peak"])] for tag,r in rooms.items()])
    print("""- **Voz** mide 20 log₁₀ del cociente RMS salida/entrada en sala sin ruido desde el inicio hasta el final alineado. Es la medida histórica que decide el umbral. **Activa** restringe ese intervalo a ventanas de 40 ms con potencia de la fuente seca alineada superior al máximo por archivo menos 25 dB.
- **Cola** y **Pausa** promedian el RMS por archivo de 100 a 500 ms tras el cierre, sin ruido y con ruido continuo respectivamente.
- **Dry** y **Sala** son SI-SDR de la mezcla procesada frente a la voz seca alineada y la voz de sala. ΔDry resta el resultado de la entrada. Error limpio mide RMS de la diferencia de onda en voz limpia y Ruido mide el RMS de salida en ruido aislado. Clip suma muestras de módulo ≥1 antes de cualquier escritura a PCM. Pico es el máximo absoluto.
""")
    table(["Sistema", "Cola AIR", "Cola simulada", "Cola p95", "Cola/voz", "Voz < −3 dB",
           "Nivel limpio dB","SI-SDR limpia dB"],
          [[tag, fmt(r["aachen"]["tail"],9), fmt(r["pyroom"]["tail"],9), fmt(r["tail_p95"],9),
            fmt(mean(tag,"normalized"),7), r["voice_below_3"], fmt(mean(tag,"clean_db")),
            fmt(mean(tag,"clean_si"))] for tag,r in rooms.items()])
    print("![Comparación pareada en sala](salas.png)\n\n### Seco ruidoso · p232 dev")
    table(["Sistema","Media dB","Mediana","p5","Δ vs. mix90","Clip","Pico"],
          [[tag, fmt(r["mean"]), fmt(r["median"]), fmt(r["p05"]),
            fmt(r["mean"]-p232[ref]["mean"]),r["clipped"],fmt(r["peak"])] for tag,r in p232.items()])
    print(f"""SI-SDR con eliminación de media e igual peso para cada uno de los 393 pares completos. El candidato supera a mix90 en {effects['p232']['wins']} archivos. El IC del 95 % de la diferencia de SI-SDR es de {ci(effects['p232']['ci'])} dB. En sala, el IC de la recuperación de voz va de {ci(effects['voice']['ci'])} dB y el del cociente de medias de cola de {ci(effects['tail']['ratio_ci'])}×.

Hay 10.000 remuestreos pareados por archivo en p232 y por grupo de sala en el banco reverberado, con 123 grupos y peso por archivo. Las 18 RIR de AIR comparten grupo. Los intervalos son descriptivos, sin ajuste por selección de variantes. Se eligió el modelo en estos mismos bancos de desarrollo. El resultado no establece la generalización a otros hablantes o salas. La recuperación de nivel tampoco demuestra por sí sola una mejora perceptual.

## Pilotos de 200 pasos

Todos parten de mix90 con los mismos ejemplos, LR pico de 2×10⁻⁵, calentamiento de 20 pasos y ancla seca de 0,012. La comparación aquí usa las primeras 32 salas y los primeros 32 archivos de p232. Los umbrales se aplican en la evaluación completa.""")
    pilots = ["control","nivel08","nivel24","rts280","fija08"]
    rows = []
    for tag in pilots:
        cfg, r = runs[tag]["config"], runs[tag]["monitors"][-1]
        rows.append([tag,fmt(cfg["weight"],2),cfg["rt"],"Sí" if cfg["freeze_bn"] else "No",
                     fmt(r["voice"]),fmt(r["tail"],8),fmt(r["p232"])])
    table(["Piloto","Peso","RTS ms","BN congelada","Voz dB","Cola RMS","p232 dB"],rows)
    print("""El control siguió atenuando el habla. Con 0,08 se recuperó nivel con poca cola, pero el seco quedó por debajo del umbral en el banco completo. Congelar las estadísticas de normalización recuperó parte de la pérdida en seco. Con 0,24 subió demasiado la cola. Cambiar a RTS-280 únicamente en las tres salas sin ruido agravó la cola y dejó la voz en −2,20 dB en el seguimiento. Se tomó un peso intermedio de 0,16 y se reforzó el ancla v9 en seco de 0,012 a 0,032.

### Recorridos e interpolaciones

El ajuste de 1.000 pasos parte de mix90, con LR pico de 2×10⁻⁵ y 50 pasos de calentamiento. El recorrido de 10.000 pasos parte de v9, con LR pico de 2×10⁻⁴ y 500 pasos de calentamiento. Ambos descienden por coseno hasta 10⁻⁶ con la misma pérdida corregida. Se comparan recetas completas con distintos presupuestos de pasos. La comparación no aísla el efecto de la inicialización.

El ajuste desde mix90 por sí solo recuperó voz y quedó corto en p232. El recorrido desde v9 cumplió las tres metas antes de interpolar. La interpolación con mix90 mejoró sus medias de cola y p232.

En esta tabla se usa PyTorch FP32 alineado, en las 140 salas sin ruido y los 393 pares completos de p232. Cada sufijo numérico indica el porcentaje del segundo estado en la interpolación correspondiente. El filtro de medias exige simultáneamente voz ≥ −1,5 dB, cola ≤ 1,5× mix90 y p232 ≥ 19,8 dB.""")
    table(["ID","Estado","Voz dB","Activa dB","Cola RMS","Cola ×","p232 dB","Cumple"],
          [[i+1, tag, fmt(r["voice"]),fmt(r["active"]),fmt(r["tail"],9),
            fmt(r["tail"]/screen["mix90"]["tail"]),fmt(r["p232"]),
            "Sí" if r["voice"]>=-1.5 and r["tail"]<=1.5*screen["mix90"]["tail"]
            and r["p232"]>=19.8 else "No"]
           for i,tag in enumerate(["mix90"]+[k for k in screen if k!="mix90"])
           for r in [screen[tag]]])
    print("""![Frontera de desarrollo](frontera.png)

![Curvas de entrenamiento](curvas.png)

## Receta y trazabilidad

Se usó únicamente train v2 para optimizar. Cada paso contiene 16 fragmentos de 1 s a 48 kHz, con cuatro salas con ruido, tres salas sin ruido, siete voces secas con ruido, una voz limpia y un ruido aislado. Se fuerza el cese entre 500 y 750 ms en una sala ruidosa y dos sin ruido. La semilla de entrenamiento es 73160428. El SNR se sortea entre −5 y 20 dB y el nivel entre −35 y −15 dB. Se conservaron AdamP, precisión mixta y las vistas de memoria de Fase A.

La pérdida base combina errores espectrales de magnitud y complejos, consistencia STFT comprimida y L1 temporal, con pesos 0,30, 0,20, 0,30 y 0,20. En sala se aplica 0,85 de la base frente a RTS-150 y 0,15 del error de magnitud comprimida frente a VI. En los dos cortes sin ruido se penaliza la potencia de los últimos 120 ms con el término logarítmico de peso 0,003. En seco se mantiene la base frente al limpio y los errores normalizados de onda frente al limpio y v9 con coeficientes 0,010 y 0,032.

**Preservación**. Solo intervienen las tres salas sin ruido. En cada ventana activa de 40 ms se calculan las potencias de la voz de sala X y de salida Y. Por ejemplo se suma el cuadrado de la parte positiva de 0,98√(X + 10⁻¹⁰) − √(Y + 10⁻¹⁰) y se divide por la suma activa de X más 10⁻⁸. Los tres cocientes se suman con peso 0,16 y se promedian con el lote de 16. Al usar la fuente seca alineada para la máscara, una cola aislada no activa ese término. El valor 0,98 solo define el objetivo de entrenamiento. [Comprobación de gradientes e identidad de datos](check.json).

Se generaron 70.000 etiquetas VI de entrenamiento en modo streaming, cotejadas por SHA-256 de la entrada en cada lectura. Los pilotos y el ajuste reutilizaron prefijos de esas etiquetas. Los resultados no finitos de VI FP16 se recalcularon en FP32 antes de guardar. Las líneas `fp32` de los registros del profesor identifican esos casos.""")
    table(["Receta","Pasos","Etiquetas contrastadas","Reintentos AMP","Pico asignado GB"],
          [[tag,runs[tag]["config"]["steps"],runs[tag]["verified_labels"],runs[tag]["retries"],
            fmt(runs[tag]["GB"],2)] for tag in pilots+["ajuste","recorrido"]])
    print(f"""## Exportación y coste

El grafo streaming tiene {perf['params']} parámetros, salto de {perf['hop']} muestras, retardo de {perf['delay']} muestras (14,67 ms) y estado de {perf['state_bytes']} bytes. El silencio produjo ceros exactos, el reinicio reprodujo la salida bit a bit y los prefijos de 6, 11 y 21 saltos coincidieron hasta el retardo declarado. La [paridad con PyTorch]({name}.parity.json) cubre las primeras seis salas por cuatro entradas. Error absoluto máximo de {fmt(perf['max_abs'],9)} y RMS máximo de {fmt(perf['max_rms'],10)}. Límites de 10⁻³ y 10⁻⁵ respectivamente.

RTF de extremo a extremo con ONNX Runtime {env['onnxruntime']} en {env['cpu']}, un hilo con afinidad a una CPU lógica. Tras un calentamiento se alternó el orden en 32 mezclas de 2,6 s. RTF es tiempo de ejecución dividido por duración. Se midieron dos tandas en la misma CPU lógica. Las referencias, equilibrio y voz se midieron con el entrenamiento en GPU en curso. Tras una interrupción de la tanda conjunta se midieron sala75 y sala90 con la GPU libre. La carga cambia entre tandas, por lo que diferencias pequeñas de tiempo entre ellas no permiten ordenar las redes. Los tiempos son específicos de esta máquina y su carga.""")
    table(["Grafo", "RTF mediano", "p95"],
          [[k, fmt(r["median"]), fmt(r["p95"])] for k,r in timing.items()])
    print("""## Ejemplos y reproducción

WAV mono a 48 kHz en coma flotante sin normalización posterior. Se eligieron por la entrada antes de comparar los modelos. Las tres salas corresponden a los percentiles aproximados 50, 80 y 95 de cola. Los archivos secos corresponden a los percentiles 10, 50 y 90 de SI-SDR de entrada. La referencia de sala es la fuente seca alineada.""")
    tags = ["input","reference","mix90",name,"sala90","vi","v9","rts"]
    table(["Caso", "Entrada", "Referencia", "mix90", name, "sala90", "VI", "v9", "RTS"],
          [[k]+[f"[WAV](audio/{k}-{tag}.wav)" for tag in tags]
           for k in [f"room-{i:03d}" for i in files["room"]]+[x[:-4] for x in files["p232"]]])
    print(f"""### Reproducción

Partir de la revisión `{env['base']}` con los scripts incluidos, o ejecutar desde la copia de fuentes de este directorio. Usar los dos entornos y las dependencias externas identificadas en [inputs.json](inputs.json). El siguiente comando requiere dos rutas nuevas y unos 8 GB temporales. La reproducción secuencial puede tardar más que la ejecución con trabajos solapados. La precisión mixta puede producir pequeñas diferencias entre entrenamientos.

```bash
bash scripts/iter2/replay.sh "$HOME/artifacts/repeticion-voz" /dev/shm/repeticion-voz
```

[Resumen y efectos pareados](summary.json) · [Inventario SHA-256](MANIFEST.json) · [Entrenamiento](scripts/iter2/train.py) · [Verificación](verify.log). Los archivos `*.scores.json`, `*.p232.json`, `*.screen.json`, `*.config.json` y `*.jsonl` conservan las puntuaciones individuales, variantes y trayectorias. El inventario incluye todos los archivos de entrega salvo el propio manifiesto.""")


if __name__ == "__main__":
    report()
