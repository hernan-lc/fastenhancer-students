"""Render the measured tables directly from the evaluation files."""

import json

from scripts.fase_a.data import OUT


def read(name):
    return json.loads((OUT / name).read_text())


def f(value, places=3):
    return f"{value:.{places}f}".replace(".", ",")


def interval(ci):
    return " a ".join(map(f, ci))


def table(header, rows):
    lines = [header, ["---"] + ["---:"] * (len(header) - 1), *rows]
    assert all(len(line) == len(header) for line in lines)
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def render():
    s = read("summary.json")
    labels = {"input": "Entrada", "v9": "v9", "rts": "RTS", "dry": "dry", "vi": "VI streaming"}
    names = ["input", "v9", "rts", "dry", "vi", *s["decision"]]
    scores = s["scores"]
    wet, dry, aux, decision, timing, parity = [], [], [], [], [], []
    for name in names:
        label = labels.get(name, name)
        w = scores[name]
        d = s["p232"][name]
        wet.append(
            [
                label,
                f(w["tail"]["mean"], 8),
                *[f(w[k]["mean"], 3) for k in ("dry", "gain", "preserve", "voice")],
                *[f(w[k]["mean"], 7) for k in ("err", "noise", "pause")],
                w["clipped"],
                f(w["peak"]),
            ]
        )
        dry.append(
            [
                label,
                f(d["mean"]),
                f(d["median"]),
                f(d["p05"]),
                f(d["diff"]),
                interval(d["ci"]),
                d["wins"],
                d["clipped"],
                f(d["peak"]),
            ]
        )
        aux.append(
            [
                label,
                f(w["normalized"]["mean"], 7),
                f(w["air"], 8),
                f(w["sim"], 8),
                f(w["clean_db"]["mean"]),
                f(w["clean_si"]["mean"]),
                w["low"],
            ]
        )
        if name in s["timing"]:
            t = s["timing"][name]
            timing.append(
                [
                    label,
                    f(t["median"], 4),
                    f(t["p95"], 4),
                    f(max(t["rtf"]), 4),
                    sum(x >= 1 for x in t["rtf"]),
                ]
            )
        if name in s["decision"]:
            effect = s["effects"][name + "-rts"]
            t = effect["tail"]
            decision.append(
                [
                    label,
                    f(t["ratio"]),
                    interval(t["ratio_ci"]),
                    effect["wins"],
                    f(d["diff"]),
                    "Sí" if s["decision"][name]["meets"] else "No",
                    "Sí" if s["decision"][name]["streaming"] else "No",
                ]
            )
            p = s["parity"][name]
            parity.append(
                [
                    label,
                    p["params"],
                    p["state_bytes"],
                    f"{p['max_abs']:.3g}",
                    f"{p['max_rms']:.3g}",
                    "Sí" if p["silence"] else "No",
                    "Sí" if p["reset"] else "No",
                    str(p["prefix_hops"]),
                ]
            )
    train = s["train"]
    checks = read("check.json")
    machine = read("inputs.json")
    metrics = s["training_metrics"]
    repeats = (OUT / "teacher-train.log").read_text().count("fp32")
    selected = s["selected"]
    assert selected == "mix90" and not s["decision"]["mix70"]["streaming"]
    assert not scores[selected]["clipped"] and not s["p232"][selected]["clipped"]
    weights = {k: read(k + ".weights.json") for k in ("mix90", "mix70")}
    p232 = s["p232"][selected]
    w = scores[selected]
    return f"""# FastEnhancer Medium · Preservación en seco y eliminación de cola a 48 kHz

**Recomendación para desarrollo · [mix90.onnx](mix90.onnx) y [mix90.pth](mix90.pth).** En p232 alcanza **{f(p232["mean"])} dB** de SI-SDR, a **{f(-p232["diff"])} dB de v9**. La cola media es **{f(w["tail"]["mean"], 8)} RMS**, equivalente a **{f(s["decision"][selected]["tail_ratio"])}× RTS**. Pasa las pruebas de streaming y no produjo muestras de módulo ≥1 en ninguno de los dos bancos.

El modelo recupera {f(p232["mean"] - s["p232"]["rts"]["mean"])} dB en p232 frente a RTS. En sala, la voz pierde {f(-w["voice"]["mean"])} dB de nivel frente a la entrada. El cociente de cola normalizada por voz frente a RTS sigue en {f(s["effects"]["mix90-rts"]["normalized"]["ratio"])}×. El coste acústico frente a RTS es una caída de {f(scores["rts"]["dry"]["mean"] - w["dry"]["mean"])} dB en la comparación con voz seca alineada en sala y un aumento del error limpio de {f(scores["rts"]["err"]["mean"], 7)} a {f(w["err"]["mean"], 7)} RMS. La media en p232 cumple el objetivo. El IC del 95 % para el cambio frente a v9 va de {interval(p232["ci"])} dB. Los intervalos describen estos datos de desarrollo y no corrigen la selección de variantes. Queda por comprobar la generalización a otros hablantes.

## Objetivos de desarrollo

La referencia de cola es la media de RTS en este banco. El límite de {f(s["limits"]["tail_ratio"], 1)}× equivale a {f(scores["rts"]["tail"]["mean"] * s["limits"]["tail_ratio"], 8)} RMS. El límite de pérdida de {f(s["limits"]["p232_gap"], 1)} dB frente a v9 exige al menos {f(s["p232"]["v9"]["mean"] - s["limits"]["p232_gap"])} dB en p232. La decisión usa las medias sin redondear.

{table(["Pesos", "Cola / RTS", "IC 95 %", "Colas menores que RTS", "Δ p232 vs. v9 (dB)", "Ambas medias", "Streaming"], decision)}

[mixed](mixed.onnx) es el paso final del único entrenamiento. Perdió {f(s["decision"]["mixed"]["p232_gap"])} dB y motivó dos interpolaciones estáticas. [mix90](mix90.weights.json) usa {f(100 * weights["mix90"]["mixed"], 0)} % de mixed y [mix70](mix70.weights.json) usa {f(100 * weights["mix70"]["mixed"], 0)} %. El resto procede de la inicialización v9. Se interpolaron los tensores flotantes del estado, incluidas las estadísticas de normalización. Los contadores enteros proceden de mixed. Cada variante ejecuta una sola red Medium.

**mix70 queda descartado para streaming.** Aunque conserva mejor el seco, la comparación [de paridad](mix70.parity.json) en la sala sin ruido del caso 004 dio RMS {s["parity"]["mix70"]["max_rms"]:.3g}, por encima de 10⁻⁵. Se conservan [su ONNX](mix70.onnx) y [su PTH](mix70.pth) como referencia experimental. Solo mix90 satisface conjuntamente las dos medias y la paridad en esta ejecución.

## Banco reverberado

[140 casos](valid.json) de validación v2 con la semilla nueva {s["seed"]}. Se volvió a ejecutar cada sistema sobre las mismas cuatro entradas por caso a 48 kHz. El constructor de Fase A conserva dos segundos de voz con actividad al final, seguidos de 600 ms de silencio fuente. El final de referencia se desplaza al pico de la RIR. La semilla cambia las mezclas. Las salas proceden del mismo conjunto de validación de Fase A.

{table(["Sistema", "Cola RMS", "Dry", "ΔDry", "Sala", "Voz", "Error limpio", "Ruido", "Pausa", "Clip", "Pico"], wet)}

Cola y Pausa son medias de RMS por archivo entre 100 y 500 ms tras el final alineado, en sala sin y con ruido continuo, respectivamente. Dry y Sala son SI-SDR en dB de la mezcla procesada frente a la voz seca alineada y la voz de sala. ΔDry resta la puntuación de entrada. Voz es la variación de nivel en dB antes del final en sala sin ruido. Error limpio mide RMS del error de onda en voz limpia y Ruido mide RMS de salida en ruido solo. Clip cuenta muestras de módulo ≥1 antes de cualquier conversión a PCM. Pico es el máximo absoluto.

{table(["Sistema", "Cola / voz", "Cola AIR", "Cola simulada", "Nivel limpio (dB)", "SI-SDR limpia (dB)", "Limpios bajo −6 dB"], aux)}

Cola / voz promedia los cocientes por caso para controlar la atenuación general. El IC de cola usa 10.000 remuestreos pareados de 123 grupos de RIR, con igual peso por archivo. Las 18 RIR de AIR comparten grupo. La variación entre oficinas sigue sin medirse.

## Habla seca con ruido · p232 dev

Se procesaron los [393 pares completos](p232.json) a longitud original. La SI-SDR centrada se calcula por archivo en doble precisión y cada archivo pesa lo mismo. Se compensa el retardo declarado, sin búsqueda de desplazamiento. Los intervalos percentiles del cambio frente a v9 usan 10.000 remuestreos pareados de archivos. Este banco mide un solo hablante de desarrollo.

{table(["Sistema", "Media (dB)", "Mediana", "P5", "Δ vs. v9", "IC 95 % de Δ", "Supera a v9", "Clip", "Pico"], dry)}

## Streaming y coste en CPU

{table(["ONNX", "RTF mediano", "RTF P95", "RTF máximo", "RTF ≥1"], timing)}

ONNX Runtime {machine["onnxruntime"]} en {machine["cpu"]}, un hilo fijado al núcleo 7. Se descartó una llamada de calentamiento y se alternó el orden de modelos en [32 mezclas](timing.json) de 2,6 s. El RTF incluye el estado, el vaciado final y la compensación del retardo. En mix90 hubo mediciones por encima del tiempo real. La mediana por archivo no garantiza cumplir el plazo de cada bloque. VI se ejecutó en GPU y queda fuera de esta comparación de CPU.

{table(["Pesos", "Parámetros", "Estado (bytes)", "Error abs. máx.", "RMS máx.", "Silencio exacto", "Reinicio", "Prefijos (saltos)"], parity)}

Salto de 320 muestras y retardo de 704 muestras. El control de causalidad compara los prefijos disponibles descontando el retardo. La paridad compara 24 señales con PyTorch alineado, con límites de 10⁻³ en máximo absoluto y 10⁻⁵ en RMS. No hay limitador ni ganancia fija de salida.

## Receta y trazabilidad

Una optimización de Medium desde v9 con la semilla {train["seed"]}, {train["steps"]} pasos de {train["batch"]} × {train["frames"]} muestras, AdamP, LR máximo 2·10⁻⁴, subida lineal de 500 pasos y coseno hasta 10⁻⁶. [Recuentos](train.json) y [curvas](curvas.png) proceden del registro [mixed.jsonl](mixed.jsonl). El monitor cada 500 pasos usa solo los primeros 32 casos de cada banco en PyTorch. La tabla principal usa el ONNX sobre todos los casos. Hubo {metrics["retries"]} reintentos de actualización por gradientes y el máximo de memoria asignada por PyTorch fue {f(metrics["max_allocated_gb"], 2)} GB.

| Tipo | Por lote | Proporción | Objetivo y peso por ejemplo |
|---|---:|---:|---|
| RIR | 7 | 43,75 % | 0,85 L(RTS-150) + 0,15 M(VI) y término de cola en dos casos |
| Seca con ruido | 7 | 43,75 % | L(seca) + 0,010 D(seca, 0,025) + 0,012 D(v9, 0,010) |
| Limpia | 1 | 6,25 % | L(entrada) |
| Ruido solo | 1 | 6,25 % | L(cero) |

Se suman los términos y se divide por 16. La pérdida L conserva la de Fase A con rejilla de streaming. Suma 0,30 MSE de magnitud, 0,20 MSE de componentes complejas, 0,30 MSE complejo tras resíntesis y nueva STFT, y 0,20 MAE temporal. Usa Hann 1024, salto 320 y compresión de magnitud a 0,3. M es MSE de magnitudes comprimidas tras resíntesis, para que la fase de VI no sustituya a la del objetivo RTS. D(t, a) = ln(1 + MSE(salida, t)/(a P + 10⁻⁶)), donde P es la potencia de entrada.

Se usaron únicamente manifiestos train v2 para optimizar. El SNR se sorteó entre −5 y 20 dB y el nivel entre −35 y −15 dB, con protección de pico en la síntesis. Cuatro casos de sala llevan ruido y tres no. Se provocó un cese de fuente entre 500 y 750 ms en uno con ruido y dos sin ruido, con fundido de 5 ms antes de la convolución. En esos dos sin ruido se añadió 0,003 ln(1 + E/(10⁻⁵ P + 10⁻⁹)), donde E es la potencia de los últimos 120 ms de salida. El ejemplo de ruido puro excluye la voz que conservaba la rama correspondiente de Fase A.

VI streaming generó las {train["verified_labels"]} etiquetas de sala en GPU antes del ajuste. Hubo {repeats} recálculos en FP32 por valores no finitos. La caché FP16 se emparejó por SHA-256 de cada entrada regenerada. Para el anclaje se usó v9 congelado en GPU con la rejilla de streaming. El [control inicial](check.json) de {checks["n"]} ejemplos midió error RMS relativo de {f(100 * checks["relative_rms"], 3)} % frente al ONNX de v9. El ONNX del alumno funciona sin ejecutar los maestros. La mezcla, las pérdidas y los ceses cambiaron juntos, por lo que esta ejecución no permite atribuir el resultado a un único cambio.

## Archivos

- [Resumen completo](summary.json), [huellas de entrada](inputs.json), [verificaciones](verify.log) y [manifiesto SHA-256](MANIFEST.json). Los ficheros por sistema terminan en `.scores.json` y `.p232.json`.
- [Audios FLOAT](audio/) elegidos por [estadísticos de entrada](examples.json). En sala se usaron los percentiles 50, 80 y 95 de cola. En seco se usaron los percentiles 10, 50 y 90 de SI-SDR de entrada. El sufijo `reference` identifica la referencia limpia y `dry` el modelo de Fase A.
- [Reproducción](scripts/iter_final/replay.sh) desde la raíz del repositorio en la rama local `astra/iter-final`, base `7a56225`. El script recibe dos rutas nuevas para artefactos y caché temporal. La ejecución en CUDA puede variar ligeramente.
"""


if __name__ == "__main__":
    print(render())
