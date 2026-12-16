**Iter7 completada. Recomiendo rt15.** Cumple todas las restricciones de iter6 y alcanza ambos objetivos ideales en el mismo dev.

| Métrica | duo2 | rt15 | Objetivo |
|---|---:|---:|---:|
| Borrados totales | 92 | **33** | ≤ 60 |
| Borrados/min | 14,82 | **5,32** | Reducir |
| Inserciones/min | 3,06 | **5,48** | ≤ 6 |
| WER multihablante | 30,88 % | **27,34 %** | ≤ 33 % |
| WER telefónico | 4,39 % | **2,41 %** | ≤ 2,5 % ideal |
| Voz en sala | −0,978 dB | −1,046 dB | ≥ −1,3 dB |
| Limpia | 39,21 dB | 41,17 dB | ≥ 38 dB |
| p232 | 20,33 dB | 20,30 dB | ≥ 19,9 dB |

Cola, pausas, silencio exacto, cero recortes y compatibilidad streaming verificados.

**El compromiso:** rt15 reduce los borrados un 64,1 %, pero admite 15 inserciones adicionales. El saldo es de 40 palabras de referencia correctamente reconocidas más. La mejora telefónica se concentra en pocos archivos y requiere validación independiente.

Como alternativa con mayor aislamiento, **r50** consigue 50 borrados, 4,35 inserciones/min y 2,83 % telefónico.

Una corrección del contexto inicial: los 92 borrados de duo2 eran totales, no por minuto. Los 40 correspondían a mitad. He aplicado el objetivo más exigente de 60 borrados totales.

### Entregables

Todo está en `/home/ubuntu/artifacts/iter7/`.

- [Informe final]( /home/ubuntu/artifacts/iter7/final.md)
- [rt15.onnx](/home/ubuntu/artifacts/iter7/rt15.onnx) · [rt15.pth](/home/ubuntu/artifacts/iter7/rt15.pth)
- [Comparación completa](/home/ubuntu/artifacts/iter7/comparacion.csv)
- [Ejemplos de audio](/home/ubuntu/artifacts/iter7/solape/)
- [MANIFEST SHA-256](/home/ubuntu/artifacts/iter7/MANIFEST.json)

Se verificaron 626 archivos. Los dos entrenamientos consumieron **16 minutos y 33 segundos** de T4. Sin commits, push ni PR.