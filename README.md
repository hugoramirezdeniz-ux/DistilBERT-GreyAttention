# DistilBERT-GreyAttention

Clasificador de cuasioraciones de programas electorales desarrollado por **Hugo Ramírez Déniz** para su TFG. Identifica referencias a las personas mayores, como pensiones, jubilación o medidas de cuidados dirigidas a la vejez.

## Uso local

Descomprime el paquete y abre una terminal en la carpeta que contiene `classifier.py`. En un entorno de Python con pip, instala las dependencias con `python -m pip install -r requirements.txt`. Los pesos y el tokenizador se cargan desde `model/`. Una vez instaladas las dependencias puedes trabajar sin conexión.

En Python, proporciona una cuasioración en **inglés** por entrada, como en la columna `text_en` del corpus original.

```python
from classifier import classify, classify_many

print(classify("We will increase the minimum pension."))

texts = [
    "We will expand home care for older people.",
    "We will invest in railway infrastructure.",
]
for text, result in zip(texts, classify_many(texts)):
    print(result["label"], result["probability"], text)
```

## Interpretación

- `probability` es la probabilidad que asigna el modelo a la clase positiva, incluso cuando devuelve la etiqueta 0.
- `label` vale 1 si esa probabilidad es mayor o igual que 0,80 y 0 en los demás casos. El umbral se fijó en validación. Un clasificador que elija siempre la clase más probable puede dar etiquetas distintas.
- El modelo procesa hasta 96 tokens, incluidos los especiales. Las entradas más largas se truncan. El código conserva el orden y procesa hasta 64 entradas por lote en CPU.

El clasificador recibe cuasioraciones ya segmentadas y en inglés. La etiqueta identifica atención al tema, sin distinguir la posición política a favor o en contra de una medida.
