# Visión por Computador | Práctica 5

<p align="center">
  <img width="512" src="images/second-filter.png" alt="Segundo filtro">
</p>

## Requisitos para la ejecución del cuaderno

Para la ejecución del cuaderno se requiere la versión **3.11.5** de **Python**, junto con las siguientes librerías:

```text
ipykernel
opencv-python
matplotlib
scikit-learn
scikit-image
numpy
ultralytics
huggingface_hub
facenet_pytorch
```

## Desarrollo

Se han desarrollado dos prototipos capaces de extraer información de rostros detectados a través de la webcam. Las caras extraídas se clasifican mediante un modelo YOLOv11 al que se le ha aplicado *fine-tuning* empleando un conjunto de datos de expresiones faciales. Se ha utilizado el dataset [Emotion Detection](https://www.kaggle.com/datasets/ananthu017/emotion-detection-fer/data) obtenido desde [Kaggle](https://www.kaggle.com).

El **primer prototipo** clasifica cada rostro según la emoción más probable y aplica un color de fondo relacionado con la emoción del rostro principal detectado.

El **segundo prototipo** implementa un filtro de estilo ["kawaii"](https://es.wikipedia.org/wiki/Kawaii), posicionando elementos gráficos sobre los ojos a partir de puntos faciales (*landmarks*) obtenidos del rostro.

### Entrenamiento del clasificador

El enfoque seguido para la detección y clasificación de emociones ha consistido en combinar dos modelos [YOLOv11](https://github.com/ultralytics/ultralytics), cada uno entrenado para una tarea distinta.
Se ha empleado un modelo descargado desde [HuggingFace](https://huggingface.co/AdamCodd/YOLOv11n-face-detection), especializado en la detección de rostros y que corresponde a una variante  ligera basada en YOLOv11 nano, optimizada para máxima velocidad con recursos reducidos.

El segundo modelo es un clasificador obtenido tras aplicar *fine-tuning* al modelo base `yolo11n-cls`. Para entrenarlo, una vez descargado el [dataset](https://www.kaggle.com/datasets/ananthu017/emotion-detection-fer/data), fue necesario convertir las imágenes originales en escala de grises (48×48) a imágenes RGB. Todo el proceso de conversión, organización y preparación se encuentra descrito en el cuaderno [`train.ipynb`](train.ipynb).

El dataset incluye 7 categorías de emociones (`angry`, `disgusted`, `fearful`, `happy`, `neutral`, `sad` y `surprised`) distribuidas en los directorios `train` y `test`, siguiendo una estrategia *hold-out* donde el conjunto de entrenamiento se utiliza para ajustar el modelo y el conjunto de prueba para evaluar su rendimiento.

A continuación se muestra una captura del proceso de preparación del dataset, donde también se observa la cantidad de imágenes por categoría:

![Preparar dataset](images/extract_rgb_images.png)

Con el dataset preparado se inicia el entrenamiento en la modalidad de clasificación. Se han utilizado 40 épocas con un ritmo de aprendizaje reducido, lo cual favorece una convergencia más estable y evita que el modelo modifique sus pesos de forma demasiado brusca, reduciendo el riesgo de sobreajuste.

![Entrenando modelo](images/model_shape.png)

El entrenamiento obtenido presenta un comportamiento estable sin indicios claros de *overfitting*, tal como se aprecia en las curvas de error y precisión.

![Resultados entrenamiento](runs/classify/exp_yolo11_emotions/results.png)

El análisis de la matriz de confusión revela ciertos patrones de confusión, especialmente entre las clases `disgusted` y `angry`, así como `fearful`, que tiende a confundirse con varias emociones.

![Matriz de confusión](runs/classify/exp_yolo11_emotions/confusion_matrix.png)

El resto de recursos generados se encuentra en [`runs/classify/exp_yolo11_emotions`](runs/classify/exp_yolo11_emotions). El dataset final procesado puede descargarse desde: [OneDrive | dataset_rgb.zip](https://alumnosulpgc-my.sharepoint.com/:u:/g/personal/oliver_cabrera101_alu_ulpgc_es/IQAeeuTfsCjrQL3KCx0CpkG0ARK_-_SRvrsC1bMKq2PsPZ4?e=PkZWBx).

## Primer prototipo

Con ambos modelos se ha implementado un sistema que detecta rostros y les asigna una emoción estimada. Cada rostro recortado mediante el detector se pasa al clasificador de emociones. La primera versión de este prototipo está disponible en el cuaderno [`first-filter.ipynb`](first-filter.ipynb).
Para evaluar su rendimiento se empleó una cámara virtual que capturaba una página del navegador con múltiples rostros, observándose un desempeño adecuado.

![Desempeño primer prototipo](images/emotion_model_test.png)

Con el fin de destacar la emoción principal detectada, se desarrolló una [segunda versión del prototipo](first-filter-color.ipynb) que aplica un fondo coloreado según la emoción clasificadora.

* [Enlace al vídeo de prueba en OneDrive](https://alumnosulpgc-my.sharepoint.com/:v:/g/personal/oliver_cabrera101_alu_ulpgc_es/IQDdfogpXuXwRI9P8NYHzyi3AU4ze_Y0qCkCtPNBX-IR_BM?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&e=r4afbO)

## Segundo prototipo

El [segundo prototipo](second-filter.ipynb) reutiliza la estructura base del primer sistema, incorporando además un módulo de extracción de *landmarks* con MTCNN de FaceNet, un modelo basado en una arquitectura de triple red (P-Net, R-Net y O-Net) diseñada para localizar rostros y estimar cinco puntos clave del rostro, incluso en condiciones de variación de pose e iluminación.
Los puntos faciales obtenidos permiten localizar los ojos y aplicar sobre ellos imágenes con transparencia, generando un efecto de filtro visual. El filtro se activa únicamente cuando la emoción estimada pertenece a un conjunto considerado “positivo”, es decir: `happy`, `neutral` o `surprised`.

* [Enlace al vídeo de prueba en OneDrive](https://alumnosulpgc-my.sharepoint.com/:v:/g/personal/oliver_cabrera101_alu_ulpgc_es/IQC_EfHrShLCR6jrUYJbZ-kiAZin6fC_qImjcNqAVOK3hjE?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&e=QItrC8)
* [Enlace al vídeo probando el efecto en OneDrive](https://alumnosulpgc-my.sharepoint.com/:v:/g/personal/oliver_cabrera101_alu_ulpgc_es/IQC8IvF9TuRmQoIlpfiKAfpxAeQ2uxiCLCDLpomvSuTv9Ls?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&e=qp1Id1)

## Referencias

* [YOLOv11 — Ultralytics](https://github.com/ultralytics/ultralytics): repositorio oficial de los modelos YOLOv11.
* [YOLOv11n Face Detection — Hugging Face](https://huggingface.co/AdamCodd/YOLOv11n-face-detection): modelo ligero para detección rápida de rostros.
* [Emotion Detection FER Dataset — Kaggle](https://www.kaggle.com/datasets/ananthu017/emotion-detection-fer/data): conjunto de datos empleado para el entrenamiento del clasificador.
* [Artículo sobre Kawaii](https://es.wikipedia.org/wiki/Kawaii): referencia sobre el concepto estético aplicado en el segundo prototipo.

## Uso de inteligencia artificial generativa

Se utilizó IA generativa para las siguientes tareas:

* Generación de fragmentos de ejemplo para entrenar un modelo basado en YOLOv11.
* Obtención de fragmentos para ubicar las imágenes del segundo prototipo.
* Explicación del uso de MTCNN.
* Corrección y formalización del texto del README.

---

Autor: Oliver Cabrera Volo
