# 🍎 Sistema de Detección de Frutas en Tiempo Real usando YOLOv8

## 📌 Descripción
Este proyecto implementa un sistema de visión artificial capaz de detectar frutas en tiempo real utilizando el modelo YOLOv8 reentrenado con un dataset de frutas externo, haciendo uso de la tarnsferencia de inteligencia y ampliando las capacidades para nuevas clases.

El sistema procesa imágenes desde una cámara web y realiza detección de objetos en vivo, mostrando los resultados con bounding boxes y etiquetas.

---

## Objetivo
Desarrollar un modelo de detección de objetos capaz de identificar diferentes tipos de frutas en tiempo real, optimizando precisión y velocidad de inferencia.

---

## Dataset
Se utilizó un dataset de detección de frutas con las siguientes clases:

- Apple
- Banana
- Grape
- Orange
- Pineapple
- Watermelon

**Cantidad de datos:**
- Entrenamiento: 7108 imágenes  
- Validación: 914 imágenes  

---

## Modelo Utilizado
Se utilizó **YOLOv8n (Nano)** por su eficiencia en tiempo real.

**Características:**
- ~3 millones de parámetros  
- Alta velocidad de inferencia  
- Optimizado para CPU/GPU  

---

## Entrenamiento

Se realizo el entrenamiento en GPU de colab, para más velocidad, se utilizo los siguientes hiperpaarametros considerando la capacidad de computo disponible:

Parámetros principales:

- Epochs: 50  
- Batch size: 16  
- Image size: 416x416  
- Optimizer: AdamW (auto)  
- Data augmentation: activado  

---

## Resultados

Los resultados pueden mejorar al aumentar el tiempo de entrenamiento

**Métricas generales:**
- mAP50: 0.478  
- mAP50-95: 0.319  
- Precisión: 0.602  
- Recall: 0.435  

**Resultados por clase:**

| Clase       | mAP50 |
|------------|------|
| Apple      | 0.50 |
| Banana     | 0.49 |
| Grape      | 0.36 |
| Orange     | 0.37 |
| Pineapple  | 0.51 |
| Watermelon | 0.61 |

---

## Implementación en Tiempo Real
El modelo fue integrado con OpenCV para detección en vivo mediante webcam.

- Captura de frames en tiempo real  
- Inferencia con YOLOv8  
- Visualización con bounding boxes y etiquetas  

---

## 💻 Código Principal

```python
from ultralytics import YOLO
import cv2

model = YOLO("best.pt")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)
    annotated_frame = results[0].plot()

    cv2.imshow("Deteccion de Frutas", annotated_frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()