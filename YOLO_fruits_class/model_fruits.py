from ultralytics import YOLO
import cv2

# Cargar modelo ENTRENADO (este es el archivo final)
model = YOLO(r"C:\Users\Juan Valencia\Desktop\Vision Artificial\YOLO_fruits_class\best.pt")

# Abrir cámara
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ret, frame = cap.read()
    
    # Predicción
    results = model(frame)

    # Dibujar resultados
    annotated_frame = results[0].plot()

    # Mostrar
    cv2.imshow("Deteccion de Frutas", annotated_frame)

    # Salir con ESC
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()