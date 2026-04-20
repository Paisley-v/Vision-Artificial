from ultralytics import YOLO
import cv2

# Cargar modelo
model = YOLO("yolov8n.pt")

# Webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    state = "EMPTY"

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = model.names[cls_id]

            # Solo personas con buena confianza
            if class_name == "person" and conf > 0.5:
                
                # Coordenadas de la bounding box
                x1, y1, x2, y2 = box.xyxy[0]

                # Calcular área
                area = (x2 - x1) * (y2 - y1)

                # Clasificación por tamaño
                if area < 20000:
                    state = "FAR"
                elif area < 80000:
                    state = "NEAR"
                else:
                    state = "ALERT"

    # Dibujar detecciones
    annotated_frame = results[0].plot()

    # Mostrar estado
    cv2.putText(annotated_frame, f"STATE: {state}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Proximity Detection", annotated_frame)

    # Salir con ESC
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()