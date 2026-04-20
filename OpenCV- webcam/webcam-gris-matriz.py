import cv2

# 1. Abrir la webcam (0 = cámara principal)

cap = cv2.VideoCapture(0)


# 2. Bucle para capturar frames en tiempo real

while True:
    ret, frame = cap.read()  # Leer frame de la cámara

    # Si falla la lectura, salir
    if not ret:
        print("Error al acceder a la cámara")
        break


    # 3. Mostrar información de la imagen (matriz)

    print("Forma del frame (matriz):", frame.shape)
    print("Pixel [0,0]:", frame[0,0])
    # Ejemplo: (480, 640, 3)
    # 480 = alto
    # 640 = ancho
    # 3 = canales (BGR)

    # 4. Convertir a escala de grises

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 5. Mostrar imágenes

    cv2.imshow("Webcam (Color)", frame)  # Imagen original
    cv2.imshow("Webcam (Gris)", gray)    # Imagen en escala de grises

    # 6. Salir con tecla ESC

    if cv2.waitKey(1) == 27:
        break

# 7. Liberar recursos

cap.release()
cv2.destroyAllWindows()