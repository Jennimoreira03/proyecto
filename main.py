import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions

print("Cargando el clasificador (MobileNetV2)... esto puede tardar unos segundos.")
model = MobileNetV2(weights='imagenet')
print("¡Modelo cargado correctamente!")

def identify_pet(predictions):
    for _, clss, score in predictions:
        clss = clss.lower()
        # Buscamos palabras clave de gatos y perros
        if 'cat' in clss or clss in ['tiger', 'lion', 'lynx']:
            return "Gato", score
        elif 'dog' in clss or clss in ['chihuahua', 'terrier', 'spaniel', 'retriever', 'hound', 'pug', 'leonberg', 'malamute', 'husky', 'dalmatian', 'beagle', 'boxer', 'bull_mastiff', 'poodle', 'collie', 'corgi', 'rottweiler', 'doberman']:
            return "Perro", score
    return "Ninguno", 0.0

# Inicializa la captura de video desde la cámara (0 es la predeterminada)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: No se puede abrir la cámara.")
    exit()

print("Presiona la tecla 'q' para salir.")

# Variables para suavizar la predicción
consecutive_frames = 0
last_label = "Ninguno"

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: No se puede capturar el cuadro de la cámara.")
        break
    
    # Redimensiona el marco al tamaño que espera la red (224x224)
    # y convierte el color BGR (OpenCV) a RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized_frame = cv2.resize(rgb_frame, (224, 224))
    
    # Preprocesamiento de la imagen
    img_array = np.expand_dims(resized_frame, axis=0)
    img_array = preprocess_input(img_array)
    
    # Predicción
    preds = model.predict(img_array, verbose=0)
    decoded_preds = decode_predictions(preds, top=5)[0]
    
    # Analizar si es perro o gato
    label, score = identify_pet(decoded_preds)
    
    # Visualizar resultados
    texto = f"Detectado: {label} ({score*100:.1f}%)" if label != "Ninguno" else "Buscando mascota..."
    color = (0, 255, 0) if label == "Perro" else (255, 0, 0) if label == "Gato" else (0, 0, 255)
    
    cv2.putText(frame, texto, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
    
    # Mostrar el video
    cv2.imshow('Clasificador de Perros y Gatos', frame)
    
    # Salir si se presiona 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
