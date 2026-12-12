
from ultralytics import YOLO

# Charger le modèle YOLO pré-entraîné
model = YOLO("yolo26n.pt")

# Tester sur une image extraite de la vidéo
results = model.predict(
    source="test.mp4",
    save=True,
    conf=0.25,
    vid_stride=30
)

print("Détection terminée !")

for result in results:
    print("Objets détectés :", len(result.boxes))
    for box in result.boxes:
        class_id = int(box.cls[0])
        name = model.names[class_id]
        confidence = float(box.conf[0])
        print(name, round(confidence, 2))
