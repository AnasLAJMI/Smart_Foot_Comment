
from ultralytics import YOLO

model = YOLO("yolo26n.pt")

results = model.track(
    source="test.mp4",
    tracker="bytetrack.yaml",
    persist=True,
    stream=True,
    save=True,
    conf=0.25,
    vid_stride=1,
    classes=[0, 32]
)

for frame_number, result in enumerate(results):
    if result.boxes is None or result.boxes.id is None:
        continue

    boxes = result.boxes
    ids = boxes.id.int().cpu().tolist()
    classes = boxes.cls.int().cpu().tolist()

    for track_id, class_id in zip(ids, classes):
        name = model.names[class_id]
        print(
            f"Frame {frame_number} | "
            f"ID: {track_id} | Object: {name}"
        )

print("Tracking terminé !")
