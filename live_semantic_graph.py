from ultralytics import YOLO
import cv2

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open webcam
cap = cv2.VideoCapture(0)


def get_relationship(object1, object2):

    x1 = object1["center_x"]
    y1 = object1["center_y"]

    x2 = object2["center_x"]
    y2 = object2["center_y"]

    dx = x1 - x2
    dy = y1 - y2

    # Horizontal relationship
    if abs(dx) > abs(dy):

        if dx < 0:
            return "LEFT_OF"
        else:
            return "RIGHT_OF"

    # Vertical relationship
    else:

        if dy < 0:
            return "ABOVE"
        else:
            return "BELOW"


while True:

    ret, frame = cap.read()

    if not ret:
        print("Could not access the camera.")
        break

    # Run YOLO tracking
    results = model.track(
        frame,
        persist=True,
        verbose=False
    )

    detected_objects = []

    for box in results[0].boxes:

        confidence = float(box.conf[0])

        if confidence < 0.50:
            continue

        class_id = int(box.cls[0])
        object_name = model.names[class_id]

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        if box.id is not None:
            track_id = int(box.id[0])
        else:
            track_id = 0

        detected_objects.append({
            "name": f"{object_name}_{track_id}",
            "center_x": center_x,
            "center_y": center_y
        })

    # Generate relationships
    relationships = []

    for i in range(len(detected_objects)):

        for j in range(i + 1, len(detected_objects)):

            object1 = detected_objects[i]
            object2 = detected_objects[j]

            relationship = get_relationship(
                object1,
                object2
            )

            relationships.append(
                (
                    object1["name"],
                    relationship,
                    object2["name"]
                )
            )

    # Display relationships
    print("\n--- LIVE SEMANTIC SCENE ---")

    if relationships:

        for subject, relationship, object_name in relationships:

            print(
                subject,
                "→",
                relationship,
                "→",
                object_name
            )

    else:
        print("No relationships detected.")

    # Display camera
    annotated_frame = results[0].plot()

    cv2.imshow(
        "ThirdEye - Semantic Scene",
        annotated_frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()