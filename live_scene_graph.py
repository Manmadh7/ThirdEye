from ultralytics import YOLO
import cv2
import time

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# Store the previous scene
previous_scene = None

# Time of last printed scene
last_print_time = 0


def get_relationship(x1, y1, x2, y2):
    """
    Find the spatial relationship between two objects.
    """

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

    # Process detected objects
    for box in results[0].boxes:

        # Confidence
        confidence = float(box.conf[0])

        if confidence < 0.50:
            continue

        # Object class
        class_id = int(box.cls[0])
        object_name = model.names[class_id]

        # Bounding box
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        # Center coordinates
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        # Tracking ID
        if box.id is not None:
            track_id = int(box.id[0])
        else:
            track_id = 0

        # Give every object a unique name
        object_label = f"{object_name}_{track_id}"

        detected_objects.append({
            "name": object_label,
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
                object1["center_x"],
                object1["center_y"],
                object2["center_x"],
                object2["center_y"]
            )

            relationships.append(
                (
                    object1["name"],
                    relationship,
                    object2["name"]
                )
            )

    # Sort relationships for stable comparison
    relationships.sort()

    # Create current scene
    current_scene = tuple(relationships)

    # Print only when scene changes
    current_time = time.time()

    if (
        current_scene != previous_scene
        and current_time - last_print_time > 1
    ):

        print("\n--- SCENE GRAPH ---")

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

        previous_scene = current_scene
        last_print_time = current_time

    # Draw YOLO detections
    annotated_frame = results[0].plot()

    # Display camera
    cv2.imshow(
        "ThirdEye - Clean Live Scene Graph",
        annotated_frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# Release resources
cap.release()
cv2.destroyAllWindows()