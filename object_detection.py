from ultralytics import YOLO
import cv2

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Could not access the camera.")
        break

    # Get frame dimensions
    height, width, _ = frame.shape

    # Run YOLO
    results = model(frame, verbose=False)

    # Store detected objects
    detected_objects = []

    # Process each detection
    for box in results[0].boxes:

        # Object name
        class_id = int(box.cls[0])
        object_name = model.names[class_id]

        # Bounding box
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        # Center of object
        center_x = (x1 + x2) / 2

        # Determine position
        if center_x < width / 3:
            position = "left"

        elif center_x < 2 * width / 3:
            position = "center"

        else:
            position = "right"

        # Store object and position
        detected_objects.append((object_name, position))

    # Generate contextual sentence
    if detected_objects:

        descriptions = []

        for object_name, position in detected_objects:

            if position == "center":
                descriptions.append(
                    f"a {object_name} in the center"
                )
            else:
                descriptions.append(
                    f"a {object_name} on your {position}"
                )

        sentence = "There is " + ", ".join(descriptions) + "."

        print(sentence)

    # Draw bounding boxes
    annotated_frame = results[0].plot()

    # Show camera
    cv2.imshow(
        "ThirdEye - Context Understanding",
        annotated_frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()