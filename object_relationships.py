# Object-to-Object Relationship Detection

def calculate_relationships(detected_objects):

    relationships = []

    # Compare every object with every other object
    for i in range(len(detected_objects)):

        for j in range(len(detected_objects)):

            # Don't compare an object with itself
            if i == j:
                continue

            object1 = detected_objects[i]
            object2 = detected_objects[j]

            name1 = object1["name"]
            name2 = object2["name"]

            x1 = object1["center_x"]
            y1 = object1["center_y"]

            x2 = object2["center_x"]
            y2 = object2["center_y"]

            # Calculate horizontal and vertical differences
            dx = x1 - x2
            dy = y1 - y2

            # Determine relationship
            if abs(dx) > abs(dy):

                if dx < 0:
                    relationship = "LEFT_OF"
                else:
                    relationship = "RIGHT_OF"

            else:

                if dy < 0:
                    relationship = "ABOVE"
                else:
                    relationship = "BELOW"

            relationships.append({
                "subject": name1,
                "relationship": relationship,
                "object": name2
            })

    return relationships


# Test objects
detected_objects = [

    {
        "name": "cup",
        "center_x": 150,
        "center_y": 250
    },

    {
        "name": "bottle",
        "center_x": 400,
        "center_y": 250
    },

    {
        "name": "person",
        "center_x": 400,
        "center_y": 400
    }
]


# Generate relationships
relationships = calculate_relationships(detected_objects)


# Display relationships
for relation in relationships:

    print(
        relation["subject"],
        "→",
        relation["relationship"],
        "→",
        relation["object"]
    )