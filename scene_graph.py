# Simple Scene Graph Generator

def create_scene_graph(detected_objects):

    scene_graph = []

    for object_name, position in detected_objects:

        if position == "left":
            relationship = "LEFT_OF"

        elif position == "center":
            relationship = "IN_FRONT_OF"

        else:
            relationship = "RIGHT_OF"

        scene_graph.append({
            "subject": "YOU",
            "relationship": relationship,
            "object": object_name
        })

    return scene_graph


# Test data
detected_objects = [
    ("cup", "left"),
    ("person", "center"),
    ("bottle", "right")
]

graph = create_scene_graph(detected_objects)

for relation in graph:
    print(
        relation["subject"],
        "→",
        relation["relationship"],
        "→",
        relation["object"]
    )