# Semantic Relationship Baseline


def calculate_semantic_relationship(object1, object2):

    name1 = object1["name"]
    name2 = object2["name"]

    x1 = object1["center_x"]
    y1 = object1["center_y"]

    x2 = object2["center_x"]
    y2 = object2["center_y"]

    width1 = object1["width"]
    width2 = object2["width"]

    # Calculate horizontal overlap
    left1 = x1 - width1 / 2
    right1 = x1 + width1 / 2

    left2 = x2 - width2 / 2
    right2 = x2 + width2 / 2

    overlap = min(right1, right2) - max(left1, left2)

    # ------------------------------------------------
    # Rule 1: ON_TOP_OF
    # ------------------------------------------------

    if (
        name1 in ["bottle", "cup", "laptop", "book", "cell phone"]
        and name2 in ["table", "desk", "chair"]
        and y1 < y2
        and overlap > 0
    ):
        return "ON_TOP_OF"

    # ------------------------------------------------
    # Rule 2: LEFT / RIGHT
    # ------------------------------------------------

    if abs(x1 - x2) > abs(y1 - y2):

        if x1 < x2:
            return "LEFT_OF"
        else:
            return "RIGHT_OF"

    # ------------------------------------------------
    # Rule 3: ABOVE / BELOW
    # ------------------------------------------------

    if y1 < y2:
        return "ABOVE"
    else:
        return "BELOW"


# Test objects

bottle = {
    "name": "bottle",
    "center_x": 300,
    "center_y": 180,
    "width": 80
}

table = {
    "name": "table",
    "center_x": 300,
    "center_y": 300,
    "width": 400
}


# Calculate relationship

relationship = calculate_semantic_relationship(
    bottle,
    table
)


print(
    bottle["name"],
    "→",
    relationship,
    "→",
    table["name"]
)