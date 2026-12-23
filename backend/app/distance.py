"""Monocular distance and horizontal direction estimation."""

# Approximate real-world object heights (in metres) for pinhole estimation.
KNOWN_HEIGHT_M = {
    'person': 1.7, 'chair': 0.9, 'car': 1.5, 'bus': 3.0, 'truck': 3.0,
    'bicycle': 1.0, 'motorcycle': 1.1, 'dog': 0.5, 'bench': 0.9,
    'fire hydrant': 0.8, 'stop sign': 0.75, 'traffic light': 0.8,
}


def estimate_distance(class_name, box_height_px, focal_px):
    """Estimate distance in metres: real_height * focal_length / box_height_px."""
    real = KNOWN_HEIGHT_M.get(class_name)
    if real is None or box_height_px <= 0:
        return None
    return real * focal_px / box_height_px


def direction(x1, x2, frame_w):
    """Bucket a bounding box centre into left, center, or right."""
    centre = (x1 + x2) / 2 / frame_w
    if centre < 0.4:
        return 'left'
    if centre > 0.6:
        return 'right'
    return 'center'
