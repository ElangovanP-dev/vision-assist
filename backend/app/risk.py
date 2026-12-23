"""Risk scoring and spoken guidance message generation."""

VEHICLES = {'car', 'bus', 'truck', 'motorcycle'}
SEVERITY = {
    'car': 40, 'bus': 40, 'truck': 40, 'motorcycle': 35, 'bicycle': 30,
    'person': 15, 'dog': 15, 'chair': 10, 'bench': 10,
}
DIST_POINTS = [(2, 35), (3, 25), (5, 15)]  # (below metres, points)
DIR_POINTS = {'center': 25, 'left': 5, 'right': 5}


def level(score):
    """Map numeric score (0-100) to Low (<30), Medium (30-69), or High (>=70)."""
    if score >= 70:
        return 'High'
    if score >= 30:
        return 'Medium'
    return 'Low'


def score_obstacle(cls, dist, side):
    """Compute obstacle risk score using class severity, distance, and side."""
    # Emergency override: anything under 1 m or a vehicle ahead within 6 m.
    if dist is not None and dist < 1.0:
        return 100
    if cls in VEHICLES and side == 'center' and (dist is None or dist < 6):
        return 100
    pts = SEVERITY.get(cls, 10)
    if dist is None:
        pts += 10
    else:
        pts += next((p for limit, p in DIST_POINTS if dist < limit), 5)
    return min(100, pts + DIR_POINTS[side])


def advise(obstacles):
    """Pick a short action phrase from risk-sorted obstacles."""
    if not obstacles:
        return 'Path clear'
    top = obstacles[0]
    if top['risk_level'] == 'Low':
        return 'Continue'
    if top['distance_m'] is not None and top['distance_m'] < 1.0:
        return 'Stop'
    if top['direction'] == 'center':
        # Steer toward whichever side currently has fewer detected obstacles.
        left = sum(o['direction'] == 'left' for o in obstacles)
        right = sum(o['direction'] == 'right' for o in obstacles)
        return 'Move right' if left > right else 'Move left'
    return 'Continue with care'


def build_message(top, advice):
    """Format the spoken alert string for the highest-risk obstacle."""
    if top is None:
        return 'Path clear'
    side = top['direction']
    where = 'ahead' if side == 'center' else 'on your ' + side
    dist = '' if top['distance_m'] is None else str(top['distance_m']) + ' metres '
    return top['object'] + ' ' + dist + where + '. ' + advice
