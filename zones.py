import numpy as np
import cv2

W, H = 1920, 1080

ZONES = {
    "North_Corridor": np.array([
        [0,0],[W,0],[W,420],[0,420]], dtype=np.int32),
    "West_Gathering": np.array([
        [0,420],[740,420],[740,H],[0,H]], dtype=np.int32),
    "Central_Plaza": np.array([
        [740,420],[1180,420],[1180,H],[740,H]], dtype=np.int32),
    "East_Transit": np.array([
        [1180,420],[W,420],[W,H],[1180,H]], dtype=np.int32),
}

ZONE_COLORS = {
    "North_Corridor": (200,120,60),
    "West_Gathering": (60,200,80),
    "Central_Plaza":  (200,200,60),
    "East_Transit":   (60,80,220),
}

ZONE_NAMES = list(ZONES.keys())


def get_zone(cx, cy):
    pt = (float(cx), float(cy))
    for name, poly in ZONES.items():
        if cv2.pointPolygonTest(poly, pt, False) >= 0:
            return name
    return None


def draw_zones(frame, zone_counts):
    out = frame.copy()
    for name, poly in ZONES.items():
        overlay = out.copy()
        cv2.fillPoly(overlay, [poly], ZONE_COLORS[name])
        cv2.addWeighted(overlay, 0.25, out, 0.75, 0, out)
        cv2.polylines(out, [poly], True, ZONE_COLORS[name], 2)
        M = cv2.moments(poly)
        cx = int(M["m10"]/M["m00"])
        cy = int(M["m01"]/M["m00"])
        label = name.replace("_", " ")
        count = zone_counts.get(name, 0)
        cv2.putText(out, label, (cx-110, cy-16),
            cv2.FONT_HERSHEY_DUPLEX, 0.7, (0,0,0), 3)
        cv2.putText(out, label, (cx-110, cy-16),
            cv2.FONT_HERSHEY_DUPLEX, 0.7, (255,255,255), 1)
        cv2.putText(out, f"Count: {count}", (cx-60, cy+14),
            cv2.FONT_HERSHEY_DUPLEX, 0.75, (0,0,0), 3)
        cv2.putText(out, f"Count: {count}", (cx-60, cy+14),
            cv2.FONT_HERSHEY_DUPLEX, 0.75, (255,255,255), 1)
    return out