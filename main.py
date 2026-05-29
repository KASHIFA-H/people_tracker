import cv2, numpy as np, json, csv, os
try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
    USE_DEEPSORT = True
except Exception:
    from simple_tracker import SimpleTracker as DeepSort
    USE_DEEPSORT = False
from zones import ZONE_NAMES, draw_zones, get_zone
from analytics import AnalyticsEngine

def nms(boxes, weights, iou_thr=0.45):
    if len(boxes) == 0:
        return [], []
    x1 = boxes[:,0].astype(float)
    y1 = boxes[:,1].astype(float)
    x2 = x1 + boxes[:,2]
    y2 = y1 + boxes[:,3]
    areas = (x2-x1)*(y2-y1)
    order = weights.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]; keep.append(i)
        ix1 = np.maximum(x1[i], x1[order[1:]])
        iy1 = np.maximum(y1[i], y1[order[1:]])
        ix2 = np.minimum(x2[i], x2[order[1:]])
        iy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0,ix2-ix1) * np.maximum(0,iy2-iy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(iou <= iou_thr)[0]+1]
    return boxes[keep], weights[keep]
    # ... same nms function as before ...

hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

if USE_DEEPSORT:
    tracker = DeepSort(
        max_age=30, n_init=3,
        nms_max_overlap=0.7,
        max_cosine_distance=0.4,
        nn_budget=80)
else:
    tracker = DeepSort(max_age=30, iou_threshold=0.3)

cap = cv2.VideoCapture("vidp.mp4")
W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
FPS = cap.get(cv2.CAP_PROP_FPS)
writer = cv2.VideoWriter("outputs/output.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W,H))

engine = AnalyticsEngine(ZONE_NAMES, FPS)
prev_centers = {}
id_switches  = 0
last_dets    = []
fn = 0

while True:
    ret, frame = cap.read()
    if not ret: break

    if fn % 2 == 0:          # detect every 2 frames
        small = cv2.resize(frame, (W//2, H//2))
        boxes, weights = hog.detectMultiScale(
            small, winStride=(8,8), padding=(4,4),
            scale=1.05, hitThreshold=0.5)
        if len(boxes) > 0:
            boxes, weights = nms(np.array(boxes), np.array(weights).flatten())
            boxes = (np.array(boxes)*2).astype(int)
            last_dets = [([float(x),float(y),float(w),float(h)], float(s), "person")
                         for (x,y,w,h),s in zip(boxes, weights)]
        else:
            last_dets = []

    tracks = tracker.update_tracks(last_dets, frame=frame)
    active = []

    for t in tracks:
        if not t.is_confirmed(): continue
        tid = t.track_id
        x1,y1,x2,y2 = map(int, t.to_ltrb())
        x1,y1 = max(0,x1), max(0,y1)
        x2,y2 = min(W-1,x2), min(H-1,y2)
        zone = get_zone((x1+x2)//2, y2)  # foot-point
        active.append((tid, zone))

        # ID-switch detection
        cx,cy = (x1+x2)/2, (y1+y2)/2
        if tid in prev_centers:
            px,py = prev_centers[tid]
            if ((cx-px)**2+(cy-py)**2)**0.5 > 250:
                id_switches += 1
                engine.log_id_switch()
        prev_centers[tid] = (cx,cy)

        # Draw box and ID label
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(frame,f"ID:{tid}",(x1,y1-6),
            cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),1)

    counts = engine.update(fn, active)
    frame  = draw_zones(frame, counts)

    # HUD
    cv2.rectangle(frame,(10,10),(320,70),(20,20,20),-1)
    cv2.putText(frame,f"Frame:{fn} T:{fn/FPS:.1f}s",(16,30),
        cv2.FONT_HERSHEY_SIMPLEX,0.55,(200,200,200),1)
    cv2.putText(frame,f"People:{len(active)}  Switches:{id_switches}",
        (16,55),cv2.FONT_HERSHEY_SIMPLEX,0.55,(100,255,160),1)

    writer.write(frame)
    fn += 1
    if fn % 50 == 0:
        print(f"Frame {fn} | tracks={len(active)} | {counts}")

cap.release(); writer.release()
summary = engine.finalise()
log     = engine.get_frame_log()

with open("outputs/summary.json","w") as f:
    json.dump(summary, f, indent=2)
with open("outputs/frame_log.csv","w",newline="") as f:
    w2 = csv.DictWriter(f, fieldnames=log[0].keys())
    w2.writeheader(); w2.writerows(log)

print("Done!")
print(json.dumps(summary, indent=2))
