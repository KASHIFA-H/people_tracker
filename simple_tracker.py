import math

class Track:
    def __init__(self, tid, ltrb):
        self.track_id = tid
        self._ltrb = ltrb  # left top right bottom
        self._confirmed = True

    def is_confirmed(self):
        return self._confirmed

    def to_ltrb(self):
        return self._ltrb

class SimpleTracker:
    def __init__(self, max_age=30, iou_threshold=0.3):
        self.max_age = max_age
        self.iou_threshold = iou_threshold
        self.next_id = 1
        self.tracks = {}  # id -> (ltrb, age)

    def _iou(self, a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)
        iw = max(0, ix2-ix1)
        ih = max(0, iy2-iy1)
        inter = iw*ih
        area_a = max(0, ax2-ax1) * max(0, ay2-ay1)
        area_b = max(0, bx2-bx1) * max(0, by2-by1)
        union = area_a + area_b - inter
        return inter/union if union>0 else 0.0

    def update_tracks(self, detections, frame=None):
        # detections: list of ([x,y,w,h], score, class)
        det_boxes = []
        for (x,y,w,h),s,cls in detections:
            det_boxes.append((int(x),int(y),int(x+w),int(y+h)))

        assigned = set()
        updated = {}

        # greedy match by IOU
        for tid, (ltrb, age) in list(self.tracks.items()):
            best_iou = 0
            best_j = -1
            for j, db in enumerate(det_boxes):
                if j in assigned: continue
                iou = self._iou(ltrb, db)
                if iou > best_iou:
                    best_iou = iou; best_j = j
            if best_j >= 0 and best_iou >= self.iou_threshold:
                updated[tid] = (det_boxes[best_j], 0)
                assigned.add(best_j)
            else:
                # age++ (not matched)
                if age+1 <= self.max_age:
                    updated[tid] = (ltrb, age+1)

        # create new tracks for unassigned detections
        for j, db in enumerate(det_boxes):
            if j in assigned: continue
            tid = self.next_id; self.next_id += 1
            updated[tid] = (db, 0)

        self.tracks = updated

        # return list of Track-like objects
        out = []
        for tid, (ltrb, age) in self.tracks.items():
            l,t,r,b = ltrb
            out.append(Track(tid, (l,t,r,b)))
        return out
