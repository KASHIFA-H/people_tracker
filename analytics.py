from collections import defaultdict

class AnalyticsEngine:
    def __init__(self, zone_names, fps):
        self.fps = fps
        self.zones = {n: {
            "current_ids": set(),
            "unique_visitors": set(),
            "dwell": {},          # track_id -> seconds
            "peak": 0,
            "peak_ts": 0.0,
        } for n in zone_names}
        self._track_zone = {}     # track_id -> current zone
        self._entry_frame = {}    # track_id -> frame entered zone
        self._frame_log = []
        self._id_switches = 0

    def update(self, frame_number, active_tracks):
        ts = frame_number / self.fps
        for z in self.zones.values():
            z["current_ids"].clear()

        current_ids = set()
        for tid, zone in active_tracks:
            current_ids.add(tid)
            if zone:
                self.zones[zone]["unique_visitors"].add(tid)
                self.zones[zone]["current_ids"].add(tid)
            prev = self._track_zone.get(tid, "__NEW__")
            if prev == "__NEW__":
                self._track_zone[tid] = zone
                self._entry_frame[tid] = frame_number
            elif prev != zone:
                if prev and prev in self.zones:
                    elapsed = (frame_number - self._entry_frame.get(tid, frame_number)) / self.fps
                    self.zones[prev]["dwell"][tid] = self.zones[prev]["dwell"].get(tid,0) + elapsed
                self._track_zone[tid] = zone
                self._entry_frame[tid] = frame_number

        gone = set(self._track_zone) - current_ids
        for tid in gone:
            z = self._track_zone.pop(tid, None)
            if z and z in self.zones:
                elapsed = (frame_number - self._entry_frame.get(tid, frame_number)) / self.fps
                self.zones[z]["dwell"][tid] = self.zones[z]["dwell"].get(tid,0) + elapsed
            self._entry_frame.pop(tid, None)

        counts = {}
        for name, z in self.zones.items():
            c = len(z["current_ids"])
            counts[name] = c
            if c > z["peak"]:
                z["peak"] = c; z["peak_ts"] = ts

        self._frame_log.append({"frame": frame_number, "ts": round(ts,3), **{f"{n}": counts[n] for n in self.zones}})
        return counts

    def log_id_switch(self):
        self._id_switches += 1

    def finalise(self):
        summary = {"zones": {}, "global": {}}
        total_unique = set()
        for name, z in self.zones.items():
            total_unique |= z["unique_visitors"]
            avg = sum(z["dwell"].values()) / len(z["dwell"]) if z["dwell"] else 0
            summary["zones"][name] = {
                "unique_visitors": len(z["unique_visitors"]),
                "avg_dwell_seconds": round(avg, 2),
                "peak_occupancy": z["peak"],
                "peak_timestamp_s": round(z["peak_ts"], 2),
            }
        summary["global"] = {
            "total_unique_people": len(total_unique),
            "id_switches": self._id_switches,
        }
        return summary

    def get_frame_log(self):
        return self._frame_log
