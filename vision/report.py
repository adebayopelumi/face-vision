"""Human-readable reports of what was detected: a text file and a CSV (opens in Excel)."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

CSV_FIELDS = ["frame", "time_s", "kind", "label", "known", "confidence", "distance_m", "direction",
              "x1", "y1", "x2", "y2"]
RULE = "=" * 64


def _m(value) -> str:
    return "?" if value is None else f"{value:.1f} m"


def rows_for(result: dict, frame: int = 0, time_s: float = 0.0) -> list[dict]:
    rows = []
    for o in result.get("objects", []):
        rows.append({"frame": frame, "time_s": round(time_s, 2), "kind": "object", "label": o["label"],
                     "known": "", "confidence": o["confidence"], "distance_m": o.get("distance_m"),
                     "direction": o["direction"],
                     "x1": o["box"][0], "y1": o["box"][1], "x2": o["box"][2], "y2": o["box"][3]})
    for f in result.get("faces", []):
        conf = f["probability"] if f.get("probability") is not None else f["detector_confidence"]
        rows.append({"frame": frame, "time_s": round(time_s, 2), "kind": "face", "label": f["name"],
                     "known": f["known"], "confidence": conf, "distance_m": f.get("distance_m"),
                     "direction": f["direction"],
                     "x1": f["box"][0], "y1": f["box"][1], "x2": f["box"][2], "y2": f["box"][3]})
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _header(source: str, details: str) -> list[str]:
    return ["FACE VISION - DETECTION REPORT", RULE, f"Source:   {source}", details,
            f"Created:  {datetime.now():%Y-%m-%d %H:%M:%S}", ""]


def _footer(result_like: dict) -> list[str]:
    lines = []
    new = result_like.get("new_people") or []
    if new:
        lines += ["", "NEW PEOPLE ENROLLED (unknown faces that became people)"]
        lines += [f"  - {name}  (rename it: POST /api/people/{name}/rename)" for name in new]
    warnings = result_like.get("warnings") or []
    if warnings:
        lines += ["", "NOTES"] + [f"  - {w}" for w in warnings]
    return lines


def image_report(source: str, result: dict) -> str:
    img = result["image"]
    lines = _header(source, f"Image:    {img['width']} x {img['height']} pixels, analysed in {result['time_ms']:.0f} ms")
    objects, faces = result["objects"], result["faces"]
    lines.append(f"OBJECTS ({len(objects)})")
    if not objects:
        lines.append("  none")
    for i, o in enumerate(objects, 1):
        lines.append(f"  {i:2d}. {o['label']:<14} confidence {o['confidence']:.2f}   "
                     f"{_m(o.get('distance_m')):>8}   {o['direction']:<6}  box {o['box']}")
    lines += ["", f"FACES ({len(faces)})"]
    if not faces:
        lines.append("  none")
    for i, f in enumerate(faces, 1):
        if f["known"]:
            who = f"{f['name']:<14} probability {f['probability']:.3f}  similarity {f['similarity']:.3f}"
        else:
            hint = f" (closest: {f['closest_match']}, similarity {f['similarity']:.3f})" if f.get("closest_match") else ""
            who = f"{'Unknown':<14}{hint}"
        lines.append(f"  {i:2d}. {who}   {_m(f.get('distance_m'))}   {f['direction']}   box {f['box']}")
    lines += _footer({"new_people": result["enrollment"]["new_people"], "warnings": result["warnings"]})
    return "\n".join(lines) + "\n"


@dataclass
class _Track:
    frames: int = 0
    first: float = 0.0
    last: float = 0.0
    max_at_once: int = 0
    closest: float | None = None

    def update(self, t: float, count: int, distances: list) -> None:
        if self.frames == 0:
            self.first = t
        self.frames += 1
        self.last = t
        self.max_at_once = max(self.max_at_once, count)
        known = [d for d in distances if d is not None]
        if known:
            self.closest = min(known + ([self.closest] if self.closest is not None else []))


def _short(result: dict, limit: int = 8) -> str:
    objs = [f"{o['label']} ({', '.join(x for x in [_m(o.get('distance_m')), o['direction']] if x)})"
            for o in result["objects"]]
    faces = [f"{f['name']} ({_m(f.get('distance_m'))}, {f['direction']})" for f in result["faces"]]
    parts = []
    if objs:
        parts.append("objects: " + ", ".join(objs[:limit]) + (f", +{len(objs) - limit} more" if len(objs) > limit else ""))
    if faces:
        parts.append("faces: " + ", ".join(faces[:limit]))
    return " | ".join(parts) or "nothing detected"


class VideoLog:
    """Collects the per-frame results of a video into a summary, a timeline, a text report and a CSV."""

    def __init__(self, source: str, width: int, height: int, fps: float, every: int = 1):
        self.source, self.width, self.height, self.fps, self.every = source, width, height, fps, every
        self.rows: list[dict] = []
        self.objects: dict[str, _Track] = {}
        self.faces: dict[str, _Track] = {}
        self.timeline: list[tuple[float, str]] = []
        self.new_people: list[str] = []
        self.warnings: list[str] = []
        self.frames_total = 0
        self.frames_analysed = 0
        self.seconds_taken = 0.0
        self._last_second = -1

    def add(self, frame: int, t: float, result: dict) -> None:
        self.frames_analysed += 1
        self.rows.extend(rows_for(result, frame, t))
        for label in {o["label"] for o in result["objects"]}:
            same = [o for o in result["objects"] if o["label"] == label]
            self.objects.setdefault(label, _Track()).update(
                t, len(same), [o.get("distance_m") for o in same])
        for name in {f["name"] for f in result["faces"]}:
            same = [f for f in result["faces"] if f["name"] == name]
            self.faces.setdefault(name, _Track()).update(t, len(same), [f.get("distance_m") for f in same])
        self.new_people += result["enrollment"]["new_people"]
        for w in result["warnings"]:
            if w not in self.warnings:
                self.warnings.append(w)
        if int(t) != self._last_second:
            self._last_second = int(t)
            self.timeline.append((t, _short(result)))

    @property
    def duration(self) -> float:
        return self.frames_total / self.fps if self.fps else 0.0

    def summary(self) -> dict:
        def table(tracks: dict[str, _Track], key: str) -> list[dict]:
            out = []
            for name, s in sorted(tracks.items(), key=lambda kv: -kv[1].frames):
                item = {key: name, "frames": s.frames, "first_seen_s": round(s.first, 2), "last_seen_s": round(s.last, 2),
                        "max_at_once": s.max_at_once, "closest_m": s.closest}
                out.append(item)
            return out

        return {"objects": table(self.objects, "label"), "faces": table(self.faces, "name"),
                "new_people": self.new_people}

    def text(self) -> str:
        details = (f"Video:    {self.width} x {self.height}, {self.fps:.1f} fps, {self.duration:.1f} s "
                   f"({self.frames_total} frames, {self.frames_analysed} analysed)")
        lines = _header(self.source, details)

        def fmt_time(t: float) -> str:
            return f"{int(t // 60):02d}:{t % 60:04.1f}"

        lines.append("OBJECTS (by type)")
        if not self.objects:
            lines.append("  none")
        for item in self.summary()["objects"]:
            lines.append(f"  {item['label']:<14} in {item['frames']:4d} frames   {fmt_time(item['first_seen_s'])}-"
                         f"{fmt_time(item['last_seen_s'])}   up to {item['max_at_once']} at once   "
                         f"closest {_m(item['closest_m'])}")
        lines += ["", "FACES"]
        if not self.faces:
            lines.append("  none")
        for item in self.summary()["faces"]:
            lines.append(f"  {item['name']:<14} in {item['frames']:4d} frames   {fmt_time(item['first_seen_s'])}-"
                         f"{fmt_time(item['last_seen_s'])}   closest {_m(item['closest_m'])}")
        lines += _footer({"new_people": self.new_people, "warnings": self.warnings})
        lines += ["", "TIMELINE (one line per second)"]
        lines += [f"  {fmt_time(t)}  {text}" for t, text in self.timeline]
        return "\n".join(lines) + "\n"

    def write(self, txt_path: Path, csv_path: Path) -> None:
        Path(txt_path).write_text(self.text())
        write_csv(csv_path, self.rows)
