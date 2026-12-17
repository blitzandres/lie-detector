"""Face module: MediaPipe Face Landmarker on every frame, a subject lock that never jumps to someone
nearby, 7-frame median + Gaussian smoothing of the mesh, py-feat action units, and the face signals."""

from __future__ import annotations

import math

import numpy as np

from .core import gaussian_smooth, rolling_median, runs

N_LANDMARKS = 478
SMOOTH_MEDIAN = 7
SMOOTH_SIGMA = 1.0          # frames, after the median
REFERENCE_SIGMA = 3.0       # frames, the "smoothed path" the jitter check compares against
JITTER_LIMIT_PX = 3.0

# Blendshape stand-ins, used only when py-feat weights cannot be loaded. The JSON says which source fed each AU.
AU_BLENDSHAPE_PROXY = {
    "AU01": ("browInnerUp",),
    "AU04": ("browDownLeft", "browDownRight"),
    "AU12": ("mouthSmileLeft", "mouthSmileRight"),
    "AU24": ("mouthPressLeft", "mouthPressRight"),
}


def parse_hint(hint: str | None) -> tuple[float, float]:
    """Where the subject sits: 'left', 'right', 'center', or 'x,y' in 0..1 of the frame."""
    named = {None: (0.5, 0.5), "center": (0.5, 0.5), "left": (0.25, 0.5), "right": (0.75, 0.5)}
    if hint in named:
        return named[hint]
    x, y = (float(v) for v in hint.split(","))
    return x, y


class SubjectLock:
    """Keeps the subject's face by position. A face only counts as the subject when it is near the last
    place the subject was seen; after a loss it is reacquired only near the start position. A face that
    is not near either is never taken, so the lock cannot hop to a neighbour."""

    def __init__(self, hint_xy: tuple[float, float], gate: float = 0.12, reacquire_gate: float = 0.2,
                 lost_frames_before_reset: int = 30):
        self.home = np.array(hint_xy, dtype=float)
        self.last = None
        self.gate = gate
        self.reacquire_gate = reacquire_gate
        self.lost = 0
        self.lost_reset = lost_frames_before_reset
        self.ever = False

    def pick(self, centers: list[np.ndarray], sizes: list[float]) -> int | None:
        if not centers:
            self._miss()
            return None
        c = np.stack(centers)
        if self.last is None:
            d = np.linalg.norm(c - self.home, axis=1)
            k = int(np.argmin(d))
            if d[k] > (self.reacquire_gate if self.ever else 0.35):
                self._miss()
                return None
        else:
            d = np.linalg.norm(c - self.last, axis=1)
            k = int(np.argmin(d))
            gate = max(self.gate, 0.6 * sizes[k])
            if d[k] > gate:
                self._miss()
                return None
        self.last = c[k]
        self.lost = 0
        self.ever = True
        return k

    def expected(self) -> tuple[float, float]:
        return tuple(self.last if self.last is not None else self.home)

    def would_miss(self, centers: list[np.ndarray], sizes: list[float]) -> bool:
        if not centers:
            return True
        c = np.stack(centers)
        ref = self.last if self.last is not None else self.home
        d = np.linalg.norm(c - ref, axis=1)
        k = int(np.argmin(d))
        gate = max(self.gate, 0.6 * sizes[k]) if self.last is not None else (self.reacquire_gate if self.ever else 0.35)
        return d[k] > gate

    def _miss(self):
        self.lost += 1
        if self.lost > self.lost_reset and self.last is not None:
            self.last = None  # reacquire near home only


def head_angles(matrix: np.ndarray) -> tuple[float, float, float]:
    """Yaw, pitch, roll in degrees from MediaPipe's facial transformation matrix."""
    r = np.asarray(matrix)[:3, :3]
    yaw = math.degrees(math.atan2(r[0, 2], r[2, 2]))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -r[1, 2]))))
    roll = math.degrees(math.atan2(r[1, 0], r[1, 1]))
    return yaw, pitch, roll


def run_landmarker(video_path: str, model_path: str, hint: str | None, fps: float, width: int, height: int,
                   max_faces: int = 4) -> dict:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO, num_faces=max_faces,
        min_face_detection_confidence=0.5, min_face_presence_confidence=0.5, min_tracking_confidence=0.5,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    lock = SubjectLock(parse_hint(hint))
    img_opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path), running_mode=vision.RunningMode.IMAGE, num_faces=1,
        min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    cap = cv2.VideoCapture(str(video_path))
    lms, bss, angles, n_faces, names, rescued = [], [], [], [], None, 0
    last_size = 0.3
    diffs, prev_small = [], None
    i = 0
    with vision.FaceLandmarker.create_from_options(opts) as lm, \
            vision.FaceLandmarker.create_from_options(img_opts) as lm_img:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (96, 54), interpolation=cv2.INTER_AREA)
            small = small.astype(np.float32)
            diffs.append(0.0 if prev_small is None else float(np.abs(small - prev_small).mean()))
            prev_small = small
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(round(1000 * i / fps)))
            faces = [np.array([[p.x, p.y] for p in f]) for f in (res.face_landmarks or [])]
            extra = [(res.face_blendshapes[j], res.facial_transformation_matrixes[j]) for j in range(len(faces))]
            centers = [f.mean(0) for f in faces]
            sizes = [float(np.ptp(f[:, 1])) for f in faces]
            if lock.would_miss(centers, sizes):
                # The tracker can miss a face it never detected; look again on a crop around where
                # the subject should be. The lock still decides, so this can't pull in a neighbour.
                cx, cy = lock.expected()
                half = max(0.2, 1.2 * last_size)
                x0, x1 = max(0.0, cx - half * height / width), min(1.0, cx + half * height / width)
                y0, y1 = max(0.0, cy - half), min(1.0, cy + half)
                crop = np.ascontiguousarray(rgb[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)])
                if crop.size:
                    r2 = lm_img.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
                    if r2.face_landmarks:
                        f = np.array([[x0 + p.x * (x1 - x0), y0 + p.y * (y1 - y0)] for p in r2.face_landmarks[0]])
                        faces.append(f)
                        extra.append((r2.face_blendshapes[0], r2.facial_transformation_matrixes[0]))
                        centers.append(f.mean(0))
                        sizes.append(float(np.ptp(f[:, 1])))
                        rescued += 1
            k = lock.pick(centers, sizes)
            n_faces.append(len(res.face_landmarks or []))
            if k is None:
                lms.append(np.full((N_LANDMARKS, 2), np.nan))
                bss.append(None)
                angles.append((np.nan, np.nan, np.nan))
            else:
                last_size = sizes[k]
                lms.append(faces[k] * np.array([width, height]))
                cats, mat = extra[k]
                names = names or [c.category_name for c in cats]
                bss.append([c.score for c in cats])
                angles.append(head_angles(mat))
            i += 1
    cap.release()
    names = names or []
    bs = np.array([b if b is not None else [np.nan] * len(names) for b in bss], dtype=float) if names else None
    return {"landmarks": np.array(lms), "blendshapes": bs, "blendshape_names": names,
            "angles": np.array(angles, dtype=float), "n_faces": np.array(n_faces), "fps": fps,
            "rescued_frames": rescued, "cuts": scene_cuts(np.array(diffs))}


CUT_JUMP = 0.25   # a one-frame jump of the whole mesh larger than this share of the face height is a cut


def scene_cuts(diffs: np.ndarray, min_jump: float = 2.0, ratio: float = 10.0) -> list[int]:
    """Frames where the picture changes at once: the mean grey-level change from the previous frame (on a
    96x54 thumbnail) is above `min_jump` and `ratio` times the median change of the 15 frames before."""
    cuts = []
    for i in range(1, len(diffs)):
        ref = float(np.median(diffs[max(1, i - 15):i])) if i > 1 else 0.0
        if diffs[i] > max(min_jump, ratio * ref):
            cuts.append(i)
    return cuts


def segments(landmarks: np.ndarray, cuts: list[int] | None = None) -> list[tuple[int, int]]:
    """Runs of frames with the subject's face, split at camera cuts (a scene change in the picture or a
    sudden jump of the whole mesh). Smoothing never runs across a cut, so the mesh doesn't slide from one
    shot into the next."""
    found = np.isfinite(landmarks).all(axis=(1, 2))
    cutset = set(cuts or [])
    out = []
    for a, b in runs(found):
        start = a
        for i in range(a + 1, b):
            if i in cutset:
                out.append((start, i))
                start = i
                continue
            h = float(np.ptp(landmarks[i - 1][:, 1]))
            jump = float(np.linalg.norm(landmarks[i].mean(0) - landmarks[i - 1].mean(0)))
            if h > 0 and jump > CUT_JUMP * h:
                out.append((start, i))
                start = i
        out.append((start, b))
    return out


def smooth_mesh(landmarks: np.ndarray, cuts: list[int] | None = None) -> np.ndarray:
    """7-frame median then a Gaussian, per landmark coordinate, inside each shot. Lost frames stay NaN."""
    sm = np.full(landmarks.shape, np.nan)
    for a, b in segments(landmarks, cuts):
        sm[a:b] = gaussian_smooth(rolling_median(landmarks[a:b], SMOOTH_MEDIAN), SMOOTH_SIGMA)
    return sm


def jitter_report(drawn: np.ndarray, raw: np.ndarray | None = None, cuts: list[int] | None = None) -> dict:
    """How far the drawn mesh moves off its smoothed path from one frame to the next: per frame, the
    mean over landmarks of |change in (drawn - reference)|, in source pixels, inside each shot."""
    steps = []
    for a, b in segments(raw if raw is not None else drawn, cuts):
        if b - a < 3:
            continue
        seg = drawn[a:b]
        resid = seg - gaussian_smooth(seg, REFERENCE_SIGMA)
        steps.append(np.linalg.norm(np.diff(resid, axis=0), axis=2).mean(axis=1))
    step = np.concatenate(steps) if steps else np.array([])
    step = step[np.isfinite(step)]
    if step.size == 0:
        return {"frames": 0, "max_px": None, "p99_px": None, "passed": None, "limit_px": JITTER_LIMIT_PX}
    return {"frames": int(step.size), "max_px": round(float(step.max()), 3),
            "p99_px": round(float(np.percentile(step, 99)), 3), "mean_px": round(float(step.mean()), 3),
            "passed": bool(step.max() < JITTER_LIMIT_PX), "limit_px": JITTER_LIMIT_PX}


def blendshape(bs: np.ndarray, names: list[str], *keys: str) -> np.ndarray:
    cols = [names.index(k) for k in keys]
    return np.nanmean(bs[:, cols], axis=1)


def pyfeat_aus(video_path: str, landmarks: np.ndarray, fps: float, every: int = 3) -> dict | None:
    """FACS AU intensities from py-feat on every `every`th frame where the subject was found, using the
    subject's box from the lock so py-feat scores the same face. Returns None if the weights can't load."""
    try:
        import cv2
        import torch
        from feat import Detectorv1
    except Exception:
        return None
    try:
        det = Detectorv1(device="cpu")
    except Exception:
        return None
    cap = cv2.VideoCapture(str(video_path))
    rows, idxs = [], []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every == 0 and np.isfinite(landmarks[i]).all():
            xy = landmarks[i]
            x0, y0 = np.maximum(xy.min(0) - 0.25 * np.ptp(xy, 0), 0).astype(int)
            x1, y1 = (xy.max(0) + 0.25 * np.ptp(xy, 0)).astype(int)
            crop = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
            if crop.size:
                img = torch.from_numpy(crop).permute(2, 0, 1)
                fex = det.detect(img, data_type="tensor", progress_bar=False)
                if len(fex):
                    big = fex.iloc[int(np.argmax((fex["FaceRectWidth"] * fex["FaceRectHeight"]).to_numpy()))]
                    rows.append([float(big.get(a, np.nan)) for a in ("AU01", "AU04", "AU12", "AU24")])
                    idxs.append(i)
        i += 1
    cap.release()
    if not rows:
        return None
    n = landmarks.shape[0]
    arr = np.array(rows)
    out = {}
    for j, au in enumerate(("AU01", "AU04", "AU12", "AU24")):
        full = np.interp(np.arange(n), idxs, arr[:, j], left=np.nan, right=np.nan)
        full[~np.isfinite(landmarks).all(axis=(1, 2))] = np.nan
        out[au] = full
    return {"aus": out, "source": "py-feat Detectorv1 xgb", "every_n_frames": every}


def face_series(det: dict, aus: dict | None) -> dict:
    """Per-frame raw face series the fusion turns into signals."""
    bs, names = det["blendshapes"], det["blendshape_names"]
    n = det["landmarks"].shape[0]
    series, sources = {}, {}
    for au, keys in AU_BLENDSHAPE_PROXY.items():
        if aus is not None and au in aus["aus"]:
            series[au] = aus["aus"][au]
            sources[au] = aus["source"]
        elif bs is not None:
            series[au] = blendshape(bs, names, *keys)
            sources[au] = "MediaPipe blendshape " + "+".join(keys) + " (py-feat weights unavailable)"
        else:
            series[au] = np.full(n, np.nan)
            sources[au] = "unavailable"
    if bs is not None:
        series["blink"] = blendshape(bs, names, "eyeBlinkLeft", "eyeBlinkRight")
        series["gaze_down"] = blendshape(bs, names, "eyeLookDownLeft", "eyeLookDownRight")
        sources["blink"] = "MediaPipe eyeBlink (py-feat has no AU45)"
        sources["gaze_down"] = "MediaPipe eyeLookDown"
    series["yaw"] = det["angles"][:, 0]
    series["pitch"] = det["angles"][:, 1]
    sources["yaw"] = sources["pitch"] = "MediaPipe facial transformation matrix"
    return {"series": series, "sources": sources}


def blink_events(blink: np.ndarray, fps: float, threshold: float = 0.5) -> list[dict]:
    from .core import runs

    out = []
    for a, b in runs(np.nan_to_num(blink) >= threshold):
        d = (b - a) / fps
        if 0.03 <= d <= 0.5:
            out.append({"start": round(a / fps, 3), "end": round(b / fps, 3), "duration": round(d, 3)})
    return out
