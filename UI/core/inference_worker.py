# core/inference_worker.py
from __future__ import annotations
import csv, time, json, hashlib
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from .utils import FPSMeter, ensure_dir, sanitize
from .roi import ROI
from .gradcam import overlay_cam_on_bgr


class InferenceWorker(QThread):
    frame_ready = pyqtSignal(object)   # QImage (as object)
    stats = pyqtSignal(dict)
    log = pyqtSignal(str)
    alert = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, src, adapter, output_dir: Path, save_frames: bool,
                 csv_path: Path, roi: Optional[ROI], trigger_roi: Optional[ROI],
                 red_frac_threshold: float, metadata: dict | None,
                 trigger_mode: str = "edge",
                 burst_frames: int = 2,
                 show_red_mask: bool = False,
                 desktop_monitor_idx: int = 1,
                 gradcam_live: bool = False,
                 save_gradcam: bool = False):
        super().__init__()
        self.src = src
        self.adapter = adapter
        self.output_dir = Path(output_dir)
        self.save_frames = save_frames
        self.csv_path = Path(csv_path)
        self.roi = roi
        self.trigger_roi = trigger_roi
        self.red_frac_threshold = float(red_frac_threshold)
        self.metadata = metadata or {}
        self.trigger_mode = trigger_mode
        self.burst_frames = max(1, int(burst_frames))
        self.show_red_mask = bool(show_red_mask)
        self.desktop_monitor_idx = max(1, int(desktop_monitor_idx))
        self.gradcam_live = bool(gradcam_live)
        self.save_gradcam = bool(save_gradcam)

        self._running = True
        self._prev_red = False
        self._burst_counter = 0
        self._notified_empty_trigger = False
        self._prev_hash = None  # duplicate suppression

    def stop(self):
        self._running = False

    def _open_capture(self):
        cap = cv2.VideoCapture(self.src)
        if not cap.isOpened() and isinstance(self.src, str):
            try: cap.release()
            except Exception: pass
            cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
        return cap

    def _grab_desktop(self):
        import mss
        with mss.mss() as sct:
            monitors = sct.monitors
            idx = min(max(1, self.desktop_monitor_idx), len(monitors)-0)
            monitor = monitors[idx]
            shot = sct.grab(monitor)   # BGRA
            arr = np.asarray(shot)     # (h,w,4)
            bgr = np.ascontiguousarray(arr[:, :, :3])
            return bgr

    @staticmethod
    def _red_present(bgr: np.ndarray, frac_threshold: float) -> tuple[bool, np.ndarray | None]:
        if bgr is None or bgr.size == 0:
            return False, None
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lower1 = np.array([0, 70, 50], dtype=np.uint8)
        upper1 = np.array([10, 255, 255], dtype=np.uint8)
        lower2 = np.array([170, 70, 50], dtype=np.uint8)
        upper2 = np.array([180, 255, 255], dtype=np.uint8)
        mask1 = cv2.inRange(hsv, lower1, upper1)
        mask2 = cv2.inRange(hsv, lower2, upper2)
        mask = cv2.bitwise_or(mask1, mask2)
        frac = float(np.count_nonzero(mask)) / mask.size
        return (frac >= frac_threshold), mask

    @staticmethod
    def cv_to_qimage(cv_bgr):
        from PyQt6.QtGui import QImage
        if cv_bgr is None:
            return QImage()
        cv_bgr = np.ascontiguousarray(cv_bgr, dtype=np.uint8)
        rgb = cv2.cvtColor(cv_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bpl = ch * w
        return QImage(bytes(rgb.data), w, h, bpl, QImage.Format.Format_RGB888).copy()

    def run(self):
        try:
            ensure_dir(self.csv_path.parent)
            f = open(self.csv_path, "w", newline="", encoding="utf-8")
            writer = csv.DictWriter(f, fieldnames=[
                "ts", "src", "frame", "roi", "trigger_roi", "red_present",
                "pred_class", "pred_prob", "saving", "fps",
                "metadata", "trigger_mode", "burst_frames"
            ])
            writer.writeheader()

            fpsm = FPSMeter()
            frame_idx = 0

            cap = None
            using_desktop = (self.src == "desktop")
            if not using_desktop:
                cap = self._open_capture()
                if not cap.isOpened():
                    self.alert.emit(f"Cannot open source: {self.src}")
                    self.finished.emit()
                    f.close()
                    return

            while self._running:
                if using_desktop:
                    frame = self._grab_desktop()
                    ok = frame is not None
                else:
                    ok, frame = cap.read()

                if not ok or frame is None:
                    if using_desktop:
                        time.sleep(0.02); continue
                    break

                draw = frame.copy()

                # Trigger ROI
                trig_crop = frame
                trig_rect = None
                if self.trigger_roi:
                    x, y, w, h = self.trigger_roi.as_tuple()
                    x2, y2 = x + w, y + h
                    x, y = max(0, x), max(0, y)
                    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                    if x2 <= x or y2 <= y:
                        if not self._notified_empty_trigger:
                            self.alert.emit("Trigger ROI is empty; using full frame for red detection.")
                            self._notified_empty_trigger = True
                        trig_crop = frame
                    else:
                        trig_crop = frame[y:y2, x:x2]
                        trig_rect = (x, y, w, h)
                        cv2.rectangle(draw, (x, y), (x + w, y + h), (0, 0, 255), 2)
                else:
                    if not self._notified_empty_trigger:
                        self.alert.emit("No Trigger ROI set. Using full frame for red detection.")
                        self._notified_empty_trigger = True

                # Red detection
                try:
                    red_on, red_mask = self._red_present(trig_crop, self.red_frac_threshold)
                except Exception as e:
                    self.alert.emit(f"Red detection error: {e}")
                    red_on, red_mask = False, None

                # Optional red mask overlay
                if self.show_red_mask and red_mask is not None and trig_rect is not None:
                    mx, my, mw, mh = trig_rect
                    mask3 = cv2.cvtColor(red_mask, cv2.COLOR_GRAY2BGR)
                    mask3[:, :, 2] = np.maximum(mask3[:, :, 2], 180)
                    overlay = trig_crop.copy()
                    cv2.addWeighted(mask3, 0.35, overlay, 0.65, 0, overlay)
                    draw[my:my+mh, mx:mx+mw] = overlay

                # Class ROI crop
                crop = frame
                crop_rect = None
                if self.roi:
                    x, y, w, h = self.roi.as_tuple()
                    x2, y2 = x + w, y + h
                    x, y = max(0, x), max(0, y)
                    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                    if x2 > x and y2 > y:
                        crop = frame[y:y2, x:x2]
                        crop_rect = (x, y, w, h)
                        cv2.rectangle(draw, (x, y), (x + w, y + h), (0, 255, 0), 2)

                # Trigger logic
                if self.trigger_mode == "gate":
                    active = not red_on
                else:
                    if self._prev_red and not red_on:
                        self._burst_counter = self.burst_frames
                    active = self._burst_counter > 0
                    if active:
                        self._burst_counter -= 1
                self._prev_red = red_on

                pred_class, pred_prob = "-", 0.0
                cam_overlay = None

                if active:
                    try:
                        pred_class, pred_prob, _ = self.adapter.predict(
                            crop, self.metadata if self.adapter.use_hn else None
                        )
                        # Live Grad-CAM
                        if self.gradcam_live and pred_class != "-":
                            class_idx = None
                            try:
                                class_idx = self.adapter.class_names.index(pred_class)
                            except Exception:
                                pass
                            try:
                                cam = self.adapter.gradcam(
                                    crop, class_idx=class_idx,
                                    metadata=self.metadata if self.adapter.use_hn else None
                                )
                                if cam is not None:
                                    cam_overlay = overlay_cam_on_bgr(crop.copy(), cam, alpha=0.38)
                            except Exception as e:
                                self.alert.emit(f"Grad-CAM error: {e}")
                    except Exception as e:
                        self.alert.emit(f"Inference error: {e}")
                        pred_class, pred_prob = "-", 0.0

                # HUD
                if active:
                    txt, col = f"{pred_class}  {pred_prob*100:.1f}%", (0, 255, 0)
                elif red_on:
                    txt, col = "PAUSED (red)", (0, 0, 255)
                else:
                    txt, col = "IDLE", (180, 180, 180)
                cv2.rectangle(draw, (10, 10), (10 + max(260, len(txt)*11), 44), (0, 0, 0), -1)
                cv2.putText(draw, txt, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)

                # Paste live CAM into preview
                if cam_overlay is not None and crop_rect is not None:
                    x, y, w, h = crop_rect
                    x2, y2 = x + w, y + h
                    if cam_overlay.shape[0] == h and cam_overlay.shape[1] == w:
                        draw[y:y+h, x:x+w] = cv2.addWeighted(draw[y:y+h, x:x+w], 0.4, cam_overlay, 0.6, 0)

                # Emit frame
                self.frame_ready.emit(self.cv_to_qimage(draw))

                # Duplicate suppression
                is_dup = False
                if active:
                    try:
                        hsh = hashlib.md5(np.ascontiguousarray(crop)).hexdigest()
                        is_dup = (hsh == self._prev_hash)
                        self._prev_hash = hsh
                    except Exception:
                        is_dup = False

                # Save (frame + optional Grad-CAM)
                saved = False
                if self.save_frames and active and pred_class != "-" and not is_dup:
                    cls_dir = ensure_dir(self.output_dir / sanitize(pred_class))
                    fn = f"{frame_idx:08d}.jpg"
                    cv2.imwrite(str(cls_dir / fn), crop if self.roi else frame)
                    saved = True
                    if self.save_gradcam:
                        try:
                            # if we didn't compute live CAM, compute once here
                            if cam_overlay is None:
                                class_idx = None
                                try:
                                    class_idx = self.adapter.class_names.index(pred_class)
                                except Exception:
                                    pass
                                cam = self.adapter.gradcam(
                                    crop, class_idx=class_idx,
                                    metadata=self.metadata if self.adapter.use_hn else None
                                )
                                if cam is not None:
                                    cam_overlay = overlay_cam_on_bgr(crop.copy(), cam, alpha=0.45)
                            if cam_overlay is not None:
                                cv2.imwrite(str(cls_dir / f"{frame_idx:08d}_cam.jpg"), cam_overlay)
                        except Exception as e:
                            self.alert.emit(f"Save Grad-CAM error: {e}")

                # CSV + stats
                fps = FPSMeter().tick()  # local tick -> stable enough per loop
                writer.writerow({
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "src": str(self.src),
                    "frame": frame_idx,
                    "roi": self.roi.as_tuple() if self.roi else None,
                    "trigger_roi": self.trigger_roi.as_tuple() if self.trigger_roi else None,
                    "red_present": red_on,
                    "pred_class": pred_class,
                    "pred_prob": round(float(pred_prob), 5),
                    "saving": saved,
                    "fps": round(fps, 2),
                    "metadata": json.dumps(self.metadata, ensure_ascii=False),
                    "trigger_mode": self.trigger_mode,
                    "burst_frames": self.burst_frames
                })
                f.flush()

                self.stats.emit({
                    "frame": frame_idx,
                    "saved": saved,
                    "fps": round(fps, 2),
                    "pred": pred_class,
                    "prob": float(pred_prob),
                    "active": active,
                    "trigger_mode": self.trigger_mode
                })

                frame_idx += 1

        except Exception as e:
            self.alert.emit(f"Worker error: {e}")
        finally:
            try:
                if 'cap' in locals() and cap is not None:
                    cap.release()
            except Exception:
                pass
            try:
                if 'f' in locals():
                    f.close()
            except Exception:
                pass
            self.finished.emit()
