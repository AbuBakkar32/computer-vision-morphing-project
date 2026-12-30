"""
Author: Abu Bakkar Siddikk
Date: 2026-12-29

Description: Dense face landmarks with MediaPipe Face Mesh (468 points).

Why dense landmarks? YuNet gives only 5 points (eyes, nose, mouth corners).
Five points are enough to find and align a face, but not to blend two faces
or to compare face shape in detail. MediaPipe Face Mesh gives 468 points
over the whole face, so we use it for morph synthesis and shape clues.

If MediaPipe cannot run on a machine (for example a missing system library
such as libEGL on Linux), this module falls back to the 189-point FRLL
template files (.tem) for neutral photos. The fallback is reported through
the `source` attribute so results are never silently mislabelled.
"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TASK_MODEL = ROOT / "models" / "face_landmarker.task"


def load_frll_template(tem_path):
    """Read the 189 FRLL landmarks from a .tem file (fallback source)."""
    return np.loadtxt(tem_path, skiprows=1, max_rows=189).astype(np.float64)


class DenseLandmarker:
    """MediaPipe Face Landmarker wrapper with an honest FRLL fallback."""

    def __init__(self, task_model=None):
        self.source = "unavailable"
        self.error = None
        self._landmarker = None
        model = Path(task_model) if task_model else DEFAULT_TASK_MODEL
        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            if not model.exists():
                raise FileNotFoundError(f"MediaPipe model not found: {model}")
            options = vision.FaceLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(model)),
                num_faces=1,
            )
            self._mp = mp
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
            self.source = "mediapipe_face_mesh_468"
        except Exception as exc:  # missing libEGL, missing model, old API, ...
            self.error = f"{type(exc).__name__}: {exc}"
            self.source = "frll_template_189_fallback"

    @property
    def mediapipe_available(self):
        return self._landmarker is not None

    def landmarks(self, img, tem_path=None):
        """Return (N, 2) landmark points in image pixel coordinates.

        Uses MediaPipe when available. Otherwise uses the FRLL .tem template
        if one is given. Raises RuntimeError if neither source works.
        """
        if self._landmarker is not None:
            h, w = img.shape[:2]
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect(mp_image)
            if not result.face_landmarks:
                raise ValueError("MediaPipe found no face in the image")
            pts = np.array([[p.x * w, p.y * h] for p in result.face_landmarks[0]],
                           dtype=np.float64)
            # The Tasks model returns 478 points: the 468 Face Mesh points
            # plus 10 iris points. We keep the 468 Face Mesh points, as
            # written in the proposal.
            return pts[:468]
        if tem_path is not None and Path(tem_path).exists():
            return load_frll_template(tem_path)
        raise RuntimeError(
            "No dense landmarks available. MediaPipe failed to start "
            f"({self.error}) and no FRLL .tem template was given. "
            "On Linux, install the system libraries libegl1 and libgles2, "
            "then run download_models.py again."
        )
