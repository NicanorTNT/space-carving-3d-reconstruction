"""Camera intrinsics and lens undistortion."""
import cv2
import numpy as np


class Camera:
    """Undistorts frames and exposes the intrinsic matrix valid for the result."""

    def __init__(self, matrix, distortion, frame_size):
        matrix_new, (x, y, w, h) = cv2.getOptimalNewCameraMatrix(matrix, distortion, frame_size, 1, frame_size)
        self._maps = cv2.initUndistortRectifyMap(matrix, distortion, None, matrix_new, frame_size, cv2.CV_16SC2)
        self._crop = np.s_[y:y + h, x:x + w]
        # Cropping moves the image origin, so the principal point moves with it.
        self.matrix = matrix_new - np.array([[0, 0, x], [0, 0, y], [0, 0, 0]])

    @classmethod
    def load(cls, folder, frame_size):
        return cls(np.load(folder / "K.npy"), np.load(folder / "dist.npy"), frame_size)

    def undistort(self, frame):
        return cv2.remap(frame, *self._maps, cv2.INTER_LINEAR)[self._crop]
