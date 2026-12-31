"""Calibrate the camera from a video of a chessboard."""
import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
BOARD = (6, 9)  # inner corners
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def sample_frames(video):
    """Yield one grayscale frame per second."""
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit("Can not open {}".format(video))
    step = max(1, round(capture.get(cv2.CAP_PROP_FPS)))
    index = 0
    while capture.grab():
        if index % step == 0:
            yield cv2.cvtColor(capture.retrieve()[1], cv2.COLOR_BGR2GRAY)
        index += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=ROOT / "data" / "calibration.mp4")
    parser.add_argument("--output", type=Path, default=ROOT / "calibration", help="folder of K.npy and dist.npy")
    args = parser.parse_args()

    # The scale of the board does not affect the intrinsics, so its squares have side 1.
    board = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
    board[:, :2] = np.indices(BOARD).T.reshape(-1, 2)

    views, frame_size = [], None
    for gray in sample_frames(args.video):
        frame_size = gray.shape[::-1]
        found, corners = cv2.findChessboardCorners(gray, BOARD)
        if found:
            views.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUBPIX_CRITERIA))
    if not views:
        raise SystemExit("Chessboard not found in {}".format(args.video))

    error, matrix, distortion, _, _ = cv2.calibrateCamera([board] * len(views), views, frame_size, None, None)
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "K.npy", matrix)
    np.save(args.output / "dist.npy", distortion)
    print("{} views, reprojection error {:.2f} px".format(len(views), error))


if __name__ == "__main__":
    main()
