"""Reconstruct an object from a turntable video by space carving."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from camera import Camera
from pose import estimate_pose, find_markers
from silhouette import silhouette
from voxels import VoxelGrid

ROOT = Path(__file__).resolve().parent

# Side of the initial cube and height of its base (mm), and whether the holes of the silhouette have to be filled.
OBJECTS = {
    1: dict(side=120, base=80, fill_holes=True),
    2: dict(side=125, base=80, fill_holes=False),
    3: dict(side=130, base=70, fill_holes=True),
    4: dict(side=100, base=80, fill_holes=True),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object", type=int, choices=OBJECTS, required=True, help="object to reconstruct")
    parser.add_argument("--voxels", type=int, default=60, help="voxels per side of the grid (default: %(default)s)")
    parser.add_argument("--video", type=Path, help="input video (default: data/obj0<object>.mp4)")
    parser.add_argument("--output", type=Path, help="output mesh (default: output/<object>.ply)")
    parser.add_argument("--no-display", action="store_true", help="do not show the carving while it runs")
    args = parser.parse_args()
    if args.voxels < 1:
        parser.error("--voxels must be positive")
    return args


def show(frame, markers, pixels):
    """Draw markers and voxels on the frame. Return False if the user asked to quit."""
    for index, vertices in markers.items():
        cv2.polylines(frame, [vertices.astype(np.int32)], True, (0, 255, 0), 2)
        cv2.putText(frame, str(index), tuple(int(c) for c in vertices[0]), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 0), 2)
    frame[pixels[:, 1], pixels[:, 0]] = (0, 0, 255)
    cv2.imshow("Space carving (space: pause, q: quit)", frame)
    key = cv2.waitKey(1)
    if key == ord(" "):
        key = cv2.waitKey()
    return key != ord("q")


def main():
    args = parse_args()
    config = OBJECTS[args.object]
    video = args.video or ROOT / "data" / "obj0{}.mp4".format(args.object)
    output = args.output or ROOT / "output" / "{}.ply".format(args.object)

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit("Can not open {}".format(video))
    frame_size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    camera = Camera.load(ROOT / "calibration", frame_size)
    grid = VoxelGrid(config["side"], config["base"], args.voxels)

    errors, skipped = [], 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame = camera.undistort(frame)
        markers = find_markers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        pose = estimate_pose(markers, camera.matrix)
        if pose is None:
            skipped += 1
            continue
        rvec, tvec, error = pose
        errors.append(error)
        pixels = grid.carve(silhouette(frame, config["fill_holes"]), rvec, tvec, camera.matrix)
        if not args.no_display and not show(frame, markers, pixels):
            raise SystemExit("Interrupted, model not saved")

    if not errors:
        raise SystemExit("No marker found in {}".format(video))
    output.parent.mkdir(parents=True, exist_ok=True)
    grid.save_ply(output)
    print("{} frames used, {} skipped".format(len(errors), skipped))
    print("Median reprojection error: {:.2f} px".format(np.median(errors)))
    print("{} voxels of {:.2f} mm saved in {}".format(grid.occupied.sum(), grid.size, output))


if __name__ == "__main__":
    main()
