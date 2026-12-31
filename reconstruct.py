"""Reconstruct an object from a turntable video by space carving."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from camera import Camera
from mesh import Mesh
from pose import estimate_pose, find_markers
from silhouette import silhouette
from voxels import VoxelGrid

ROOT = Path(__file__).resolve().parent
COLOR_VIEWS = 40  # frames kept in memory to colour the model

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
    parser.add_argument("--voxels", type=int, default=128, help="voxels per side of the grid (default: %(default)s)")
    parser.add_argument("--step", type=int, default=3, help="use one frame every STEP (default: %(default)s)")
    parser.add_argument("--tolerance", type=float, default=2,
                        help="percentage of views that can contradict a voxel before it is removed "
                             "(default: %(default)s)")
    parser.add_argument("--video", type=Path, help="input video (default: data/obj0<object>.mp4)")
    parser.add_argument("--output", type=Path, help="output mesh (default: output/<object>.ply)")
    parser.add_argument("--no-display", action="store_true", help="do not show the carving while it runs")
    args = parser.parse_args()
    if args.voxels < 1 or args.step < 1 or not 0 <= args.tolerance < 100:
        parser.error("--voxels and --step must be positive, --tolerance between 0 and 100")
    return args


def read_frames(capture, step):
    """Yield one frame every step."""
    index = 0
    while capture.grab():
        if index % step == 0:
            ok, frame = capture.retrieve()
            if ok:
                yield frame
        index += 1


def show(frame, markers, pixels):
    """Draw markers and voxels on a copy of the frame. Return False if the user asked to quit."""
    frame = frame.copy()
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
    view_count = max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) // args.step)
    camera = Camera.load(ROOT / "calibration", frame_size)
    grid = VoxelGrid(config["side"], config["base"], args.voxels, max_misses=int(view_count * args.tolerance / 100))

    errors, skipped, color_views = [], 0, []
    for number, frame in enumerate(read_frames(capture, args.step)):
        frame = camera.undistort(frame)
        markers = find_markers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        pose = estimate_pose(markers, camera.matrix)
        if pose is None:
            skipped += 1
            continue
        rvec, tvec, error = pose
        errors.append(error)
        mask = silhouette(frame, config["fill_holes"])
        pixels = grid.carve(mask, rvec, tvec, camera.matrix)
        if number % max(1, view_count // COLOR_VIEWS) == 0:
            color_views.append((frame, mask, rvec, tvec))
        if not args.no_display and not show(frame, markers, pixels):
            raise SystemExit("Interrupted, model not saved")

    if not errors:
        raise SystemExit("No marker found in {}".format(video))
    if not len(grid):
        raise SystemExit("No voxel left, check the silhouettes")
    mesh = Mesh.from_voxels(grid)
    if not len(mesh.vertices):
        raise SystemExit("The model is too thin for this grid, increase --voxels")
    seen = mesh.paint(color_views, camera.matrix)
    output.parent.mkdir(parents=True, exist_ok=True)
    mesh.save_ply(output)
    print("{} views used, {} skipped".format(len(errors), skipped))
    print("Median reprojection error: {:.2f} px".format(np.median(errors)))
    print("{} voxels of {:.2f} mm, {} vertices, {:.0f}% of them coloured from the video".format(
        len(grid), grid.size, len(mesh.vertices), 100 * seen))
    print("Saved in {}".format(output))


if __name__ == "__main__":
    main()
