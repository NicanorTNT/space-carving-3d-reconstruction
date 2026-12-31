# 3D reconstruction by space carving

Reconstructs small objects as smooth coloured meshes from a single video of a rotating turntable, using classic computer vision
only: camera calibration, coded markers, pose estimation and silhouettes. Python, OpenCV and NumPy, no machine learning.

![The four reconstructed models: toy parrot, toy triceratops, snack pack, figurine](docs/models.gif)

## How it works

1. **Calibration** ([calibrate.py](calibrate.py)): estimates intrinsics and lens distortion from a chessboard video.
   Every frame is then undistorted and cropped, and the camera matrix is updated accordingly ([camera.py](camera.py)).
2. **Pose** ([pose.py](pose.py)): finds the arrow-shaped markers printed around the turntable. Each one is a pentagon
   with a single concave vertex, which fixes its orientation, and five dots that encode its index in binary. The refined
   corners of all the visible markers give the camera pose through PnP.
3. **Silhouette** ([silhouette.py](silhouette.py)): separates the object from the blue backdrop with an HSV threshold.
4. **Carving** ([voxels.py](voxels.py)): starts from a full cube of voxels, projects their centres into every view and
   removes those that fall outside the silhouette in more than 2% of the views. This tolerance keeps a few wrong
   silhouettes or poses from erasing parts of the object.
5. **Mesh** ([mesh.py](mesh.py)): keeps the largest connected component, smooths it and extracts its surface with the
   naive surface nets algorithm. Each vertex takes its colour from the views that face it, with a depth test to skip those
   where it is hidden. The result is saved as a PLY mesh.

## Results

One frame every three is used, with a grid of 128 voxels per side.

| Object | Views | Voxel size | Voxels | Vertices | Median reprojection error |
|---|---|---|---|---|---|
| 1. Toy parrot | 281 | 0.94 mm | 206,705 | 34,926 | 1.14 px |
| 2. Toy triceratops | 215 | 0.98 mm | 72,614 | 21,131 | 1.14 px |
| 3. Snack pack | 164 | 1.02 mm | 220,253 | 38,812 | 1.06 px |
| 4. Figurine | 203 | 0.78 mm | 134,662 | 28,176 | 1.08 px |

The videos are 1920x1080. The meshes are in [models](models) and can be opened with MeshLab or Blender. They include the
top of the cup on which the objects stand.

Two details of the pose estimation cut the median reprojection error from about 2.6 to 1.1 px: refining the corners on
the grayscale image instead of the thresholded one, and not rounding the marker coordinates to whole millimetres.

## Usage

```
pip install -r requirements.txt
python reconstruct.py --object 2
```

The model is written to `output/2.ply`. Useful options:

- `--voxels 200`: finer grid
- `--step 1`: use every frame
- `--tolerance 0`: strict carving, a single view is enough to remove a voxel
- `--video path/to/video.mp4`, `--output path/to/model.ply`: custom input and output
- `--no-display`: do not open the preview window

In the preview, press space to pause and `q` to quit without saving.

The input videos are course material and are not included. The scripts expect them as `data/calibration.mp4` and
`data/obj01.mp4` ... `data/obj04.mp4`. The calibration is already in [calibration](calibration); to repeat it, run
`python calibrate.py`.

## Limitations

- Space carving recovers the visual hull, so concavities that never appear in a silhouette are filled.
- The camera sees 74-85% of the vertices well enough to colour them. The others, mostly on top of the objects, take the
  colour of their neighbours.
- The backdrop colour range is fixed and has to be tuned for other scenes.
- The marker layout is the one of the printed turntable used in the videos.

## Background

This started as my project for the university course "Geometric and 3D Computer Vision", and was later rewritten for this
repository.