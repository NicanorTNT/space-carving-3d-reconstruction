"""Voxel grid and space carving."""
import cv2
import numpy as np


class VoxelGrid:
    """Cube of resolution**3 voxels centred on the turntable axis, with its base at the given height (mm).

    A voxel is removed when it falls outside the silhouette in more than max_misses views. With max_misses = 0 a single
    wrong silhouette or pose is enough to erase a part of the object.
    """

    def __init__(self, side, base, resolution, max_misses=0):
        self.size = side / resolution
        self.origin = np.array([-side / 2, -side / 2, base])
        self.resolution = resolution
        self.max_misses = max_misses
        # Voxels that are still in the model: grid indices, centres and number of views that contradict them.
        self.indices = np.indices((resolution,) * 3, dtype=np.int16).reshape(3, -1).T
        self.centers = (self.origin + (self.indices + 0.5) * self.size).astype(np.float32)
        self.misses = np.zeros(len(self.indices), dtype=np.int32)

    def __len__(self):
        return len(self.indices)

    def occupancy(self):
        """Boolean array of shape (resolution, resolution, resolution)."""
        occupied = np.zeros((self.resolution,) * 3, dtype=bool)
        occupied[tuple(self.indices.T)] = True
        return occupied

    def carve(self, mask, rvec, tvec, camera_matrix):
        """Update the grid with one view and return the pixels of the voxels inside the silhouette.

        Voxels outside the image are not affected: this view tells nothing about them.
        """
        pixels, depth = project(self.centers, rvec, tvec, camera_matrix)
        height, width = mask.shape
        visible = np.all((pixels >= 0) & (pixels < (width, height)), axis=1) & (depth > 0)
        columns, rows = pixels[visible].T.astype(int)
        inside = np.zeros(len(self), dtype=bool)
        inside[visible] = mask[rows, columns]
        self.misses += visible & ~inside
        keep = self.misses <= self.max_misses
        if not keep.all():
            self.indices, self.centers, self.misses = self.indices[keep], self.centers[keep], self.misses[keep]
        return pixels[inside].astype(int)


def project(points, rvec, tvec, camera_matrix):
    """Project 3D points without distortion. Return their pixel coordinates and their depth."""
    rotation, _ = cv2.Rodrigues(rvec)
    matrix = (camera_matrix @ rotation).astype(points.dtype)
    offset = (camera_matrix @ np.reshape(tvec, 3)).astype(points.dtype)
    homogeneous = points @ matrix.T + offset
    depth = homogeneous[:, 2]
    safe_depth = np.where(depth > 0, depth, 1)
    return homogeneous[:, :2] / safe_depth[:, None], depth
