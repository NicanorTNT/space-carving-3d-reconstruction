"""Voxel grid, space carving and PLY export."""
import cv2
import numpy as np


class VoxelGrid:
    """Cube of resolution**3 voxels centred on the turntable axis, with its base at the given height (mm)."""

    def __init__(self, side, base, resolution):
        self.size = side / resolution
        self.origin = np.array([-side / 2, -side / 2, base])
        self.occupied = np.ones((resolution,) * 3, dtype=bool)

    def centers(self):
        """Centres of the voxels that are still occupied, shape (n, 3)."""
        return self.origin + (np.argwhere(self.occupied) + 0.5) * self.size

    def carve(self, mask, rvec, tvec, camera_matrix):
        """Remove the voxels whose centre falls outside the silhouette and return the projection of the others.

        Voxels outside the image are kept: this view tells nothing about them.
        """
        if not self.occupied.any():
            return np.empty((0, 2), int)
        projected, _ = cv2.projectPoints(self.centers(), rvec, tvec, camera_matrix, None)
        pixels = np.floor(projected[:, 0]).astype(int)
        height, width = mask.shape
        visible = np.all((pixels >= 0) & (pixels < (width, height)), axis=1)
        keep = ~visible
        keep[visible] = mask[pixels[visible, 1], pixels[visible, 0]]
        self.occupied[self.occupied] = keep
        return pixels[keep & visible]

    def surface(self):
        """Quads between occupied and empty voxels, shape (n, 4, 3), counter-clockwise seen from outside."""
        padded = np.pad(self.occupied, 1)
        quads = []
        for axis in range(3):
            u, v = np.eye(3, dtype=int)[[(axis + 1) % 3, (axis + 2) % 3]]
            corners = np.array([0 * u, u, u + v, v])
            for side in (0, 1):
                neighbour = np.roll(padded, 1 - 2 * side, axis=axis)[1:-1, 1:-1, 1:-1]
                cells = np.argwhere(self.occupied & ~neighbour)
                offsets = corners + side * np.eye(3, dtype=int)[axis]
                quads.append(cells[:, None] + (offsets if side else offsets[::-1]))
        return self.origin + np.concatenate(quads) * self.size

    def save_ply(self, path):
        """Write the surface of the model as a binary PLY mesh."""
        quads = self.surface()
        faces = np.empty(len(quads), dtype=[("count", "u1"), ("vertices", "<i4", 4)])
        faces["count"] = 4
        faces["vertices"] = np.arange(len(quads) * 4).reshape(-1, 4)
        header = ("ply\nformat binary_little_endian 1.0\n"
                  "element vertex {}\nproperty float x\nproperty float y\nproperty float z\n"
                  "element face {}\nproperty list uchar int vertex_indices\nend_header\n")
        with open(path, "wb") as file:
            file.write(header.format(len(quads) * 4, len(quads)).encode("ascii"))
            file.write(quads.astype("<f4").tobytes())
            file.write(faces.tobytes())
