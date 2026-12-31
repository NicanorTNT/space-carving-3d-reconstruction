"""Smooth coloured mesh from a voxel model."""
import cv2
import numpy as np

from voxels import project

SMOOTHING = 1.0  # standard deviation of the Gaussian filter, in voxels
PADDING = 4  # empty voxels around the model, so that the filter and the surface never touch the border
DEPTH_CELL = 6  # pixels, side of the cells of the depth map used to find the hidden vertices
DEPTH_MARGIN = 4  # mm


class Mesh:
    """Quad mesh with one colour (BGR) for each vertex."""

    def __init__(self, vertices, quads):
        self.vertices = vertices
        self.quads = quads
        self.colors = np.full((len(vertices), 3), 200, dtype=np.uint8)

    @classmethod
    def from_voxels(cls, grid):
        """Smooth surface of the largest connected part of the model."""
        field = np.pad(largest_component(grid.occupancy()), PADDING).astype(np.float32)
        vertices, quads = surface_nets(gaussian_filter(field, SMOOTHING) - 0.5)
        return cls(grid.origin + (vertices - PADDING + 0.5) * grid.size, quads)

    def normals(self):
        """Unit normals of the vertices, pointing outwards."""
        a, b, c, d = self.vertices[self.quads].transpose(1, 0, 2)
        faces = np.repeat(np.cross(c - a, d - b), 4, axis=0)
        normals = np.stack([np.bincount(self.quads.ravel(), faces[:, k], len(self.vertices)) for k in range(3)], 1)
        return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)

    def paint(self, views, camera_matrix):
        """Colour the vertices from (frame, mask, rvec, tvec) views. Return the fraction seen by at least one of them.

        Each vertex takes the average of the views where it is not hidden, mostly from those that face it. The vertices
        that are never seen take the colour of their neighbours.
        """
        normals = self.normals()
        total, weights = np.zeros((len(self.vertices), 3)), np.zeros(len(self.vertices))
        for frame, mask, rvec, tvec in views:
            pixels, depth = project(self.vertices, rvec, tvec, camera_matrix)
            height, width = mask.shape
            visible = np.all((pixels >= 0) & (pixels < (width, height)), axis=1) & (depth > 0)
            columns, rows = np.where(visible[:, None], pixels, 0).astype(int).T
            visible &= mask[rows, columns]

            # Coarse depth map of the vertices, to discard those behind another part of the object.
            cells = rows // DEPTH_CELL, columns // DEPTH_CELL
            nearest = np.full((height // DEPTH_CELL + 1, width // DEPTH_CELL + 1), np.inf)
            np.minimum.at(nearest, cells, np.where(visible, depth, np.inf))
            visible &= depth < cv2.erode(nearest, np.ones((3, 3)))[cells] + DEPTH_MARGIN

            rotation, _ = cv2.Rodrigues(rvec)
            towards_camera = -(rotation.T @ np.reshape(tvec, 3)) - self.vertices
            towards_camera /= np.linalg.norm(towards_camera, axis=1, keepdims=True)
            weight = visible * np.clip(np.sum(normals * towards_camera, axis=1), 0, 1) ** 4
            total += weight[:, None] * frame[rows, columns]
            weights += weight
        seen = weights > 1e-3
        if seen.any():
            colors = total / np.maximum(weights, 1e-9)[:, None]
            self.colors = np.clip(self._fill(colors, seen), 0, 255).round().astype(np.uint8)
        return seen.mean()

    def _fill(self, colors, known):
        """Spread the known colours along the edges of the mesh, one ring of vertices at a time."""
        edges = np.concatenate([self.quads, np.roll(self.quads, -1, axis=1)]).reshape(2, -1)
        start, end = np.concatenate([edges, edges[::-1]], axis=1)
        colors, known = colors.copy(), known.copy()
        while not known.all():
            useful = known[start] & ~known[end]
            if not useful.any():
                break
            count = np.bincount(end[useful], minlength=len(colors))
            new = count > 0
            for k in range(3):
                colors[new, k] = np.bincount(end[useful], colors[start[useful], k], len(colors))[new] / count[new]
            known |= new
        return colors

    def save_ply(self, path):
        """Write a binary PLY file with vertex colours."""
        vertices = np.empty(len(self.vertices), dtype=[("position", "<f4", 3), ("color", "u1", 3)])
        vertices["position"], vertices["color"] = self.vertices, self.colors[:, ::-1]
        faces = np.empty(len(self.quads), dtype=[("count", "u1"), ("vertices", "<i4", 4)])
        faces["count"], faces["vertices"] = 4, self.quads
        header = ("ply\nformat binary_little_endian 1.0\n"
                  "element vertex {}\nproperty float x\nproperty float y\nproperty float z\n"
                  "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                  "element face {}\nproperty list uchar int vertex_indices\nend_header\n")
        with open(path, "wb") as file:
            file.write(header.format(len(vertices), len(faces)).encode("ascii"))
            file.write(vertices.tobytes())
            file.write(faces.tobytes())


def largest_component(occupied):
    """Keep only the largest group of voxels connected through their faces."""
    # Label each slice on its own, then join the labels that touch each other in consecutive slices.
    labels, count = np.zeros(occupied.shape, dtype=int), 1
    for layer, target in zip(occupied, labels):
        number, layer_labels = cv2.connectedComponents(layer.astype(np.uint8), connectivity=4)
        target[layer] = layer_labels[layer] + count - 1
        count += number - 1
    parent = np.arange(count)

    def root(label):
        while parent[label] != label:
            label = parent[label]
        return label

    touching = occupied[:-1] & occupied[1:]
    for a, b in np.unique(np.stack([labels[:-1][touching], labels[1:][touching]], 1), axis=0):
        parent[root(a)] = root(b)
    labels = np.array([root(label) for label in range(count)])[labels]
    sizes = np.bincount(labels[occupied], minlength=count)
    return occupied & (labels == sizes.argmax())


def gaussian_filter(field, sigma):
    """Separable Gaussian filter of a 3D array whose border is empty."""
    offsets = np.arange(-PADDING + 1, PADDING)
    kernel = np.exp(-offsets ** 2 / (2 * sigma ** 2))
    kernel /= kernel.sum()
    for axis in range(3):
        field = sum(weight * np.roll(field, offset, axis) for weight, offset in zip(kernel, offsets))
    return field


def surface_nets(field):
    """Zero level set of a 3D field, positive inside, with the naive surface nets algorithm.

    Every cell crossed by the surface gets a vertex, the average of the points where the surface cuts its edges. Every
    grid edge cut by the surface gives a quad that joins the four cells around it.
    """
    inside = field > 0
    cells, cuts = [], []
    for axis in range(3):
        step, u, v = np.roll(np.eye(3, dtype=int), -axis, axis=0)
        edges = np.argwhere(np.diff(inside, axis=axis))
        first, second = field[tuple(edges.T)], field[tuple((edges + step).T)]
        cuts.append(edges + (first / (first - second))[:, None] * step)
        around = edges[:, None] - np.array([u + v, v, 0 * u, u])
        entering = first <= 0
        around[entering] = around[entering][:, ::-1]
        cells.append(around)
    cells, cuts = np.concatenate(cells), np.repeat(np.concatenate(cuts), 4, axis=0)
    _, quads = np.unique(np.ravel_multi_index(np.moveaxis(cells, -1, 0), field.shape), return_inverse=True)
    quads = quads.ravel()
    vertices = np.stack([np.bincount(quads, cuts[:, k]) for k in range(3)], 1) / np.bincount(quads)[:, None]
    return vertices, quads.reshape(-1, 4)
