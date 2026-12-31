"""Camera pose from the coded markers printed around the turntable.

The turntable carries 24 arrow-shaped markers, one every 15 degrees. Each marker is a pentagon with a single concave
vertex and holds five dots that encode its index in binary (black = 1, innermost dot = least significant bit).
All the coordinates are in millimetres, with the origin at the centre of the turntable and z pointing up.
"""
import cv2
import numpy as np

MARKER_COUNT = 24
MIN_MARKER_AREA = 5500  # pixels
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 40, 0.001)

# Marker 0: outline starting from the concave vertex, and centres of the dots.
OUTLINE = np.array([[70, 0], [65, 5], [98, 5], [98, -5], [65, -5]], dtype=np.float64)
DOTS = np.array([[75, 0], [79.5, 0], [84, 0], [88.5, 0], [93, 0]], dtype=np.float64)


def _all_outlines():
    """Outline of every marker on the turntable, as an array of shape (24, 5, 3)."""
    angles = -2 * np.pi * np.arange(MARKER_COUNT) / MARKER_COUNT
    cos, sin = np.cos(angles), np.sin(angles)
    rotations = np.stack([np.stack([cos, -sin], -1), np.stack([sin, cos], -1)], -2)
    outlines = np.einsum("mij,pj->mpi", rotations, OUTLINE)
    return np.concatenate([outlines, np.zeros((MARKER_COUNT, len(OUTLINE), 1))], -1)


OUTLINES = _all_outlines()


def _order_vertices(polygon):
    """Sort a pentagon like OUTLINE, or return None if it does not have exactly one concave vertex."""
    before = polygon - np.roll(polygon, 1, axis=0)
    after = np.roll(polygon, -1, axis=0) - polygon
    turns = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
    x, y = polygon.T
    if np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:
        polygon, turns = polygon[::-1], -turns[::-1]
    concave = np.flatnonzero(turns < 0)
    return np.roll(polygon, -concave[0], axis=0) if len(concave) == 1 else None


def _read_index(binary, vertices):
    """Decode the dots of a marker, or return None if they are not a valid index."""
    to_image = cv2.getPerspectiveTransform(OUTLINE[1:].astype(np.float32), vertices[1:].astype(np.float32))
    cols, rows = cv2.perspectiveTransform(DOTS[None], to_image)[0].astype(int).T
    if min(cols.min(), rows.min()) < 0 or cols.max() >= binary.shape[1] or rows.max() >= binary.shape[0]:
        return None
    index = int(np.sum((binary[rows, cols] == 0) << np.arange(len(DOTS))))
    return index if index < MARKER_COUNT else None


def find_markers(gray):
    """Return {marker index: image coordinates of its five vertices}."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    markers = {}
    for contour in contours:
        if cv2.contourArea(contour) < MIN_MARKER_AREA:
            continue
        polygon = cv2.approxPolyDP(contour, 5, True)[:, 0]
        vertices = _order_vertices(polygon.astype(np.float64)) if len(polygon) == len(OUTLINE) else None
        if vertices is None:
            continue
        index = _read_index(binary, vertices)
        if index is not None:
            corners = vertices.astype(np.float32).reshape(-1, 1, 2)
            markers[index] = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), SUBPIX_CRITERIA).reshape(-1, 2)
    return markers


def estimate_pose(markers, camera_matrix):
    """Return (rvec, tvec, RMS reprojection error in pixels), or None if the pose can not be estimated."""
    if not markers:
        return None
    world = np.concatenate([OUTLINES[index] for index in markers])
    image = np.concatenate(list(markers.values())).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(world, image, camera_matrix, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    projected, _ = cv2.projectPoints(world, rvec, tvec, camera_matrix, None)
    error = np.sqrt(np.mean(np.sum((projected[:, 0] - image) ** 2, axis=1)))
    return rvec, tvec, error
