"""Object silhouette: everything that does not have the colour of the backdrop."""
import cv2
import numpy as np

# HSV range of the backdrop. Tune it for videos with a different light or background.
BACKDROP_MIN = (95, 59, 37)
BACKDROP_MAX = (204, 172, 155)


def silhouette(frame, fill_holes=True):
    """Return a boolean mask of the foreground.

    fill_holes closes the regions of the object that look like the backdrop. It has to be disabled when the backdrop is
    really visible through the object, e.g. between the legs of an animal.
    """
    backdrop = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), BACKDROP_MIN, BACKDROP_MAX)
    mask = cv2.morphologyEx(cv2.bitwise_not(backdrop), cv2.MORPH_CLOSE, np.ones((10, 10), np.uint8))
    if fill_holes:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(mask, contours, -1, 255, cv2.FILLED)
    return mask > 0
