"""Synthetic video and a colour-threshold detector, for testing the pipeline only.

This detector knows nothing about vehicles. It must never be used by the application.
"""

import cv2
import numpy as np

from roadsentinel.detect import Detection

WIDTH, HEIGHT, FPS = 640, 360, 20
COLOURS = {"car": (0, 0, 220), "motorcycle": (0, 200, 0)}  # BGR


def write_video(path, frames=60, codec="VP80"):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), FPS, (WIDTH, HEIGHT))
    assert writer.isOpened(), f"cannot write {codec} video"
    for i in range(frames):
        image = np.full((HEIGHT, WIDTH, 3), 60, np.uint8)
        cv2.rectangle(image, (20 + 6 * i, 80), (120 + 6 * i, 150), COLOURS["car"], -1)
        cv2.rectangle(image, (560 - 5 * i, 220), (600 - 5 * i, 300), COLOURS["motorcycle"], -1)
        writer.write(image)
    writer.release()


class ColourDetector:
    name = "synthetic colour detector (tests only)"
    fingerprint = "0" * 64

    def detect(self, image):
        found = []
        for label, colour in COLOURS.items():
            low = np.clip(np.array(colour) - 70, 0, 255).astype(np.uint8)
            high = np.clip(np.array(colour) + 70, 0, 255).astype(np.uint8)
            count, _, stats, _ = cv2.connectedComponentsWithStats(cv2.inRange(image, low, high))
            for x, y, w, h, area in stats[1:count]:
                if area > 300:
                    found.append(Detection((float(x), float(y), float(x + w), float(y + h)), label, 0.9))
        return found
