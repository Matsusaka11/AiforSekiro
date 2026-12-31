import unittest

import cv2
import numpy as np

from enemy_vision.combat_filter import combat_visible


def combat():
    bgr = np.full((540, 960, 3), 35, np.uint8)
    cv2.circle(bgr, (65, 35), 7, (30, 50, 210), -1)
    cv2.circle(bgr, (64, 469), 7, (165, 85, 200), -1)
    return bgr


def menu():
    bgr = np.full((540, 960, 3), 65, np.uint8)
    bgr[36:70, 120:265] = (20, 132, 238)
    bgr[451:458, 78:236] = (30, 42, 114)
    for x in (82, 98, 112):
        cv2.circle(bgr, (x, 440), 6, (165, 85, 200), -1)
    return bgr


class CombatFilterTests(unittest.TestCase):
    def test_low_health_and_resolutions(self):
        frame = combat()
        for pixels in (0, 2, 45, 180):
            frame[46:53, 55:55 + pixels] = (24, 33, 105)
            frame[488:495, 55:55 + pixels] = (30, 40, 111)
            for shape in ((960, 540), (1280, 720), (1366, 768), (1920, 1080), (2560, 1440)):
                with self.subTest(pixels=pixels, shape=shape):
                    self.assertIs(combat_visible(cv2.resize(frame, shape)), True)

    def test_alternative_anchors_without_pips(self):
        frame = np.full((540, 960, 3), 25, np.uint8)
        frame[61:69, 60:120:4] = 230
        self.assertFalse(combat_visible(frame))
        frame[455:506:4, 880:894] = 240
        self.assertTrue(combat_visible(frame))

    def test_equipment_overlay_and_transition(self):
        inventory = menu()
        self.assertFalse(combat_visible(inventory))
        # During menu fades the upper gauge can remain visible on the scene.
        scene = combat()
        scene[450:] = 30
        for alpha in (0.1, 0.3, 0.6, 0.9):
            image = cv2.addWeighted(inventory, alpha, scene, 1 - alpha, 0)
            self.assertFalse(combat_visible(image))
        self.assertFalse(combat_visible(combat() // 3))

    def test_blank_or_isolated_pixel_is_not_enough(self):
        frame = np.zeros((540, 960, 3), np.uint8)
        self.assertFalse(combat_visible(frame))
        self.assertFalse(combat_visible(255 - frame))
        frame[35, 65] = (30, 50, 210)
        frame[469, 64] = (165, 85, 200)
        self.assertFalse(combat_visible(frame))
        self.assertFalse(combat_visible(frame[:2]))
        with self.assertRaises(ValueError):
            combat_visible(frame[:, :, 0])


if __name__ == "__main__":
    unittest.main()
