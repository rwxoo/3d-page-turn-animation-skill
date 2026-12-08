import unittest
from PIL import Image
from compare_frames import compare_images


class ComparisonTests(unittest.TestCase):
    def test_identical_frame(self):
        a = Image.new('RGBA', (12, 12), (60, 100, 70, 255))
        r = compare_images(a, a)
        self.assertEqual(r['rgba']['exactPixelFraction'], 1)
        self.assertEqual(r['contourTolerancePixels']['0']['missingPixels'], 0)

    def test_size_mismatch_is_not_automatically_fitted(self):
        with self.assertRaises(ValueError):
            compare_images(Image.new('RGBA', (8, 8)), Image.new('RGBA', (9, 8)))

    def test_opaque_hole_survives_contour_tolerance(self):
        a = Image.new('RGBA', (20, 20), (90, 130, 90, 255))
        b = a.copy()
        for y in range(5, 15):
            for x in range(5, 15):
                b.putpixel((x, y), (0, 0, 0, 0))
        r = compare_images(a, b)
        self.assertEqual(r['contourTolerancePixels']['0']['missingPixels'], 100)
        self.assertGreater(r['contourTolerancePixels']['3']['missingPixels'], 0)

    def test_invisible_rgb_and_visible_fringe_are_distinguished(self):
        a = Image.new('RGBA', (8, 8), (255, 255, 255, 0))
        b = Image.new('RGBA', (8, 8), (0, 0, 0, 0))
        r = compare_images(a, b)
        self.assertEqual(r['rgba']['maximumChannelError'], 255)
        self.assertEqual(r['composited']['black']['maximumChannelError'], 0)
        b.putpixel((3, 3), (255, 255, 255, 30))
        r = compare_images(a, b)
        self.assertGreater(r['composited']['black']['maximumChannelError'], 0)

    def test_same_silhouette_does_not_mean_same_texture(self):
        a = Image.new('RGBA', (8, 8), (10, 100, 10, 255))
        b = Image.new('RGBA', (8, 8), (200, 180, 100, 255))
        r = compare_images(a, b)
        self.assertEqual(r['silhouetteIoU'], 1)
        self.assertEqual(r['rgba']['exactPixelFraction'], 0)


if __name__ == '__main__':
    unittest.main()
