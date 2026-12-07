"""Unit tests for offline Auto Background Eraser, Freehand Keep-Draw, and Project undo/restore."""
import tempfile
import unittest
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

from lvt.core import Project
from lvt.cutout import (
    auto_pick_mask,
    freehand_mask,
    paint_mask,
    apply_background_erase,
    combine_masks,
)


def make_test_image():
    """Create a 320x240 image with a distinct blue rectangle on a light gray background."""
    img = Image.new("RGB", (320, 240), (230, 232, 235))
    ImageDraw.Draw(img).rectangle((80, 60, 220, 180), fill=(35, 95, 190))
    return img


class CutoutEngineTests(unittest.TestCase):
    def test_auto_pick_extracts_object_shape_and_tight_bbox(self):
        img = make_test_image()
        mask, poly, xyxy = auto_pick_mask(img, (150 / 320, 120 / 240), tolerance=0.28, use_grabcut=False)
        self.assertEqual(mask.size, img.size)
        self.assertIsNotNone(xyxy)
        self.assertGreaterEqual(len(poly), 4)
        # Expected normalized box is roughly [80/320, 60/240, 220/320, 180/240] = [0.25, 0.25, 0.6875, 0.75]
        self.assertAlmostEqual(xyxy[0], 0.25, delta=0.04)
        self.assertAlmostEqual(xyxy[1], 0.25, delta=0.04)
        self.assertAlmostEqual(xyxy[2], 0.6875, delta=0.04)
        self.assertAlmostEqual(xyxy[3], 0.75, delta=0.04)
        # Background corner should be excluded (0), object center should be kept (255)
        self.assertEqual(mask.getpixel((5, 5)), 0)
        self.assertEqual(mask.getpixel((150, 120)), 255)

    def test_freehand_mask_rasterizes_polygon_and_bbox(self):
        pts = [(0.2, 0.2), (0.6, 0.2), (0.6, 0.8), (0.2, 0.8)]
        mask, poly, xyxy = freehand_mask((200, 100), pts)
        self.assertEqual(mask.size, (200, 100))
        self.assertIsNotNone(xyxy)
        self.assertGreaterEqual(len(poly), 4)
        self.assertAlmostEqual(xyxy[0], 0.2, delta=0.02)
        self.assertAlmostEqual(xyxy[1], 0.2, delta=0.02)
        self.assertAlmostEqual(xyxy[2], 0.6, delta=0.02)
        self.assertAlmostEqual(xyxy[3], 0.8, delta=0.02)
        self.assertEqual(mask.getpixel((80, 50)), 255)
        self.assertEqual(mask.getpixel((5, 5)), 0)

    def test_paint_mask_keep_and_erase_strokes(self):
        base = Image.new("L", (200, 200), 0)
        kept, _, xyxy = paint_mask(base, [(0.5, 0.5), (0.6, 0.5)], radius_px=15, keep=True)
        self.assertIsNotNone(xyxy)
        self.assertEqual(kept.getpixel((100, 100)), 255)
        erased, _, _ = paint_mask(kept, [(0.5, 0.5)], radius_px=20, keep=False)
        self.assertEqual(erased.getpixel((100, 100)), 0)

    def test_apply_background_erase_fills_without_modifying_original(self):
        img = make_test_image()
        orig_corner = img.getpixel((5, 5))
        mask, _, _ = auto_pick_mask(img, (150 / 320, 120 / 240), tolerance=0.28, use_grabcut=False)
        for mode, expected in [("gray", (114, 114, 114)), ("white", (255, 255, 255)), ("black", (0, 0, 0))]:
            out = apply_background_erase(img, mask, fill_mode=mode, feather_px=0)
            self.assertEqual(out.getpixel((5, 5)), expected)
            self.assertEqual(out.getpixel((150, 120)), (35, 95, 190))
        # Blur mode succeeds and preserves RGB
        blurred = apply_background_erase(img, mask, fill_mode="blur", feather_px=1)
        self.assertEqual(blurred.mode, "RGB")
        # Original image untouched
        self.assertEqual(img.getpixel((5, 5)), orig_corner)

    def test_combine_masks_unions_multiple_objects(self):
        m1, _, _ = freehand_mask((100, 100), [(0.1, 0.1), (0.3, 0.1), (0.3, 0.3), (0.1, 0.3)])
        m2, _, _ = freehand_mask((100, 100), [(0.6, 0.6), (0.8, 0.6), (0.8, 0.8), (0.6, 0.8)])
        union = combine_masks([m1, m2], (100, 100))
        self.assertEqual(union.getpixel((20, 20)), 255)
        self.assertEqual(union.getpixel((70, 70)), 255)
        self.assertEqual(union.getpixel((50, 50)), 0)


class ProjectCutoutIntegrationTests(unittest.TestCase):
    def test_apply_restore_undo_and_snapshot_with_erased_background(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "sample.png"
            make_test_image().save(src)
            src2 = root / "sample2.png"
            make_test_image().save(src2)
            # Make src2 slightly different so it's not deduplicated
            im2 = make_test_image()
            im2.putpixel((0, 0), (229, 232, 235))
            im2.save(src2)

            proj = Project.create(root / "proj", "Cutout Test", ["widget"])
            proj.import_images([src, src2])
            r0, r1 = proj.data["images"][0], proj.data["images"][1]
            r0["group"], r0["split"] = "s1", "train"
            r1["group"], r1["split"] = "s2", "val"

            clean = proj.clean_source_image(r0)
            mask, poly, xyxy = auto_pick_mask(clean, (150 / 320, 120 / 240), tolerance=0.28, use_grabcut=False)
            boxes = [{"class": 0, "xyxy": xyxy, "polygon": poly, "source": "auto_erase", "occluded": False, "difficult": False}]
            proj.apply_cutout_background(r0, mask, fill_mode="gray", boxes=boxes)

            # Verify training image copy has erased gray corner, while original stays intact
            erased_img = Image.open(proj.image_path(r0))
            self.assertEqual(erased_img.getpixel((5, 5)), (114, 114, 114))
            self.assertTrue(r0["bg_erased"])
            self.assertEqual(proj.clean_source_image(r0).getpixel((5, 5)), (230, 232, 235))

            # Undo restores original background pixels too
            proj.undo()
            r0 = proj.data["images"][0]
            self.assertFalse(r0.get("bg_erased", False))
            self.assertEqual(Image.open(proj.image_path(r0)).getpixel((5, 5)), (230, 232, 235))

            # Redo re-applies erased background
            proj.undo(redo=True)
            r0, r1 = proj.data["images"][0], proj.data["images"][1]
            self.assertTrue(r0.get("bg_erased"))
            self.assertEqual(Image.open(proj.image_path(r0)).getpixel((5, 5)), (114, 114, 114))

            # Approve both and freeze snapshot cleanly
            proj.set_boxes(r1, [{"class": 0, "xyxy": xyxy, "occluded": False, "difficult": False}])
            proj.approve(r0)
            proj.approve(r1)
            snap = proj.snapshot()
            self.assertTrue((snap / "data.yaml").is_file())
            self.assertTrue((snap / "manifest.json").is_file())

            # Restore original background explicitly
            proj.restore_original_background(r0)
            self.assertFalse(r0.get("bg_erased"))
            self.assertEqual(Image.open(proj.image_path(r0)).getpixel((5, 5)), (230, 232, 235))


if __name__ == "__main__":
    unittest.main()
