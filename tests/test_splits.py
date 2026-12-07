import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from lvt.core import Project, UserError
from lvt.splits import apply_split_plan, plan_balanced_split, plan_conflict_fix


class GroupedSplitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.project = Project.create(self.root / "project", "Split test", ["part"])

    def tearDown(self):
        self.temp.cleanup()

    def add(self, group, count, split="train", status="approved"):
        for _ in range(count):
            index = len(self.project.data["images"])
            source = self.root / f"photo-{index}.png"
            Image.new("RGB", (32, 24), (index, index // 256, 70)).save(source)
            self.project.import_images([source])
            self.project.data["images"][-1].update(
                group=group, split=split, status=status,
                boxes=[{"class": 0, "xyxy": [.1, .1, .8, .8]}])
        self.project.save()

    def test_balanced_preview_is_repeatable_and_does_not_edit(self):
        for group in range(9):
            self.add(f"session-{group}", 2)
        before = copy.deepcopy(self.project.data)
        plan = plan_balanced_split(self.project, {"train": 34, "val": 33, "test": 33})
        self.assertEqual(plan["counts"], {"train": 6, "val": 6, "test": 6})
        self.assertEqual(plan, plan_balanced_split(self.project, plan["ratios"]))
        self.assertEqual(self.project.data, before)
        apply_split_plan(self.project, plan)
        self.assertFalse(self.project.validate()["errors"])
        for group in range(9):
            self.assertEqual(len({row["split"] for row in self.project.data["images"]
                                  if row["group"] == f"session-{group}"}), 1)
        self.project.undo()
        self.assertEqual(self.project.data["images"], before["images"])

    def test_one_capture_session_is_never_divided_to_meet_percentages(self):
        self.add("session-a", 6, "train")
        self.add("session-a", 2, "val")
        self.add("session-a", 1, "test")
        before = copy.deepcopy(self.project.data)
        with self.assertRaisesRegex(UserError, "Only 1 independent"):
            plan_balanced_split(self.project, {"train": 34, "val": 33, "test": 33})
        self.assertEqual(self.project.data, before)
        plan = plan_conflict_fix(self.project)
        self.assertEqual(plan["changed_images"], 3)
        self.assertTrue(plan["warnings"])
        apply_split_plan(self.project, plan)
        self.assertEqual({row["split"] for row in self.project.data["images"]}, {"train"})
        errors = self.project.validate()["errors"]
        self.assertFalse(any("crosses" in error for error in errors))
        self.assertTrue(any("validation" in error for error in errors))

    def test_duplicate_pixels_join_different_groups_and_pending_images_follow(self):
        self.add("first", 2, "train")
        self.add("second", 2, "val")
        self.add("third", 2, "test")
        self.add("fourth", 2, "train")
        rows = self.project.data["images"]
        self.project.image_path(rows[2]).write_bytes(self.project.image_path(rows[0]).read_bytes())
        rows[3]["status"] = "edited"
        plan = plan_balanced_split(self.project, {"train": 34, "val": 33, "test": 33})
        self.assertEqual(plan["independent_groups"], 3)
        apply_split_plan(self.project, plan)
        self.assertEqual(len({row["split"] for row in rows[:4]}), 1)
        self.assertEqual(rows[3]["status"], "edited")
        self.assertFalse(self.project.validate()["errors"])

    def test_two_groups_allow_zero_test_and_keep_train_val_nonempty(self):
        self.add("large", 8)
        self.add("small", 2)
        plan = plan_balanced_split(self.project, {"train": 80, "val": 20, "test": 0})
        self.assertEqual(plan["counts"], {"train": 8, "val": 2, "test": 0})

    def test_missing_unreviewed_file_does_not_block_reviewed_data(self):
        for group in range(3):self.add(str(group), 1)
        self.add("pending-session", 1, status="pending")
        self.project.image_path(self.project.data["images"][-1]).unlink()
        plan = plan_balanced_split(self.project, {"train": 34, "val": 33, "test": 33})
        self.assertEqual(plan["counts"], {"train": 1, "val": 1, "test": 1})

    def test_group_merges_are_transitive(self):
        for group in ("a", "b", "c", "d"):
            self.add(group, 2)
        rows = self.project.data["images"]
        self.project.image_path(rows[2]).write_bytes(self.project.image_path(rows[0]).read_bytes())
        self.project.image_path(rows[4]).write_bytes(self.project.image_path(rows[3]).read_bytes())
        with self.assertRaisesRegex(UserError, "Only 2 independent"):
            plan_balanced_split(self.project, {"train": 34, "val": 33, "test": 33})

    def test_stale_preview_cannot_overwrite_new_edits(self):
        for group in range(3):self.add(str(group), 1)
        plan = plan_balanced_split(self.project, {"train": 34, "val": 33, "test": 33})
        self.project.data["images"][0]["note"] = "new review"
        with self.assertRaisesRegex(UserError, "changed after this preview"):
            apply_split_plan(self.project, plan)

    def test_failed_save_restores_memory_and_undo_history(self):
        self.add("session", 1)
        self.add("session", 1, "val")
        before = copy.deepcopy(self.project.data)
        original_file = self.project.file.read_bytes()
        plan = plan_conflict_fix(self.project)
        with patch.object(self.project, "save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):apply_split_plan(self.project, plan)
        self.assertEqual(self.project.data, before)
        self.assertEqual(self.project.file.read_bytes(), original_file)
        self.assertEqual(self.project.undo_stack, [])

    def test_finished_toggle_persists_and_editing_reopens_review(self):
        self.add("session", 1, status="edited")
        row = self.project.data["images"][0]
        self.project.set_finished(row, True)
        self.assertEqual(Project(self.project.folder).data["images"][0]["status"], "approved")
        self.project.set_boxes(row, [{"class": 0, "xyxy": [.2, .2, .7, .7]}])
        self.assertEqual(row["status"], "edited")
        self.project.set_finished(row, True)
        self.project.set_finished(row, False)
        self.assertEqual(row["status"], "edited")

    def test_empty_finished_requires_explicit_negative_review(self):
        self.add("session", 1, status="pending")
        row = self.project.data["images"][0]
        row["boxes"] = []
        with self.assertRaises(UserError):self.project.set_finished(row, True)
        self.assertEqual(row["status"], "pending")
        self.project.approve(row, negative=True)
        self.assertEqual(row["status"], "negative")

    def test_random_photos_splits_81_images_in_one_group_and_generates_names(self):
        self.add("session-a", 81)
        before=copy.deepcopy(self.project.data)
        plan=plan_balanced_split(self.project,{"train":34,"val":33,"test":33},mode="images",seed=42)
        self.assertEqual(plan["counts"],{"train":27,"val":27,"test":27})
        self.assertEqual(self.project.data,before)
        apply_split_plan(self.project,plan)
        self.assertFalse(self.project.validate()["errors"])
        self.assertEqual(len({row["group"] for row in self.project.data["images"]}),81)
        for row in self.project.data["images"]:
            self.assertTrue(row["group"].startswith("auto-"+row["split"]+"-"))
            self.assertEqual(row["source_capture_group"],"session-a")
        self.project.undo()
        self.assertEqual(self.project.data["images"],before["images"])

    def test_random_photos_uses_percentage_rounding_and_repeatable_seed(self):
        self.add("ungrouped",81)
        ratios={"train":70,"val":15,"test":15}
        first=plan_balanced_split(self.project,ratios,mode="images",seed=3)
        self.assertEqual(first["counts"],{"train":57,"val":12,"test":12})
        self.assertEqual(first,plan_balanced_split(self.project,ratios,mode="images",seed=3))
        other=plan_balanced_split(self.project,ratios,mode="images",seed=4)
        self.assertEqual(first["counts"],other["counts"])
        self.assertNotEqual(first["assignments"],other["assignments"])

    def test_random_photos_keep_exact_duplicates_together(self):
        self.add("ungrouped",6)
        rows=self.project.data["images"]
        self.project.image_path(rows[1]).write_bytes(self.project.image_path(rows[0]).read_bytes())
        plan=plan_balanced_split(self.project,{"train":34,"val":33,"test":33},mode="images",seed=10)
        self.assertEqual(plan["assignments"][rows[0]["id"]],plan["assignments"][rows[1]["id"]])
        self.assertEqual(plan["groups"][rows[0]["id"]],plan["groups"][rows[1]["id"]])
        apply_split_plan(self.project,plan)
        self.assertFalse(self.project.validate()["errors"])

    def test_random_snapshot_records_strategy_and_grouped_mode_restores_sources(self):
        for group in range(3):self.add(f"session-{group}",3)
        plan=plan_balanced_split(self.project,{"train":34,"val":33,"test":33},mode="images",seed=6)
        apply_split_plan(self.project,plan)
        snapshot=self.project.snapshot()
        import json
        manifest=json.loads((snapshot/"manifest.json").read_text())
        self.assertEqual(manifest["split_strategy"]["mode"],"images")
        self.assertEqual(manifest["split_strategy"]["seed"],6)
        frozen=(snapshot/"manifest.json").read_bytes()
        grouped=plan_balanced_split(self.project,plan["ratios"],mode="groups")
        apply_split_plan(self.project,grouped)
        self.assertEqual({row["group"] for row in self.project.data["images"]},
                         {"session-0","session-1","session-2"})
        self.assertFalse(self.project.validate()["errors"])
        self.assertEqual((snapshot/"manifest.json").read_bytes(),frozen)


if __name__ == "__main__":
    unittest.main()
