import json, tempfile, unittest, uuid
from pathlib import Path
from PIL import Image
from lvt.core import Project, UserError, read, sha, Diagnostics, write
from lvt.jobs import Jobs

class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.project=Project.create(self.root/"project","Tools",["hammer","pliers"])
        self.paths=[]
        for i in range(3):
            path=self.root/f"image{i}.png"
            Image.new("RGB",(120,80),(i*50,30,100)).save(path);self.paths.append(path)
        self.project.import_images(self.paths)

    def tearDown(self):self.temp.cleanup()

    def approved(self):
        for i,row in enumerate(self.project.data["images"]):
            row.update(group=f"session{i}",split=["train","val","test"][i],status="approved",
                       boxes=[{"class":i%2,"xyxy":[.1,.2,.7,.8]}])
        self.project.save()

    def test_original_preservation_and_idempotence(self):
        report=self.project.import_images(self.paths)
        self.assertEqual(report["duplicates"],3)
        self.assertEqual(len(self.project.data["images"]),3)
        for row,path in zip(self.project.data["images"],self.paths):
            self.assertEqual(sha(self.project.folder/row["original"]),sha(path))

    def test_pending_images_cannot_be_silently_trained(self):
        self.assertTrue(self.project.validate()["errors"])
        with self.assertRaises(UserError):self.project.snapshot()

    def test_group_leakage_blocks_snapshot(self):
        self.approved()
        for row in self.project.data["images"]:row["group"]="same-burst"
        self.assertTrue(any("crosses" in s for s in self.project.validate()["errors"]))

    def test_ungrouped_blocks_snapshot(self):
        self.approved();self.project.data["images"][0]["group"]="ungrouped"
        self.assertTrue(any("capture group" in s for s in self.project.validate()["errors"]))

    def test_snapshot_and_yolo_coordinates(self):
        self.approved();snapshot=self.project.snapshot()
        manifest=read(snapshot/"manifest.json")
        self.assertEqual(len(manifest["images"]),3)
        row=manifest["images"][0]
        label=(snapshot/row["snapshot_label"]).read_text().split()
        self.assertEqual(list(map(float,label)),[0,.4,.5,.6,.6])
        self.assertEqual(row["image_sha256"],sha(snapshot/row["snapshot_image"]))
        self.project.data["images"][0]["boxes"]=[]
        self.assertEqual(len(read(snapshot/"manifest.json")["images"][0]["boxes"]),1)

    def test_snapshot_cannot_overwrite(self):
        self.approved();snapshot=self.project.snapshot()
        with self.assertRaises(UserError):self.project.snapshot(snapshot)

    def test_empty_labels_are_not_approved(self):
        labels=self.root/"labels";labels.mkdir()
        (labels/"image0.txt").write_text("")
        report=self.project.import_yolo(labels)
        self.assertEqual(report["negatives"],1);self.assertEqual(report["missing"],2)
        self.assertEqual(self.project.data["images"][0]["status"],"edited")
        self.assertEqual(self.project.data["images"][1]["status"],"pending")

    def test_segmentation_label_is_rejected(self):
        labels=self.root/"labels";labels.mkdir()
        (labels/"image0.txt").write_text("0 .1 .1 .2 .2 .3 .3 .4 .4")
        report=self.project.import_yolo(labels)
        self.assertEqual(len(report["errors"]),1)
        self.assertEqual(self.project.data["images"][0]["boxes"],[])

    def test_out_of_range_class_and_box_rejected(self):
        labels=self.root/"labels";labels.mkdir()
        (labels/"image0.txt").write_text("2 .5 .5 .2 .2")
        (labels/"image1.txt").write_text("0 .05 .5 .5 .2")
        self.assertEqual(len(self.project.import_yolo(labels)["errors"]),2)

    def test_coco_roundtrip_preserves_multi_objects(self):
        self.approved()
        self.project.data["images"][0]["boxes"].append({"class":1,"xyxy":[.4,.5,.6,.9]})
        self.project.export_coco(self.root/"coco.json")
        self.project.data["images"][0]["boxes"]=[]
        self.project.import_coco(self.root/"coco.json")
        self.assertEqual(len(self.project.data["images"][0]["boxes"]),2)
        self.assertEqual(self.project.data["images"][0]["status"],"edited")

    def test_undo_redo(self):
        row=self.project.data["images"][0]
        self.project.set_boxes(row,[{"class":0,"xyxy":[.1,.1,.5,.5]}])
        self.project.undo();self.assertEqual(self.project.data["images"][0]["boxes"],[])
        self.project.undo(True);self.assertEqual(len(self.project.data["images"][0]["boxes"]),1)

    def test_negative_requires_empty_boxes(self):
        self.approved()
        with self.assertRaises(UserError):self.project.approve(self.project.data["images"][0],True)

    def test_project_image_path_escape_blocked(self):
        with self.assertRaises(UserError):self.project.image_path({"path":"../../outside.png"})

    def test_persistence_reloads_full_annotations(self):
        self.approved()
        again=Project(self.project.folder)
        self.assertEqual(again.data["images"],self.project.data["images"])

class DiagnosticsTests(unittest.TestCase):
    def test_unclean_session_detection_and_bundle(self):
        with tempfile.TemporaryDirectory() as d:
            first=Diagnostics(d)
            issue=first.issue(ValueError("test failure"),"test")
            second=Diagnostics(d)
            self.assertFalse(second.previous["clean_exit"])
            second.close()
            third=Diagnostics(d)
            self.assertTrue(third.previous["clean_exit"])
            bundle=Path(d)/"support.zip";third.bundle(bundle)
            import zipfile
            with zipfile.ZipFile(bundle) as z:
                self.assertTrue(any(issue["id"] in name for name in z.namelist()))
            third.close()

    def test_running_jobs_are_marked_interrupted(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"jobs"/"abc.json"
            write(path,{"id":"abc","status":"running","started":"now"})
            Jobs(d)
            self.assertEqual(read(path)["status"],"interrupted")

if __name__=="__main__":unittest.main()

