import importlib.util, tempfile, unittest
from pathlib import Path
from PIL import Image
from lvt.dataset_import import inspect_dataset
from lvt.core import UserError
from lvt.locking import acquire

@unittest.skipUnless(importlib.util.find_spec("yaml"),"Requires PyYAML in training environment")
class DatasetImportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        for split in ("train","val"):
            (self.root/"images"/split).mkdir(parents=True)
            (self.root/"labels"/split).mkdir(parents=True)
            Image.new("RGB",(100,80),(50 if split=="train" else 100,20,30)).save(self.root/"images"/split/"sample.png")
            (self.root/"labels"/split/"sample.txt").write_text("0 .5 .5 .4 .3")
        self.yaml=self.root/"data.yaml"
        self.yaml.write_text("path: '"+str(self.root)+"'\ntrain: images/train\nval: images/val\nnames: [block]\n")

    def tearDown(self):self.temp.cleanup()

    def test_read_yaml_names_and_detection_splits(self):
        result=inspect_dataset(self.yaml)
        self.assertEqual(result["names"],["block"])
        self.assertEqual([e["split"] for e in result["entries"]],["train","val"])
        self.assertEqual(len(result["entries"][0]["boxes"]),1)

    def test_missing_label_stays_missing(self):
        (self.root/"labels"/"val"/"sample.txt").unlink()
        result=inspect_dataset(self.yaml)
        self.assertIsNone(result["entries"][1]["boxes"])
        self.assertTrue(result["warnings"])

    def test_identical_photo_crossing_splits_blocked(self):
        import shutil
        shutil.copy2(self.root/"images"/"train"/"sample.png",self.root/"images"/"val"/"sample.png")
        with self.assertRaisesRegex(UserError,"crosses"):inspect_dataset(self.yaml)

    def test_segmentation_cannot_be_silently_imported(self):
        (self.root/"labels"/"train"/"sample.txt").write_text("0 .1 .1 .2 .2 .4 .4")
        with self.assertRaisesRegex(UserError,"five-column"):inspect_dataset(self.yaml)

class LockTests(unittest.TestCase):
    def test_single_workspace_instance(self):
        with tempfile.TemporaryDirectory() as d:
            handle=acquire(d)
            try:
                with self.assertRaises(UserError):acquire(d)
            finally:handle.close()
            again=acquire(d);again.close()

