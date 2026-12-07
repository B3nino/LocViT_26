import importlib.util, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from lvt.core import UserError, write, read
from lvt.catalog import filename, resolve, model_url
from lvt.tooltips import help_for, HELP
from lvt.setup_runtime import install_commands

NUMPY=importlib.util.find_spec("numpy") is not None
ONNX=importlib.util.find_spec("onnx") is not None
CV2=importlib.util.find_spec("cv2") is not None

class CatalogTests(unittest.TestCase):
    def test_family_size_mismatch_blocks_training(self):
        from types import SimpleNamespace
        from lvt.worker import check_architecture
        fake=SimpleNamespace(model=SimpleNamespace(yaml={"yaml_file":"yolov8n.yaml","scale":"n"}))
        with self.assertRaisesRegex(UserError,"does not match"):
            check_architecture(fake,{"family":"YOLO11","model_size":"n"},exporting=False)
    def test_supported_family_size_names_and_urls(self):
        self.assertEqual(filename("YOLO11","n"),"yolo11n.pt")
        self.assertEqual(filename("YOLOv8","x"),"yolov8x.pt")
        self.assertTrue(model_url("YOLO11","s").startswith("https://github.com/ultralytics/assets/"))
        with self.assertRaises(UserError):filename("YOLO26","n")

    def test_unavailable_model_is_not_silently_substituted(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/"yolo11n.pt").write_bytes(b"local")
            self.assertIsNotNone(resolve(d,"YOLO11","n"))
            self.assertIsNone(resolve(d,"YOLO11","s"))

    def test_specific_button_help(self):
        for label in ("Start camera","Freeze YOLO dataset","Export ONNX","Check environment"):
            self.assertEqual(help_for(label),HELP[label])
        self.assertEqual(help_for("Test image…"),HELP["Test image"])
        self.assertIn("select",help_for("Browse…").lower())

    def test_installer_commands_are_scoped_and_have_known_channels(self):
        commands,python=install_commands("C:/Python312/python.exe","C:/App/workspace/training-env","CPU","C:/App")
        self.assertEqual(commands[0][1:3],["-m","venv"])
        self.assertIn("https://download.pytorch.org/whl/cpu",commands[2])
        self.assertTrue(all(isinstance(command,list) for command in commands))
        with self.assertRaises(UserError):install_commands("python","env","untrusted-channel","app")

@unittest.skipUnless(NUMPY,"Requires training environment NumPy")
class DecoderTests(unittest.TestCase):
    def test_detection_limit_keeps_highest_score_across_classes(self):
        import numpy as np
        from lvt.live import nms
        boxes=np.array([[0,0,10,10],[20,20,30,30]],dtype=np.float32)
        keep=nms(boxes,np.array([.2,.9]),np.array([0,1]),limit=1)
        self.assertEqual(keep,[1])
    def fixture(self):
        import numpy as np
        raw=np.zeros((1,6,3),dtype=np.float32)
        raw[0,:4,:]=np.array([[256,256,256,128]]*3).T
        raw[0,4,:]=[.9,.8,.1];raw[0,5,:]=[.1,.1,.7]
        return raw

    def test_original_coordinates_and_class_aware_nms(self):
        from lvt.live import decode
        rows=decode(self.fixture(),["block","plate"],(2.56,2.56,0,128),(100,200,3),.5,.45)
        self.assertEqual(len(rows),2)
        self.assertEqual({r["label"] for r in rows},{"block","plate"})
        for actual,expected in zip(rows[0]["xyxy"],[50,25,150,75]):
            self.assertAlmostEqual(actual,expected,places=4)

    def test_class_filter_and_bnc_layout(self):
        from lvt.live import decode
        rows=decode(self.fixture().transpose(0,2,1),["block","plate"],(2.56,2.56,0,128),(100,200,3),.5,.45,["plate"])
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]["label"],"plate")

    def test_invalid_layout_rejected(self):
        import numpy as np
        from lvt.live import decode
        with self.assertRaises(UserError):decode(np.zeros((1,6)),["block"],(1,1,0,0),(100,100,3))
        with self.assertRaises(UserError):decode(self.fixture(),["one"],(1,1,0,0),(100,100,3))

    def test_nonfinite_predictions_are_ignored(self):
        from lvt.live import decode
        raw=self.fixture();raw[0,0,0]=float("nan")
        rows=decode(raw,["block","plate"],(2.56,2.56,0,128),(100,200,3),.5)
        self.assertTrue(all(0<=r["xyxy"][0]<=200 for r in rows))

    @unittest.skipUnless(CV2,"Requires OpenCV in training environment")
    def test_letterbox_padding_is_inverted(self):
        import numpy as np
        from lvt.live import letterbox
        tensor,transform=letterbox(np.zeros((100,200,3),dtype=np.uint8),512,512)
        self.assertEqual(tensor.shape,(1,3,512,512))
        self.assertEqual(transform,(2.56,2.56,0,128))
        self.assertAlmostEqual(float(tensor[0,0,0,0]),114/255,places=5)

@unittest.skipUnless(NUMPY and ONNX and CV2,"Requires ONNX/OpenCV training environment")
class LivePipelineTests(unittest.TestCase):
    def test_stop_requested_before_load_never_opens_capture(self):
        from lvt.live import run_test
        (self.root/"early.stop").write_text("stop")
        with patch("cv2.VideoCapture",side_effect=AssertionError("Camera must not open")):
            result=run_test({"job_id":"early","jobs_folder":str(self.root),"model":"missing.pt","source_type":"camera","source":"0"})
        self.assertEqual(result["frames"],0)
    def setUp(self):
        import numpy as np, onnx
        from onnx import helper,TensorProto,numpy_helper
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        raw=np.zeros((1,6,1),dtype=np.float32);raw[0,:,0]=[256,256,200,160,.95,.1]
        node=helper.make_node("Constant",[],["output0"],value=numpy_helper.from_array(raw))
        graph=helper.make_graph([node],"test",[helper.make_tensor_value_info("images",TensorProto.FLOAT,[1,3,512,512])],
                                [helper.make_tensor_value_info("output0",TensorProto.FLOAT,[1,6,1])])
        model=helper.make_model(graph,opset_imports=[helper.make_opsetid("",12)],ir_version=9)
        contract={"classes":{"0":"block","1":"plate"},"input":{"shape":[1,3,512,512],"color":"RGB",
                  "normalization":"divide by 255","resize":"centered letterbox padding 114"},"embedded_nms":False}
        prop=model.metadata_props.add();prop.key="local_vision_trainer.contract";prop.value=json.dumps(contract)
        self.model=self.root/"model.onnx";onnx.save(model,self.model)

    def tearDown(self):self.temp.cleanup()

    def test_onnx_still_image_draws_boxes(self):
        import numpy as np,cv2
        from lvt.live import run_test
        source=self.root/"frame.png";cv2.imwrite(str(source),np.full((240,320,3),200,dtype=np.uint8))
        result=run_test({"job_id":"image","jobs_folder":str(self.root),"model":str(self.model),
                         "source_type":"image","source":str(source),"confidence":.5})
        self.assertEqual(result["frames"],1)
        report=read(self.root/"image.preview.json")
        self.assertEqual(report["detections"][0]["label"],"block")
        rendered=cv2.imread(str(self.root/"image.preview.jpg"))
        self.assertTrue((rendered[:,:,0]!=rendered[:,:,1]).any())

    def test_video_uses_inference_and_cleans_preview(self):
        import numpy as np,cv2
        from lvt.live import run_test
        video=self.root/"test.avi"
        writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"MJPG"),10,(320,240))
        self.assertTrue(writer.isOpened())
        for i in range(5):writer.write(np.full((240,320,3),150+i,dtype=np.uint8))
        writer.release()
        result=run_test({"job_id":"video","jobs_folder":str(self.root),"model":str(self.model),
                         "source_type":"video","source":str(video),"confidence":.5,"max_frames":3})
        self.assertEqual(result["frames"],3)
        self.assertFalse((self.root/"video.preview.jpg").exists())
        self.assertEqual(len(read(self.root/"video.preview.json")["detections"]),1)

    def test_contract_checksum_mismatch_blocks_inference(self):
        from lvt.live import Detector
        contract={"sha256":"wrong","classes":{"0":"block"}}
        write(self.root/"model.json",contract)
        with self.assertRaisesRegex(UserError,"checksum"):Detector(self.model)

@unittest.skipUnless(importlib.util.find_spec("torch"),"Requires training environment")
class RuntimeGateTests(unittest.TestCase):
    def test_missing_library_prevents_ready_state(self):
        import importlib
        from lvt.setup_runtime import health
        original=importlib.import_module
        def importing(name,*args,**kwargs):
            if name=="onnx":raise ImportError("simulated missing ONNX")
            return original(name,*args,**kwargs)
        with patch("lvt.setup_runtime.importlib.import_module",side_effect=importing):
            result=health()
        self.assertFalse(result["ready"])
        self.assertFalse(result["packages"]["onnx"])
        self.assertIn("simulated missing",result["errors"]["onnx"])

    def test_32_bit_training_environment_is_blocked(self):
        from lvt.setup_runtime import health
        with patch("lvt.setup_runtime.struct.calcsize",return_value=4):
            result=health()
        self.assertFalse(result["ready"])
        self.assertIn("64-bit",result["errors"]["python"])

if __name__=="__main__":unittest.main()

