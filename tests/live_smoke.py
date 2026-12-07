"""Real PT/ONNX local preview smoke using a synthetic video; never opens a camera."""
import os,sys
from pathlib import Path
import cv2,numpy as np
from lvt.live import run_test,Detector
from lvt.core import write
root=Path("workspace/qa/live-v020").resolve();root.mkdir(parents=True,exist_ok=True)
os.environ.update(YOLO_AUTOINSTALL="false",YOLO_OFFLINE="true",YOLO_CONFIG_DIR=str(root/"yolo"))
video=root/"blocks.avi"
out=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"MJPG"),10,(320,240))
assert out.isOpened()
for i in range(5):
    im=np.full((240,320,3),200,dtype=np.uint8)
    cv2.rectangle(im,(80+i,60),(200,170),(60,120,170),-1);out.write(im)
out.release()
report={}
for identifier,model,device in [("pt","models/yolo11n.pt","0"),("onnx",sys.argv[1],"cpu")]:
    cfg={"job_id":identifier,"jobs_folder":str(root),"model":str(Path(model).resolve()),
         "source_type":"video","source":str(video),"device":device,"confidence":.35,"max_frames":3}
    report[identifier]=run_test(cfg)
    assert report[identifier]["frames"]==3
    assert not (root/(identifier+".preview.jpg")).exists()
write(root/"result.json",report)
print("REAL PT AND ONNX VIDEO INFERENCE PASSED")

