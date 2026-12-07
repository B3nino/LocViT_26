"""Real GPU smoke: synthetic detection project -> training -> held-out metrics -> ONNX."""
import os, random, sys
from pathlib import Path
from PIL import Image, ImageDraw
from lvt.core import Project, write
from lvt.worker import train
os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true",
                  YOLO_CONFIG_DIR=str(Path("workspace/qa/yolo").resolve()),
                  MPLCONFIGDIR=str(Path("workspace/qa/matplotlib").resolve()))
root=Path("workspace/qa").resolve()
root.mkdir(parents=True,exist_ok=True)
project=Project.create(root/"synthetic-project","Synthetic shapes",["block"])
source=root/"source";source.mkdir()
random.seed(42)
for i in range(20):
    im=Image.new("RGB",(160,120),(45+i*3,55,60))
    x=random.randint(15,65);y=random.randint(15,55)
    ImageDraw.Draw(im).rectangle((x,y,x+45,y+35),fill=(220,150,60))
    path=source/f"shape{i:02d}.png";im.save(path)
    project.import_images([path])
    row=project.data["images"][-1]
    row.update(group=f"synthetic-{i}",split="train" if i<12 else "val" if i<16 else "test",
               status="approved",boxes=[{"class":0,"xyxy":[x/160,y/120,(x+45)/160,(y+35)/120]}])
project.save()
snapshot=project.snapshot()
cfg={"checkpoint":sys.argv[1],"dataset":str(snapshot/"data.yaml"),"output":str(root/"gpu-run"),
     "epochs":"1","batch":"4","imgsz":"320","device":"0","format":"Both"}
result=train(cfg)
write(root/"gpu-smoke-result.json",result)
print("SMOKE COMPLETED",result["checkpoint"],result["export"]["onnx"])

