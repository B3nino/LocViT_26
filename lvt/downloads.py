"""Explicitly requested, allowlisted official weight download."""
from pathlib import Path
import os, urllib.request, uuid
from .catalog import filename, model_url
from .core import UserError, sha, write, now

def download(cfg):
    name=filename(cfg["family"],cfg["size"])
    folder=Path(cfg["models"]).resolve()
    expected=Path(__file__).resolve().parents[1]/"models"
    if folder!=expected:raise UserError("Weights must be downloaded to this app's model folder.")
    folder.mkdir(exist_ok=True)
    target=folder/name
    if target.exists():
        return {"checkpoint":str(target),"sha256":sha(target),"cached":True}
    staging=folder/(".download-"+uuid.uuid4().hex[:8])
    staging.mkdir()
    staged=staging/name
    try:
        request=urllib.request.Request(model_url(cfg["family"],cfg["size"]),headers={"User-Agent":"LocalVisionTrainer"})
        total=0
        with urllib.request.urlopen(request,timeout=45) as response,staged.open("wb") as stream:
            while True:
                block=response.read(1024*1024)
                if not block:break
                total+=len(block)
                if total>400*1024*1024:raise UserError("Weight download exceeded the expected 400 MiB limit.")
                stream.write(block)
                print(f"Downloaded {total/1048576:.1f} MiB",flush=True)
        from .worker import load_model
        model=load_model(staged)
        yaml=model.model.yaml
        expected_family="yolo11" if cfg["family"]=="YOLO11" else "yolov8"
        if expected_family not in str(yaml.get("yaml_file","")).lower():
            raise UserError("Downloaded checkpoint architecture differs from the selected family.")
        os.replace(staged,target)
        provenance={"checkpoint":str(target),"sha256":sha(target),"source":model_url(cfg["family"],cfg["size"]),"created":now(),"upstream_license":"Ultralytics"}
        write(folder/(name+".provenance.json"),provenance)
        return provenance
    finally:
        staged.unlink(missing_ok=True)
        staging.rmdir()

