"""Real local training/suggestion/export worker. All results are durable and inspectable."""
from pathlib import Path
import json, os, shutil, sys, time, traceback, zipfile
from . import __version__
from .core import UserError, read, write, sha, now, explain

def environment():
    from .setup_runtime import health
    return health()

def load_model(path):
    if not Path(path).is_file() or Path(path).suffix.lower() != ".pt":
        raise UserError("Select a local trained .pt checkpoint. YAML and label files are datasets, not trained weights.")
    from ultralytics import YOLO, settings
    settings.update({k: False for k in ["sync", "wandb", "mlflow", "clearml", "comet", "dvc", "raytune"] if k in settings})
    model = YOLO(str(path), task="detect")
    if model.task != "detect":
        raise UserError("This prototype supports axis-aligned object detection, not segmentation/pose/classification.")
    return model

def check_architecture(model,cfg,exporting=False):
    description=model.model.yaml
    yaml_file=Path(str(description.get("yaml_file",""))).stem.lower()
    scale=description.get("scale","")
    family=cfg.get("family","Custom checkpoint")
    size=cfg.get("model_size","")
    if family in {"YOLO11","YOLOv8"} and not exporting:
        prefix="yolo11" if family=="YOLO11" else "yolov8"
        if not yaml_file.startswith(prefix) or (scale and scale!=size):
            raise UserError("The checkpoint architecture does not match the chosen family/size. Select Custom checkpoint to use its existing architecture.")

def train(cfg):
    model = load_model(cfg["checkpoint"])
    check_architecture(model,cfg)
    data = Path(cfg["dataset"]).resolve()
    if data.name != "data.yaml" or not (data.parent / "manifest.json").exists():
        raise UserError("Select a frozen Local Vision Trainer snapshot's data.yaml, so reviewed data and lineage can be verified.")
    manifest = read(data.parent / "manifest.json")
    if manifest["validation"]["errors"]:
        raise UserError("The dataset snapshot failed validation.")
    for row in manifest["images"]:
        for key, digest in [("snapshot_image","image_sha256"),("snapshot_label","label_sha256")]:
            file=(data.parent/row[key]).resolve()
            if not file.is_relative_to(data.parent) or not file.exists() or sha(file)!=row[digest]:
                raise UserError("Snapshot contents changed or are missing: "+row[key])
    import yaml
    yaml_data = yaml.safe_load(data.read_text(encoding="utf-8"))
    yaml_names=yaml_data.get("names",{})
    yaml_names=[yaml_names[i] for i in range(len(yaml_names))] if isinstance(yaml_names,dict) else yaml_names
    if yaml_names!=manifest["classes"] or Path(yaml_data["path"]).resolve()!=data.parent:
        raise UserError("Snapshot YAML class order or root differs from its frozen manifest.")
    if not all((data.parent / "images" / split).exists() for split in ("train", "val")):
        raise UserError("Snapshot images are missing.")
    output = Path(cfg["output"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    kwargs = dict(data=str(data), epochs=int(cfg["epochs"]), imgsz=int(cfg["imgsz"]),
                  batch=int(cfg["batch"]), device=cfg["device"], workers=0, seed=int(cfg.get("seed", 42)),
                  project=str(output), name="training", exist_ok=False, plots=True, save=True,
                  fliplr=0, flipud=0, amp=False, verbose=True)
    if cfg.get("resume"):
        kwargs["resume"] = True
    model.train(**kwargs)
    run = Path(model.trainer.save_dir)
    checkpoint = run / "weights" / "best.pt"
    if not checkpoint.exists():
        checkpoint = run / "weights" / "last.pt"
    best = load_model(checkpoint)
    metrics = {"validation": {}}
    for split in ("val", "test"):
        if split == "test" and not yaml_data.get("test"):
            metrics["test"] = {"status": "not evaluated", "reason": "No test split"}
            continue
        metric = best.val(data=str(data), split=split, device=cfg["device"], imgsz=int(cfg["imgsz"]),
                          project=str(output), name="evaluation_" + split, exist_ok=False, plots=True)
        metrics["validation" if split == "val" else "test"] = {k: float(v) for k, v in metric.results_dict.items()}
    write(output / "metrics.json", metrics)
    shutil.copy2(checkpoint, output / "model.pt")
    provenance = {"version": __version__, "created": now(), "checkpoint_sha256": sha(output / "model.pt"),
                  "base_checkpoint_sha256": sha(cfg["checkpoint"]),
                  "dataset_manifest_sha256": sha(data.parent / "manifest.json"), "configuration": cfg,
                  "environment": environment(), "metrics": metrics}
    write(output / "provenance.json", provenance)
    result = {"checkpoint": str(output / "model.pt"), "best_checkpoint": str(checkpoint),
              "last_checkpoint": str(run / "weights" / "last.pt"),
              "metrics": metrics, "output": str(output)}
    if cfg["format"] in ("ONNX", "Both"):
        samples=[str(data.parent/r["snapshot_image"]) for r in manifest["images"] if r["split"] in ("val","test")][:3]
        result["export"] = export_model({**cfg, "checkpoint": str(output / "model.pt"),
                                        "output": str(output / "export"),
                                        "samples": samples,
                                        "evaluation": metrics})
    return result

def export_model(cfg):
    import numpy as np, onnx, onnxruntime as ort, torch
    import tempfile
    from PIL import Image, ImageOps
    model = load_model(cfg["checkpoint"])
    check_architecture(model,cfg,exporting=True)
    names = [model.names[i] for i in range(len(model.names))]
    size = int(cfg.get("imgsz", 512))
    output = Path(cfg["output"]).resolve()
    if output.exists() and any(output.iterdir()):
        raise UserError("Choose a new empty output folder; validated exports are immutable.")
    output.mkdir(parents=True, exist_ok=True)
    # Ultralytics writes beside its checkpoint. Never mutate the supplied source folder.
    staging=tempfile.TemporaryDirectory(prefix=".export-",dir=output)
    staged_checkpoint=Path(staging.name)/"source.pt"
    shutil.copy2(cfg["checkpoint"],staged_checkpoint)
    model=load_model(staged_checkpoint)
    exported = model.export(format="onnx", imgsz=size, batch=1, opset=12, dynamic=False,
                            simplify=False, half=False, nms=False, device="cpu")
    stem = "model"
    target = output / (stem + ".onnx")
    shutil.copy2(exported, target)
    staging.cleanup()
    graph = onnx.load(str(target))
    onnx.checker.check_model(graph)
    shape = lambda v: [d.dim_value for d in v.type.tensor_type.shape.dim]
    output_shape = shape(graph.graph.output[0])
    if len(output_shape) != 3 or output_shape[1] != 4 + len(names):
        raise UserError("This checkpoint's output decoder is not supported yet. Use a YOLO11/YOLOv8 standard detection checkpoint.")
    contract = {"schemaVersion": 1, "model": target.name, "task": "object_detection",
                "architecture": "YOLO standard detection", "classes": {str(i): n for i, n in enumerate(names)},
                "input": {"name": graph.graph.input[0].name, "shape": [1,3,size,size],
                          "dtype": "float32", "color": "RGB", "resize": "centered letterbox padding 114",
                          "normalization": "divide by 255"},
                "output": {"name": graph.graph.output[0].name, "shape": output_shape,
                           "layout": "cx,cy,w,h then class scores; no objectness"},
                "opset": 12, "precision": "float32", "dynamic": False, "embedded_nms": False,
                "postprocess": {"nms": "external, class-aware", "iou": .45, "confidence": .35}}
    # Freeze metadata first, then compute the final binary hash.
    meta = graph.metadata_props.add()
    meta.key, meta.value = "local_vision_trainer.contract", json.dumps(contract)
    onnx.save(graph, str(target))
    contract["sha256"] = sha(target)
    write(output / (stem + ".json"), contract)
    write(output / "labels.json", contract["classes"])
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    sample_paths = cfg.get("samples", [])[:3]
    arrays = [np.full((1,3,size,size), 114/255, dtype=np.float32)]
    for path in sample_paths:
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        factor = min(size/im.width, size/im.height)
        fitted = im.resize((round(im.width*factor), round(im.height*factor)))
        letterbox = Image.new("RGB", (size,size), (114,114,114))
        letterbox.paste(fitted, ((size-fitted.width)//2, (size-fitted.height)//2))
        arrays.append(np.asarray(letterbox, dtype=np.float32).transpose(2,0,1)[None]/255)
    comparisons = []
    net = model.model.cpu().float().eval()
    for array in arrays:
        actual = session.run(None, {session.get_inputs()[0].name: array})[0]
        with torch.no_grad():
            reference = net(torch.from_numpy(array))
            if isinstance(reference, (tuple, list)):
                reference = reference[0]
            reference = reference.detach().cpu().numpy()
        passed = actual.shape == reference.shape and np.isfinite(actual).all() and np.allclose(actual, reference, rtol=.002, atol=.02)
        comparisons.append({"passed": bool(passed), "max_abs_difference": float(np.max(np.abs(actual-reference)))})
    if not all(c["passed"] for c in comparisons):
        raise UserError("Checkpoint/ONNX parity failed. Inspect the worker log before using this export.")
    validation = {"version": __version__, "graph": "passed", "host": "passed", "parity": comparisons,
                  "reference_inputs": len(arrays), "accuracy": cfg.get("evaluation", "not evaluated: checkpoint-only export"),
                  "target_device": "pending", "release_approved": False}
    write(output / "validation.json", validation)
    write(output / "provenance.json", {"version": __version__, "created": now(),
          "source_checkpoint_sha256": sha(cfg["checkpoint"]), "configuration": cfg,
          "environment": environment(), "model_sha256": contract["sha256"]})
    (output / "README.txt").write_text(
        "Local Vision Trainer " + __version__ + "\nHost validation passed. Target-device checks remain pending.\n"
        "Input: RGB float32 NCHW; centered letterbox padding 114; divide by 255.\n"
        "Output: center x/y and width/height in input pixels followed by class scores.\n"
        "Apply confidence filtering and class-aware NMS outside the graph; map boxes through inverse letterbox.\n"
        "Class order, tensor names/shapes and SHA-256 are in " + stem + ".json.\n", encoding="utf-8")
    exported_pt = None
    if cfg.get("format") == "Both":
        exported_pt = output / "model.pt"
        shutil.copy2(cfg["checkpoint"], exported_pt)
    bundle = output / "integration-bundle.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in output.iterdir():
            if file.is_file() and file != bundle:
                archive.write(file, file.name)
    out = {"onnx": str(target), "contract": str(output / (stem + ".json")),
           "labels": str(output / "labels.json"), "bundle": str(bundle), "validation": validation}
    if exported_pt:
        out["checkpoint"] = str(exported_pt)
    return out

def suggest(cfg):
    model = load_model(cfg["checkpoint"])
    project = read(Path(cfg["project"]) / "project.json")
    mapping = {i: project["classes"].index(name) for i, name in model.names.items() if name in project["classes"]}
    if not mapping:
        raise UserError("No checkpoint class names match this project's classes.")
    rows = [r for r in project["images"] if r["status"] not in {"approved", "negative"}]
    proposals = {}
    for row in rows:
        result = model.predict(str(Path(cfg["project"]) / row["path"]), device=cfg["device"],
                               imgsz=int(cfg.get("imgsz",512)), conf=.2, verbose=False)[0]
        boxes = []
        for box in result.boxes:
            cls = int(box.cls)
            if cls in mapping:
                boxes.append({"class": mapping[cls], "xyxy": box.xyxyn[0].tolist(),
                              "confidence": float(box.conf), "occluded": False, "difficult": False})
        proposals[row["id"]] = boxes
        print("Proposed", row["name"], len(boxes), "boxes", flush=True)
    path = Path(cfg["jobs_folder"]) / (cfg["job_id"] + ".proposals")
    write(path, {"project": cfg["project"], "proposals": proposals})
    return {"proposals": str(path), "images": len(rows)}

def main():
    cfg = read(sys.argv[1])
    if cfg.get("parent_pid"):
        import threading
        def watch_parent():
            if os.name == "nt":
                import ctypes
                from ctypes import wintypes
                kernel=ctypes.WinDLL("kernel32",use_last_error=True)
                kernel.OpenProcess.restype=wintypes.HANDLE
                kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
                kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]
                kernel.CloseHandle.argtypes=[wintypes.HANDLE]
                handle=kernel.OpenProcess(0x00100000,False,cfg["parent_pid"])
                if handle:
                    kernel.WaitForSingleObject(handle,0xFFFFFFFF)
                    kernel.CloseHandle(handle)
                    print("Parent application ended; worker stopped to prevent an orphan GPU job.",flush=True)
                    import subprocess
                    subprocess.run(["taskkill","/PID",str(os.getpid()),"/T","/F"],capture_output=True,
                                   creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                    os._exit(3)
        threading.Thread(target=watch_parent,daemon=True).start()
    result_path = Path(cfg["jobs_folder"]) / (cfg["job_id"] + ".result")
    try:
        print("Local Vision Trainer", __version__, cfg["action"], now(), flush=True)
        if cfg["action"] == "environment":
            result = environment()
        elif cfg["action"] == "install_environment":
            from .setup_runtime import install
            result=install(cfg)
        elif cfg["action"] == "live_test":
            from .live import run_test
            result=run_test(cfg)
        elif cfg["action"] == "download_model":
            from .downloads import download
            result=download(cfg)
        elif cfg["action"] == "inspect_dataset":
            from .dataset_import import inspect_dataset
            result=inspect_dataset(cfg["dataset"])
        elif cfg["action"] == "train":
            result = train(cfg)
        elif cfg["action"] == "export":
            result = export_model(cfg)
        elif cfg["action"] == "suggest":
            result = suggest(cfg)
        else:
            raise UserError("Unknown worker action.")
        write(result_path, result)
        print(json.dumps(result, indent=2), flush=True)
    except BaseException as error:
        detail = traceback.format_exc()
        write(result_path, {"error": str(error), "suggestion": explain(error), "traceback": detail})
        print(detail, flush=True)
        sys.exit(1)

if __name__ == "__main__":
    main()

