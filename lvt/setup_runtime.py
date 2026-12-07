"""Dependency health reporting and isolated, explicitly requested package installation."""
import importlib, importlib.metadata, os, platform, struct, subprocess, sys
import re
from pathlib import Path
from .core import UserError, now

REQUIRED = {"PIL": "Pillow", "yaml": "PyYAML", "numpy": "numpy", "torch": "torch",
            "torchvision":"torchvision", "ultralytics": "ultralytics", "onnx": "onnx", "onnxruntime": "onnxruntime", "cv2": "opencv-python"}
CHANNELS = {"CPU": "https://download.pytorch.org/whl/cpu",
            "NVIDIA CUDA 12.8": "https://download.pytorch.org/whl/cu128"}
VERSION_RANGES={"PIL":((10,0),(13,0)),"yaml":((6,0),(7,0)),"numpy":((1,26),(3,0)),
                "torch":((2,5),(3,0)),"torchvision":((0,20),(1,0)),"ultralytics":((8,3),(9,0)),
                "onnx":((1,17),(2,0)),"onnxruntime":((1,20),(2,0)),"cv2":((4,10),(5,0))}

def health():
    result = {"python": sys.version, "executable": sys.executable, "bits": struct.calcsize("P")*8,
              "platform": platform.platform(), "checked": now(), "packages": {}, "errors": {},
              "versions": {}, "cuda_available": False, "gpu_ready": False, "gpu": None}
    for module, package in REQUIRED.items():
        try:
            loaded = importlib.import_module(module)
            result["packages"][module] = True
            result["versions"][module] = str(getattr(loaded, "__version__", "installed"))
            numbers=re.findall(r"\d+",result["versions"][module])
            low,high=VERSION_RANGES[module]
            if len(numbers)<2 or not low<=tuple(map(int,numbers[:2]))<high:
                result["errors"][module]="Version "+result["versions"][module]+" is outside supported range "+str(low)+" <= version < "+str(high)+"."
        except Exception as error:
            result["packages"][module] = False
            result["errors"][module] = f"{type(error).__name__}: {error}"
    if result["bits"] != 64:
        result["errors"]["python"] = "A 64-bit Python runtime is required."
    if not (3,10) <= sys.version_info[:2] < (3,14):
        result["errors"]["python_version"] = "Use Python 3.12 (64-bit); this prototype checks 3.10–3.13."
    if result["packages"]["torch"]:
        torch = sys.modules["torch"]
        try:
            result["torch"] = str(torch.__version__)
            # Probe CPU tensor operations, rather than trusting an import.
            result["cpu_tensor_check"] = bool(torch.ones(2).sum().item() == 2)
            result["cuda_available"] = torch.cuda.is_available()
            if result["cuda_available"]:
                result["gpu"] = torch.cuda.get_device_name(0)
                value = torch.ones(2, device="cuda").sum().item()
                torch.cuda.synchronize()
                result["gpu_ready"] = value == 2
        except Exception as error:
            result["gpu_warning"] = str(error) + "; CPU remains available if its checks passed."
    result["ready"] = not result["errors"] and result.get("cpu_tensor_check", False)
    return result

def install_commands(base_python, destination, channel, app_root):
    if channel not in CHANNELS:
        raise UserError("Choose a supported CPU/CUDA package channel.")
    target = Path(destination).resolve()
    python = target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return [
        [str(base_python), "-m", "venv", str(target)],
        [str(python), "-m", "pip", "install", "--upgrade", "pip"],
        [str(python), "-m", "pip", "install", "torch>=2.5,<3", "torchvision>=0.20,<1",
         "--index-url", CHANNELS[channel]],
        [str(python), "-m", "pip", "install", "-r", str(Path(app_root)/"requirements-training.txt")],
    ], python

def install(cfg):
    target = Path(cfg["environment"]).resolve()
    app_root = Path(__file__).resolve().parents[1]
    if target != (Path(cfg["home"])/"training-env").resolve():
        raise UserError("Installation must use this workspace's dedicated training-env folder.")
    commands, python = install_commands(cfg["base_python"], target, cfg["channel"], app_root)
    marker = target / ".local-vision-trainer-env"
    if target.exists() and any(target.iterdir()) and not marker.exists():
        raise UserError("The proposed environment contains unrelated files. Choose a fresh app workspace.")
    target.mkdir(parents=True, exist_ok=True)
    marker.write_text("Managed Local Vision Trainer environment", encoding="utf-8")
    for index, command in enumerate(commands, 1):
        print(f"Setup step {index}/{len(commands)}: {subprocess.list2cmdline(command)}", flush=True)
        try:
            subprocess.run(command, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.CalledProcessError as error:
            if index==1:
                raise UserError("Python could not create a pip-enabled environment. Select the full python.org 64-bit Python 3.12 installation, then retry. The original environment was not modified.") from error
            raise UserError("Package installation failed at setup step "+str(index)+". Review the pip log for network, Python-version or wheel compatibility details; then retry the isolated environment repair.") from error
    return {"interpreter": str(python), "environment": str(target), "channel": cfg["channel"],
            "message": "Installation completed. Recheck requirements before unlocking the workspace."}

