"""Read YOLO detection YAML without importing mutable annotations into an active UI."""
from pathlib import Path
import math
from .core import IMAGE_EXTS, UserError, sha

def inspect_dataset(path):
    import yaml
    path=Path(path).resolve()
    data=yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data,dict) or "names" not in data:
        raise UserError("Dataset YAML must define names and image split paths.")
    names=data["names"]
    if isinstance(names,dict):
        if set(names)!=set(range(len(names))):
            raise UserError("Dataset class indices must be contiguous from zero.")
        names=[names[i] for i in range(len(names))]
    if not isinstance(names,list) or not names or any(not isinstance(n,str) for n in names) or len(names)!=len(set(names)):
        raise UserError("Dataset names must be a unique ordered class list.")
    base=Path(data.get("path",path.parent))
    if not base.is_absolute():base=(path.parent/base).resolve()
    entries=[];issues=[];seen={}
    for split in ("train","val","test"):
        locations=data.get(split,[])
        if isinstance(locations,str):locations=[locations]
        for location in locations:
            file=Path(location)
            if not file.is_absolute():file=base/file
            if file.is_dir():
                sources=sorted(p for p in file.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
            elif file.is_file() and file.suffix.lower()==".txt":
                sources=[]
                for line in file.read_text(encoding="utf-8-sig").splitlines():
                    if not line.strip():continue
                    item=Path(line.strip())
                    if not item.is_absolute():item=(file.parent/item).resolve()
                    sources.append(item)
            else:
                raise UserError("Image split path not found: "+str(file))
            for image in sources:
                if not image.is_file():raise UserError("Image not found: "+str(image))
                digest=sha(image)
                if digest in seen and seen[digest]!=split:
                    raise UserError("An identical source image crosses dataset splits: "+str(image))
                seen[digest]=split
                parts=list(image.parts)
                if "images" not in parts:raise UserError("YOLO YAML import expects images/ and parallel labels/ folders.")
                parts[len(parts)-1-parts[::-1].index("images")]="labels"
                label=Path(*parts).with_suffix(".txt")
                boxes=None
                if label.exists():
                    boxes=[]
                    for line in label.read_text(encoding="utf-8-sig").splitlines():
                        if not line.strip():continue
                        fields=line.split()
                        if len(fields)!=5:raise UserError("Only five-column detection labels are supported: "+str(label))
                        c,x,y,w,h=map(float,fields)
                        coords=[x-w/2,y-h/2,x+w/2,y+h/2]
                        if not math.isfinite(c) or c!=int(c) or not 0<=c<len(names) or w<=0 or h<=0 or not all(math.isfinite(v) and -1e-6<=v<=1+1e-6 for v in coords):
                            raise UserError("Invalid class/box in "+str(label))
                        boxes.append({"class":int(c),"xyxy":[max(0,min(1,v)) for v in coords],
                                      "occluded":False,"difficult":False})
                else:issues.append("Missing label: "+str(label))
                entries.append({"source":str(image.resolve()),"split":split,"boxes":boxes})
    if not entries:raise UserError("Dataset YAML contains no supported images.")
    return {"names":names,"entries":entries,"warnings":issues,"source_yaml":str(path)}

