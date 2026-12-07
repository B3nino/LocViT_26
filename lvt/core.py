"""Portable project storage, reviewed detection data, and diagnostic records."""
from __future__ import annotations
import copy, hashlib, json, os, platform, shutil, sys, time, traceback, uuid, zipfile
from datetime import datetime, timezone
from pathlib import Path
from . import __version__

SCHEMA = 1
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
COLORS = ["#2c70aa", "#ad5635", "#568145", "#835ca2", "#a08020", "#397c83"]

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else copy.deepcopy(default)

def retry_file_operation(operation, *args, **kwargs):
    """Allow short Windows sharing locks to clear while retaining real failures."""
    for attempt in range(8):
        try:
            return operation(*args, **kwargs)
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(min(.01 * 2 ** attempt, .08))

def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + "." + uuid.uuid4().hex[:8] + ".tmp")
    try:
        staged.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        retry_file_operation(os.replace, staged, path)
    finally:
        retry_file_operation(staged.unlink, missing_ok=True)

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

class UserError(Exception):
    pass

def explain(error):
    text = str(error).lower()
    if "capture group crosses splits" in text:
        return "Open Dataset, choose Random photos, and use Auto-fix split conflicts to assign percentages and generate group names. Keep capture groups is available for splitting by original sessions."
    if "out of memory" in text:
        return "GPU memory exhausted. Lower the batch size or image size; close other GPU tasks."
    if "no module named" in text:
        return "The selected Python environment is missing a package. Check Setup and the worker log."
    if "cuda" in text:
        return "CUDA is unavailable or the selected device failed. Run the environment check or select CPU."
    if "permission" in text or "access is denied" in text:
        if ".preview." in text or ".controls" in text:
            return "A preview file stayed locked after retries. Stop the test, close other trainer windows, then retry. Inspect the job log if the lock persists."
        return "The destination is not writable. Choose a writable project/output folder."
    if "no space" in text or "disk full" in text:
        return "The output drive is full. Free space and retry using the retained checkpoint."
    return "Review the details and log. No active model is replaced by a failed job."

class Diagnostics:
    def __init__(self, home):
        self.home = Path(home)
        self.folder = self.home / "diagnostics"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.session_file = self.folder / "session.json"
        self.previous = read(self.session_file, {})
        self.session = {"id": uuid.uuid4().hex, "version": __version__, "started": now(),
                        "clean_exit": False, "pid": os.getpid()}
        write(self.session_file, self.session)

    def issue(self, error, context="", detail=None):
        issue_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        data = {"id": issue_id, "time": now(), "version": __version__, "context": context,
                "error": str(error), "suggestion": explain(error),
                "traceback": detail or "".join(traceback.format_exception(error)),
                "python": sys.version, "platform": platform.platform()}
        write(self.folder / (issue_id + ".json"), data)
        return data

    def close(self):
        self.session["clean_exit"] = True
        self.session["ended"] = now()
        write(self.session_file, self.session)

    def bundle(self, destination, jobs_folder=None):
        with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as z:
            for p in self.folder.glob("*.json"):
                z.write(p, "diagnostics/" + p.name)
            if jobs_folder and Path(jobs_folder).exists():
                for p in Path(jobs_folder).glob("*"):
                    if p.suffix in {".json", ".log"}:
                        z.write(p, "jobs/" + p.name)

class Project:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.file = self.folder / "project.json"
        self.data = read(self.file)
        if not isinstance(self.data, dict) or self.data.get("schema") != SCHEMA:
            raise UserError("This folder is not a supported Local Vision Trainer project.")
        self.undo_stack, self.redo_stack = [], []

    @classmethod
    def create(cls, folder, name, classes):
        folder = Path(folder).resolve()
        labels = [c.strip() for c in classes if c.strip()]
        if not name.strip() or not labels or len(labels) != len(set(labels)):
            raise UserError("Enter a project name and unique, nonempty class names.")
        if (folder / "project.json").exists():
            raise UserError("A project already exists here. Use Open project.")
        folder.mkdir(parents=True, exist_ok=True)
        write(folder / "project.json", {"schema": SCHEMA, "version": __version__,
              "name": name.strip(), "created": now(), "updated": now(),
              "classes": labels, "images": [], "history": [], "snapshots": []})
        return cls(folder)

    def save(self, event=""):
        self.data["updated"] = now()
        if event:
            self.data["history"].append({"time": now(), "event": event})
        write(self.file, self.data)

    def checkpoint(self):
        self.undo_stack.append(copy.deepcopy(self.data))
        self.undo_stack = self.undo_stack[-60:]
        self.redo_stack.clear()

    def undo(self, redo=False):
        src, dst = (self.redo_stack, self.undo_stack) if redo else (self.undo_stack, self.redo_stack)
        if not src:
            return
        before = {r["id"]: (r.get("bg_erased", False), r.get("mask_path"), r.get("bg_fill")) for r in self.data.get("images", [])}
        dst.append(copy.deepcopy(self.data))
        self.data = src.pop()
        for r in self.data.get("images", []):
            state = (r.get("bg_erased", False), r.get("mask_path"), r.get("bg_fill"))
            if before.get(r["id"]) != state:
                try:
                    self.sync_image_background(r)
                except Exception:
                    pass
        self.save("Redo" if redo else "Undo")

    def clean_source_image(self, row):
        from PIL import Image, ImageOps
        orig_rel = row.get("original")
        if orig_rel:
            orig_path = (self.folder / orig_rel).resolve()
            if orig_path.is_relative_to(self.folder) and orig_path.is_file():
                with Image.open(orig_path) as raw:
                    return ImageOps.exif_transpose(raw).convert("RGB")
        # Legacy fallback: preserve current image as untouched original before first modification
        img_path = self.image_path(row)
        backup = self.folder / "originals" / (row["sha256"] + ".png")
        backup.parent.mkdir(exist_ok=True)
        if not backup.exists():
            shutil.copy2(img_path, backup)
        row["original"] = str(backup.relative_to(self.folder))
        with Image.open(backup) as raw:
            return raw.convert("RGB")

    def load_image_mask(self, row):
        from PIL import Image
        rel = row.get("mask_path")
        if not rel:
            return None
        path = (self.folder / rel).resolve()
        if path.is_relative_to(self.folder) and path.is_file():
            with Image.open(path) as raw:
                return raw.convert("L")
        return None

    def sync_image_background(self, row):
        from .cutout import apply_background_erase
        clean = self.clean_source_image(row)
        dest = self.image_path(row)
        if row.get("bg_erased"):
            mask = self.load_image_mask(row)
            if mask is not None:
                rendered = apply_background_erase(clean, mask, fill_mode=row.get("bg_fill", "gray"))
                rendered.save(dest)
                return
        clean.save(dest)

    def apply_cutout_background(self, row, new_mask, fill_mode="gray", boxes=None, merge_existing=True):
        from .cutout import combine_masks, apply_background_erase
        self.checkpoint()
        clean = self.clean_source_image(row)
        masks = []
        if merge_existing and row.get("bg_erased"):
            existing = self.load_image_mask(row)
            if existing is not None:
                masks.append(existing)
        masks.append(new_mask)
        union_mask = combine_masks(masks, clean.size)
        mask_dir = self.folder / "masks"
        mask_dir.mkdir(exist_ok=True)
        mask_file = mask_dir / (row["id"] + "-" + uuid.uuid4().hex[:8] + ".png")
        union_mask.save(mask_file)
        rendered = apply_background_erase(clean, union_mask, fill_mode=fill_mode)
        rendered.save(self.image_path(row))
        row["bg_erased"] = True
        row["bg_fill"] = fill_mode
        row["mask_path"] = "masks/" + mask_file.name
        if boxes is not None:
            row["boxes"] = copy.deepcopy(boxes)
            row["status"] = "edited"
        self.save("Erased background for " + row["name"])

    def restore_original_background(self, row):
        if not row.get("bg_erased"):
            return
        self.checkpoint()
        clean = self.clean_source_image(row)
        clean.save(self.image_path(row))
        row["bg_erased"] = False
        row.pop("mask_path", None)
        self.save("Restored original background for " + row["name"])

    def image_path(self, row):
        path = (self.folder / row["path"]).resolve()
        if not path.is_relative_to(self.folder):
            raise UserError("Image path escapes the project folder.")
        return path

    def import_images(self, paths):
        from PIL import Image, ImageOps
        known = {r["sha256"]: r for r in self.data["images"]}
        report = {"added": 0, "duplicates": 0, "errors": []}
        for source in map(Path, paths):
            if source.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                digest = sha(source)
                if digest in known:
                    row = known[digest]
                    if str(source.resolve()) not in row["aliases"]:
                        row["aliases"].append(str(source.resolve()))
                    report["duplicates"] += 1
                    continue
                with Image.open(source) as raw:
                    image = ImageOps.exif_transpose(raw).convert("RGB")
                    w, h = image.size
                    dest = self.folder / "images" / (digest + ".png")
                    dest.parent.mkdir(exist_ok=True)
                    image.save(dest)
                row = {"id": digest[:20], "sha256": digest, "name": source.name,
                       "path": "images/" + dest.name, "width": w, "height": h,
                       "aliases": [str(source.resolve())], "group": "ungrouped",
                       "split": "train", "status": "pending", "boxes": [], "note": ""}
                original = self.folder / "originals" / (digest + source.suffix.lower())
                original.parent.mkdir(exist_ok=True)
                shutil.copy2(source, original)
                row["original"] = str(original.relative_to(self.folder))
                self.data["images"].append(row)
                known[digest] = row
                report["added"] += 1
            except Exception as e:
                report["errors"].append(source.name + ": " + str(e))
        self.save("Imported images: " + json.dumps(report))
        return report

    def set_boxes(self, row, boxes, status="edited"):
        self.checkpoint()
        row["boxes"] = copy.deepcopy(boxes)
        row["status"] = status
        self.save("Edited " + row["name"])

    def approve(self, row, negative=False):
        if not row["boxes"] and not negative:
            raise UserError("This image has no boxes. Use Mark negative if no target is visible.")
        if negative and row["boxes"]:
            raise UserError("Remove boxes before marking an image negative.")
        self.checkpoint()
        row["status"] = "negative" if negative else "approved"
        self.save("Reviewed " + row["name"])

    def validate(self, require_splits=True):
        errors, warnings, counts = [], [], {}
        groups, pixels = {}, {}
        for row in self.data["images"]:
            if row["status"] not in {"approved", "negative"}:
                warnings.append(row["name"] + ": not reviewed; excluded from snapshots")
                continue
            counts[row["split"]] = counts.get(row["split"], 0) + 1
            if not self.image_path(row).is_file():
                errors.append(row["name"] + ": missing image")
            if row["group"] == "ungrouped" or not row["group"].strip():
                errors.append(row["name"] + ": assign a capture group before snapshotting")
            group = row["group"].strip()
            groups.setdefault(group, set()).add(row["split"])
            digest = sha(self.image_path(row)) if self.image_path(row).exists() else row["sha256"]
            pixels.setdefault(digest, set()).add(row["split"])
            if row["split"] not in {"train", "val", "test"}:
                errors.append(row["name"] + ": invalid split")
            for b in row["boxes"]:
                if not isinstance(b.get("class"), int) or not 0 <= b["class"] < len(self.data["classes"]):
                    errors.append(row["name"] + ": invalid class index")
                coords = b.get("xyxy", [])
                if len(coords) != 4 or not all(isinstance(v, (float, int)) and 0 <= v <= 1 for v in coords):
                    errors.append(row["name"] + ": invalid normalized coordinates")
                elif not (coords[0] < coords[2] and coords[1] < coords[3]):
                    errors.append(row["name"] + ": empty or reversed box")
        for group, splits in groups.items():
            if len(splits) > 1:
                errors.append("Capture group crosses splits: " + group)
        if any(len(s) > 1 for s in pixels.values()):
            errors.append("Identical normalized images cross dataset splits.")
        if not counts:
            errors.append("No reviewed images.")
        if require_splits and (not counts.get("train") or not counts.get("val")):
            errors.append("At least one reviewed training and validation image is required.")
        if not counts.get("test"):
            warnings.append("No held-out test images; final test accuracy will not be evaluated.")
        return {"errors": errors, "warnings": warnings, "counts": counts}

    def set_finished(self, row, finished):
        if finished:
            self.approve(row)
            return
        self.checkpoint()
        row["status"] = "edited" if row["boxes"] else "pending"
        self.save("Reopened labels for " + row["name"])

    def snapshot(self, destination=None):
        report = self.validate()
        if report["errors"]:
            raise UserError("\n".join(report["errors"][:20]))
        if destination is None:
            destination = self.folder / "snapshots" / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6])
        dest = Path(destination).resolve()
        if dest.exists() and any(dest.iterdir()):
            raise UserError("Choose an empty destination for an immutable dataset snapshot.")
        dest.mkdir(parents=True, exist_ok=True)
        records = []
        for split in ("train", "val", "test"):
            (dest / "images" / split).mkdir(parents=True, exist_ok=True)
            (dest / "labels" / split).mkdir(parents=True, exist_ok=True)
        for row in self.data["images"]:
            if row["status"] not in {"approved", "negative"}:
                continue
            name = row["id"]
            shutil.copy2(self.image_path(row), dest / "images" / row["split"] / (name + ".png"))
            lines = []
            for box in row["boxes"]:
                l, t, r, b = box["xyxy"]
                lines.append(f'{box["class"]} {(l+r)/2:.8f} {(t+b)/2:.8f} {r-l:.8f} {b-t:.8f}')
            (dest / "labels" / row["split"] / (name + ".txt")).write_text("\n".join(lines), encoding="utf-8")
            record=copy.deepcopy(row)
            record["snapshot_image"]="images/"+row["split"]+"/"+name+".png"
            record["snapshot_label"]="labels/"+row["split"]+"/"+name+".txt"
            record["image_sha256"]=sha(dest/record["snapshot_image"])
            record["label_sha256"]=sha(dest/record["snapshot_label"])
            records.append(record)
        yaml = 'path: ' + json.dumps(str(dest)) + '\ntrain: images/train\nval: images/val\n'
        if report["counts"].get("test"):
            yaml += 'test: images/test\n'
        yaml += "names:\n" + "".join(f"  {i}: {json.dumps(c)}\n" for i, c in enumerate(self.data["classes"]))
        (dest / "data.yaml").write_text(yaml, encoding="utf-8")
        manifest = {"schema": SCHEMA, "version": __version__, "created": now(),
                    "classes": self.data["classes"], "images": records, "validation": report}
        manifest["split_strategy"] = {"mode": self.data.get("split_mode", "groups"),
                                      "seed": self.data.get("split_seed"),
                                      "ratios": self.data.get("split_ratios")}
        write(dest / "manifest.json", manifest)
        self.data["snapshots"].append({"path": str(dest), "created": now(), "manifest_sha256": sha(dest / "manifest.json")})
        self.save("Frozen dataset snapshot")
        return dest

    def import_yolo(self, folder):
        """Strict five-column detection labels; return problems for user review."""
        folder = Path(folder)
        report = {"labeled": 0, "missing": 0, "errors": [], "negatives": 0}
        label_index = {}
        for label in folder.rglob("*.txt"):
            label_index.setdefault(label.stem, []).append(label)
        self.checkpoint()
        for row in self.data["images"]:
            matches = label_index.get(Path(row["name"]).stem, [])
            if not matches:
                report["missing"] += 1
                continue
            # Prefer split-aware labels when filenames repeat.
            preferred = [p for p in matches if row["split"] in p.parts]
            if len(preferred) == 1:
                matches = preferred
            if len(matches) != 1:
                report["errors"].append(row["name"] + ": ambiguous label filenames")
                continue
            try:
                boxes = []
                for line in matches[0].read_text(encoding="utf-8-sig").splitlines():
                    if not line.strip():
                        continue
                    values = line.split()
                    if len(values) != 5:
                        raise UserError("Expected five-column YOLO detection labels, not segmentation/pose.")
                    cls, x, y, w, h = map(float, values)
                    if cls != int(cls) or not 0 <= cls < len(self.data["classes"]):
                        raise UserError("Class index is outside this project's ordered class list.")
                    box = [x-w/2, y-h/2, x+w/2, y+h/2]
                    if not all(-1e-6 <= v <= 1+1e-6 for v in box) or w <= 0 or h <= 0:
                        raise UserError("Box coordinates are outside the image or have zero size.")
                    boxes.append({"class": int(cls), "xyxy": [min(1, max(0, v)) for v in box],
                                  "occluded": False, "difficult": False})
                row["boxes"], row["status"] = boxes, "edited"
                report["labeled"] += 1
                if not boxes:
                    report["negatives"] += 1
            except Exception as e:
                report["errors"].append(row["name"] + ": " + str(e))
        self.save("Imported YOLO proposals; review required")
        return report

    def import_coco(self, path):
        data = read(path)
        categories = {c["id"]: c["name"] for c in data["categories"]}
        names = self.data["classes"]
        if any(c not in names for c in categories.values()):
            raise UserError("COCO category names must exist in the project's class list.")
        images = {Path(r["name"]).name: r for r in self.data["images"]}
        if len(images)!=len(self.data["images"]):
            raise UserError("COCO import needs unique image filenames in this project; duplicate basenames are ambiguous.")
        images.update({Path(r["path"]).name:r for r in self.data["images"]})
        by_id = {i["id"]: i for i in data["images"]}
        pending = {}
        for annotation in data["annotations"]:
            im = by_id[annotation["image_id"]]
            row = images.get(Path(im["file_name"]).name)
            if row is None:
                raise UserError("COCO image was not imported: " + im["file_name"])
            if (im["width"], im["height"]) != (row["width"], row["height"]):
                raise UserError("COCO dimensions do not match normalized image: " + row["name"])
            x, y, w, h = annotation["bbox"]
            coords = [x/im["width"], y/im["height"], (x+w)/im["width"], (y+h)/im["height"]]
            if w <= 0 or h <= 0 or not all(0 <= v <= 1 for v in coords):
                raise UserError("Invalid COCO bounding box.")
            pending.setdefault(row["id"], []).append({"class": names.index(categories[annotation["category_id"]]),
                  "xyxy": coords, "occluded": False, "difficult": bool(annotation.get("iscrowd"))})
        self.checkpoint()
        for image in data["images"]:
            row = images.get(Path(image["file_name"]).name)
            if row:
                row["boxes"], row["status"] = pending.get(row["id"], []), "edited"
        self.save("Imported COCO bounding boxes; review required")

    def export_coco(self, path):
        images, annotations = [], []
        for i, row in enumerate(self.data["images"], 1):
            images.append({"id": i, "file_name": row["path"], "width": row["width"], "height": row["height"]})
            for b in row["boxes"]:
                l, t, r, bottom = b["xyxy"]
                x, y, w, h = l*row["width"], t*row["height"], (r-l)*row["width"], (bottom-t)*row["height"]
                annotations.append({"id": len(annotations)+1, "image_id": i, "category_id": b["class"],
                                    "bbox": [x, y, w, h], "area": w*h, "iscrowd": 0})
        write(path, {"images": images, "annotations": annotations,
                    "categories": [{"id": i, "name": name} for i, name in enumerate(self.data["classes"])]})

