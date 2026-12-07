LOCAL VISION TRAINER 0.2.0 — TESTING GUIDE

FIRST RUN
1. Double-click Launch.cmd.
2. Setup checks the selected Python environment automatically. Missing Python/UI
   libraries are handled by the launcher bootstrap before the application opens.
3. In Jobs, verify CUDA availability and the required package list.
4. Start > New project. Enter your own ordered classes, comma separated.

The other screens stay locked while requirements are missing or the check is
running. Fix the selected Python path or use Create / repair app environment.
Choose CPU or an appropriate CUDA build; read the download confirmation first.
Installation uses an app-owned environment and never installs GPU drivers.
Hover over a button to see what it does; F1 explains focused controls.

RAW IMAGES, BOXES, AUTO BACKGROUND ERASER & FREEHAND KEEP
Library > View offers Details, Thumbnails and Large preview. Thumbnails show the
photos beside their filenames. Large preview shows the selected photo with its
metadata. Select several rows with Ctrl/Shift for bulk group assignment. Double-click
an image row to annotate it. Scrollbars provide access to all rows and columns.

Import photos through Library. Double-click an image to open Annotate.
Four annotation tools are available at the top:
- Box (B): left-drag to draw rectangular bounding boxes.
- Select (V): click a box to move it or drag a corner to resize.
- Auto Erase (W): click an object to extract its shape automatically, fit a tight
  YOLO box, and erase the background on the training copy. Adjust Sensitivity or use
  + Keep Brush / - Erase Brush to refine, then press Enter (or Confirm Object).
- Freehand Keep (L): draw freely around the object you want to keep; everything
  outside is erased on the training copy and a tight YOLO box is created.

Original photos in originals/ are never modified. Click Restore Original (or press
Ctrl+Z) at any time to restore the untouched background. Pan with middle drag; zoom
with the mouse wheel; Fit restores the full image. Use Keys 1-9 for classes and
A/D or Left/Right for previous/next image. Use Done labeling and Save & Next in the
right-side footer when finished with an image.

In Keep capture groups mode, a capture group identifies a session/burst/source
video. Keep related frames/crops together and save group/split/note.
Approve labels only after checking every visible target. Mark reviewed negative
only when there are no target objects. Flag images requiring further review.

DONE LABELING AND AUTOMATIC SPLITS (0.2.2)
In Annotate > Review, slide Done labeling right to finish that image. Slide left
to reopen review. Changes to boxes also reopen review. Empty images need the
explicit Mark reviewed negative action.

Library > Set capture group applies a session name to all selected photos.
Use Ctrl or Shift for multiple selection. Name sessions by when/where photos
were taken, for example room1-session1. One object class can appear in many
sessions. Keep adjacent frames, derived crops and related burst photos together.

In Dataset, use Random photos to shuffle finished images automatically. Adjust
Training, Validation and Test sliders, which total 100%. Equal thirds resets
targets to 34/33/33. For 81 distinct photos this produces 27/27/27 images.
Preview balanced split shuffles photos with a new seed and shows proposed counts.
Apply preview saves the roles, generated auto-train/auto-val/auto-test photo
group names and seed. Original capture group names are retained in source metadata.
Auto-fix split conflicts performs the same percentage allocation directly.
Exact duplicates share an automatic group and stay together, so duplicate-heavy
datasets can differ from requested counts. The preview warns about missing classes.

Choose Keep capture groups for a split by original capture session. Assign session
names in Library or Annotate. In this mode whole sessions stay together, and auto-fix
consolidates each session into its majority set. Ties prefer training, then validation.
Use enough capture sessions for the selected number of sets.

Undo split change or Ctrl+Z reverses the latest operation, including group-name
changes. Random photo splits can share capture conditions across sets. Generated
names identify photos and establish no session independence. Frozen manifests
record the method and seed. Saved snapshots and trained models retain their data.

EXISTING LABELS
Set the exact ordered class list before importing YOLO labels.
Import the corresponding photos, then use Dataset > Import YOLO labels.
Five-column detection labels are supported; segmentation and pose labels are rejected.
Empty label files are imported as proposed negatives and still require explicit review.
Missing label files remain unreviewed. COCO categories must match project class names.
Review imported boxes and ensure EXIF orientation and image dimensions match.

SUGGEST LABELS
In Annotate choose a compatible local PT detector. Only matching class names are
imported; approved images are protected. After the worker completes, select its job
and Apply suggestions. Empty proposals are not automatically reviewed negatives.

SNAPSHOT AND TRAIN
Dataset shows all blocking errors and pending-review warnings.
Freeze a dataset after assigning groups and reviewing train and validation images.
Train > choose a local pretrained PT checkpoint and the frozen data.yaml.
Choose YOLO11/YOLOv8 and n/s/m/l/x size, or Custom checkpoint for existing trained
weights. Use selected model chooses an available local file. Download selected
weights asks before retrieving that exact official model. Family changes do not
convert one architecture's weights into another.
Choose device 0 (CUDA) or cpu. Begin with a small batch if GPU memory is constrained.
Output choices: YOLO checkpoint, ONNX or Both. Select a new empty output folder.
Jobs contains progress, logs, metrics, files and actionable failure reports.
Stop may lose the current epoch. Resume requires an available last.pt checkpoint.

CONVERSION ONLY (EXPORT WEIGHTS)
Export weights converts any supported trained YOLO detection .pt file into a
validated ONNX (.onnx) file without starting training or requiring a dataset.
Select your trained .pt file, image size, and a new empty output folder.
Section 3 previews the exact output paths before you start:
- ONNX file: <output>/model.onnx
- Contract & labels: <output>/model.json, labels.json, integration-bundle.zip

WHERE TO FIND YOUR ACTUAL WEIGHT FILES (.pt & .onnx)
- Training runs save YOLO weights at <output>/model.pt (plus training/weights/best.pt
  and last.pt) and ONNX weights at <output>/export/model.onnx when Output format is
  Both or ONNX.
- Open Jobs & Outputs and select any completed training or export job to see the
  "Your Weight Files (.pt & .onnx)" panel with one-click Reveal in Explorer,
  Copy Path, and Open in Live Test buttons.

LIVE MODEL TESTING
1. Open Live test (or click Open in Live Test from Jobs & Outputs).
2. Choose your trained .pt or .onnx file. For ONNX, its companion model.json is
   detected automatically when present.
3. Select camera index (usually 0), backend and PT device/ONNX engine.
4. Choose confidence/IoU and optional comma-separated class names.
5. Start camera. Outlines and class scores show the model's current detections.
6. Stop preview before switching devices. Leaving the screen also requests stop.
Test image/video can validate the same code without opening your camera.
If a camera fails, check connection, camera index, another app using it and
Windows camera permissions. Try Auto/DirectShow/Media Foundation as appropriate.
No video is recorded or uploaded. Confidence is not measured accuracy.

IF SOMETHING FAILS
Look at Jobs first: read the result and last log lines. Diagnostics lists issue IDs.
Missing package: choose a suitable interpreter in Setup.
Out of GPU memory: lower batch size or choose CPU; retry in a fresh output folder.
Unsupported output layout: use a supported standard YOLO detection checkpoint.
Class mismatch: do not relabel outputs blindly; correct training schema/profile.
Export support ZIP from Diagnostics if you need help. Review paths/logs before sharing.
Version and full traceback accompany errors whenever Python can record them.

