"""Delayed, keyboard-accessible help for buttons and input controls."""
import tkinter as tk
from tkinter import ttk

HELP = {
"Start": "Choose raw images, existing labels, checkpoint conversion or a sample project.",
"Library": "Import original photos and manage this project's ordered component classes.",
"Annotate": "Draw, correct and review multiple object boxes per image.",
"Dataset": "Import labels, check capture-group splits and freeze a reviewed dataset.",
"Train": "Train locally from a supported YOLO checkpoint and a frozen dataset.",
"Export weights": "Export an existing trained YOLO (.pt) checkpoint to ONNX (.onnx) without retraining.",
"Convert / export": "Export an existing trained YOLO (.pt) checkpoint to ONNX (.onnx) without retraining.",
"Live test": "Test a PT or ONNX detector with a local camera, video or still image. Camera starts only when requested.",
"Jobs": "Inspect progress, output weight files (.pt / .onnx), and full logs for every worker job.",
"Box (B)": "Draw a standard rectangular bounding box by clicking and dragging (shortcut: B).",
"Select (V)": "Select, move, or resize existing bounding boxes (shortcut: V).",
"Auto Erase (W)": "Click any object to automatically detect its shape, fit a tight box, and erase the background (shortcut: W).",
"Freehand Keep (L)": "Draw freely around the object you want to keep; everything outside is left out (shortcut: L).",
"Confirm Object": "Add the extracted object with its tight YOLO box and apply background erasing (shortcut: Enter).",
"Cancel": "Discard the current cutout preview without modifying the image (shortcut: Esc).",
"Restore Original": "Restore the untouched original background from originals/ while keeping your labels.",
"Save & Next": "Save image attributes, mark done if boxes exist, and advance to the next image.",
"Reveal in Explorer": "Open File Explorer with this exact weight file highlighted.",
"Copy Path": "Copy the full local path of this weight file to the clipboard.",
"Open in Live Test": "Load this weight file directly in the Live Test screen.",
"Diagnostics": "View error IDs and export a local support report; no reports upload automatically.",
"Setup": "Verify Python, imported libraries and CUDA. Install dependencies into a separate app environment.",
"New project": "Create an independent image library and define class names in their exact index order.",
"Create project": "Create the project folder and save its ordered class schema.",
"Open project": "Open an existing project.json without importing its data again.",
"Choose parent folder": "Choose where a new independent project directory will be created.",
"Open diagnostics folder": "Open the local issue reports and session recovery marker in File Explorer.",
"Import images": "Copy selected originals into the project; identical source bytes are deduplicated.",
"Import photos": "Choose raw images and add original copies to this project's image library.",
"Import folder": "Import supported image files from this folder and its subfolders.",
"Edit class list": "Edit the ordered class schema. Existing annotated IDs are protected against silent remapping.",
"Open project folder": "Open this project's images, annotations, snapshots and run files in File Explorer.",
"Annotate selected image": "Open the selected library row in the box annotation editor.",
"Previous": "Save image attributes and open the preceding image.",
"Next": "Save image attributes and open the next image.",
"Fit": "Restore a complete image view after zooming or panning.",
"Grid": "Toggle a display grid for alignment; image pixels are unchanged.",
"Undo": "Undo the last annotation operation. Ctrl+Z also works outside text fields.",
"Redo": "Reapply an undone annotation operation. Ctrl+Y also works outside text fields.",
"Duplicate": "Create a second copy of the selected object box, offset slightly for editing.",
"Delete box": "Remove the selected annotation box; the source image is retained.",
"Coordinates": "Edit selected box coordinates as normalized x1,y1,x2,y2 values between zero and one.",
"Occluded": "Mark an object as partly hidden; this attribute is retained in the project.",
"Difficult / truncated": "Flag an unusually difficult or partly cropped object for review.",
"Save group / split / note": "Save capture group, train/val/test assignment and image note.",
"Set capture group": "Assign a capture session name to all selected photos. Use Ctrl or Shift to select related photos together. Object classes remain separate from session names.",
"Equal thirds": "Set target image percentages to 34% training, 33% validation and 33% test.",
"Preview balanced split": "Random photos shuffles finished photos to the selected percentages and generates group names. Keep capture groups allocates whole sessions. Each new random preview uses a new saved seed. Exact duplicates stay together.",
"Apply preview": "Save the previewed roles, automatic group names and random seed. Undo split change restores the previous assignments and names. Existing frozen snapshots retain their data.",
"Auto-fix split conflicts": "Random photos applies the current percentages and generates group names automatically. Keep capture groups consolidates conflicting sessions into their majority set. Undo restores assignments and names.",
"Undo split change": "Undo the latest project operation, including a split or capture-group change. Ctrl+Z also works outside text fields.",
"Approve labels": "Approve reviewed visible-object annotations for the next dataset snapshot.",
"Mark reviewed negative": "Declare that no target is visible. Only empty-box images can be reviewed negatives.",
"Flag for review": "Exclude this image from training snapshots until it is reviewed and approved.",
"Suggest labels": "Run a matching local detector on unapproved images; proposals still need human review.",
"Import YOLO labels": "Read five-column detection TXT labels. Missing files are not treated as negative examples.",
"Import COCO boxes": "Import COCO detection rectangles with class names matching this project.",
"Export COCO": "Save bounding boxes in COCO JSON; image paths refer to this project's normalized images.",
"Inspect / import YOLO dataset YAML": "Inspect class names, split folders and labels in a worker, then import the inspected result from Jobs.",
"Refresh validation": "Recheck reviewed images, boxes, class indices and capture-group leakage.",
"Freeze YOLO dataset": "Create an immutable YOLO dataset from approved images and explicit reviewed negatives.",
"Review images": "Open annotations to resolve warnings and approve imported or proposed labels.",
"Start local training": "Start a local GPU/CPU worker. The selected frozen snapshot is not modified by later edits.",
"Export ONNX": "Export trained weights and validate host inference; this action does not run training.",
"Stop active worker": "Stop this app's worker process tree; only already-written checkpoints are recoverable.",
"Apply reviewed suggestions": "Apply a completed suggestion job to unapproved images; already-approved labels are preserved.",
"Import inspected dataset": "Apply a completed YAML inspection to the matching project. Review and capture groups are still required.",
"Open output folder": "Open the selected job's output directory, or its job-log directory.",
"Export support ZIP": "Save diagnostics/logs locally for review before sharing. Images and model weights are excluded.",
"Verify error reporting": "Create a deliberate self-check report without crashing the application.",
"Save interpreter": "Choose which local Python environment runs training and inference workers.",
"Check environment": "Actually import each required library and probe Torch/CUDA; package presence alone is insufficient.",
"Recheck requirements": "Rerun dependency checks after selecting or installing a Python environment.",
"Create / repair app environment": "Download and install the displayed packages in an isolated app environment after confirmation; internet and disk space are required.",
"Continue to workspace": "Enter the app once all required library import checks have passed.",
"Open Python download page": "Open official python.org Windows downloads. Use a standard 64-bit Python 3.12 installation for this prototype.",
"Open PyTorch setup guide": "Open official PyTorch installation guidance for GPU drivers/build selection.",
"Choose installed Python": "Select a real python.exe; Windows Store aliases and 32-bit runtimes do not meet training requirements.",
"Use selected model": "Use the chosen locally available family/size checkpoint. This does not transform weights into another architecture.",
"Download selected weights": "Download this exact official Ultralytics detection checkpoint after confirmation. Nothing downloads merely by changing selection.",
"Start camera": "Open the selected local camera and draw model detections. No recording or upload occurs.",
"Test image": "Run the same inference/box-drawing pipeline on a still image without opening a camera.",
"Test video": "Run the same inference pipeline on a local video instead of a camera.",
"Stop preview": "Request a clean stop and release the camera; use Jobs to inspect a failed test.",
"Browse": "Select a local file or directory for this field; no upload is performed.",
"Refresh": "Refresh the selected job's saved status and log.",
"Open sample project": "Create or reopen a synthetic colored-block project for testing annotation controls.",
}

def help_for(label):
    clean = str(label).replace("…", "").strip()
    if clean in HELP:
        return HELP[clean]
    if clean.startswith("Resume an interrupted"):
        return "Resume from an available last.pt checkpoint. The backend restores its saved run settings; this differs from fine-tuning best.pt in a new run."
    if clean.startswith("Open raw photos"):
        return HELP["Library"]
    if clean.startswith("Open label images manually"):
        return HELP["Annotate"]
    if clean.startswith("Open already labeled"):
        return HELP["Dataset"]
    if clean.startswith("Open convert"):
        return HELP["Convert / export"]
    return "Activate " + clean + ". Changes and job results are saved locally."

class Tooltip:
    def __init__(self, widget, text):
        self.widget, self.text, self.pending, self.window = widget, text, None, None
        for event in ("<Enter>", "<FocusIn>"):
            widget.bind(event, self.schedule, add="+")
        for event in ("<Leave>", "<FocusOut>", "<ButtonPress>", "<Destroy>"):
            widget.bind(event, self.hide, add="+")
        widget.bind("<F1>", self.show, add="+")

    def schedule(self, event=None):
        self.hide()
        self.pending = self.widget.after(550, self.show)

    def show(self, event=None):
        self.pending = None
        if self.window or not self.widget.winfo_exists():
            return
        window = self.window = tk.Toplevel(self.widget)
        window.overrideredirect(True)
        window.attributes("-topmost", True)
        label = tk.Label(window, text=self.text, wraplength=350, justify="left",
                         bg="#fffde8", fg="#202832", relief="solid", bd=1,
                         padx=10, pady=7, font=("Segoe UI", 10))
        label.pack()
        window.update_idletasks()
        x = min(self.widget.winfo_rootx()+12, window.winfo_screenwidth()-window.winfo_reqwidth()-12)
        y = min(self.widget.winfo_rooty()+self.widget.winfo_height()+7,
                window.winfo_screenheight()-window.winfo_reqheight()-12)
        window.geometry(f"+{max(0,x)}+{max(0,y)}")

    def hide(self, event=None):
        if self.pending:
            try:
                self.widget.after_cancel(self.pending)
            except tk.TclError:
                pass
            self.pending = None
        if self.window:
            try:
                self.window.destroy()
            except tk.TclError:
                pass
            self.window = None

def attach_tree(root):
    for widget in root.winfo_children():
        if isinstance(widget, (ttk.Button, tk.Button, ttk.Checkbutton)) and not hasattr(widget, "_help"):
            widget._help = Tooltip(widget, help_for(widget.cget("text")))
        attach_tree(widget)

