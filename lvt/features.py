"""Model catalog and live-preview screens, sharing the main application's job system."""
import json, sys, time, tkinter as tk
from pathlib import Path
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
from .core import UserError, read, write
from .catalog import resolve, filename, model_url
from .tooltips import attach_tree, Tooltip

class Features:
    def models_folder(self):
        return Path(__file__).resolve().parents[1]/"models"

    def catalog_changed(self, *args):
        if self.family.get()=="Custom checkpoint":return
        self.form["checkpoint"].set(str(self.models_folder()/filename(self.family.get(),self.model_size.get())))
        self.status.set("Model selection changed. Download weights if this file is not available locally.")

    def use_catalog_model(self):
        if self.family.get()=="Custom checkpoint":
            if not Path(self.form["checkpoint"].get()).is_file():raise UserError("Browse to your custom trained checkpoint first.")
            return
        path=resolve(self.models_folder(),self.family.get(),self.model_size.get())
        if not path:raise UserError("Those weights are not installed locally. Choose Download selected weights or browse to an existing checkpoint.")
        self.form["checkpoint"].set(str(path))
        self.status.set("Using "+path.name)

    def download_model(self):
        family,size=self.family.get(),self.model_size.get()
        url=model_url(family,size)
        if not messagebox.askyesno("Download model weights",f"Download {filename(family,size)} from the official Ultralytics assets repository?\n\n{url}\n\nLarger models use more disk and training memory. Weights retain upstream licensing.",parent=self):return
        self.launch("download_model",{"family":family,"size":size,"models":str(self.models_folder())})

    def live_page(self):
        self.title_block("Live model test","Test a YOLO PT or standard detection ONNX model. Camera capture starts only when you choose Start camera.")
        saved=self.settings.get("live_test",{})
        self.live_vars={key:tk.StringVar(value=str(saved.get(key,value))) for key,value in {
            "model":str(self.models_folder()/"yolo11n.pt"),"contract":"","camera":"0","camera_api":"Auto",
            "engine":"ONNX Runtime","device":"0" if self.health_report.get("gpu_ready") else "cpu",
            "confidence":".35","iou":".45","classes":""}.items()}
        self.field(self.content,"Trained model",self.live_vars["model"],browse=lambda:self.browse_live("model"))
        self.field(self.content,"ONNX JSON contract",self.live_vars["contract"],browse=lambda:self.browse_live("contract"))
        row=ttk.Frame(self.content);row.pack(fill="x",pady=5)
        ttk.Label(row,text="Camera index").pack(side="left")
        ttk.Combobox(row,textvariable=self.live_vars["camera"],values=["0","1","2","3","4"],width=5).pack(side="left",padx=8)
        ttk.Label(row,text="Camera backend").pack(side="left")
        ttk.Combobox(row,textvariable=self.live_vars["camera_api"],values=["Auto","DirectShow","Media Foundation"],width=18,state="readonly").pack(side="left",padx=8)
        ttk.Label(row,text="ONNX engine").pack(side="left")
        ttk.Combobox(row,textvariable=self.live_vars["engine"],values=["ONNX Runtime","OpenCV"],width=17,state="readonly").pack(side="left",padx=8)
        ttk.Label(row,text="PT device").pack(side="left")
        ttk.Combobox(row,textvariable=self.live_vars["device"],values=["cpu","0"] if self.health_report.get("gpu_ready") else ["cpu"],width=5,state="readonly").pack(side="left",padx=8)
        row=ttk.Frame(self.content);row.pack(fill="x",pady=5)
        for label,key,width in [("Confidence","confidence",6),("NMS IoU","iou",6),("Classes (blank = all)","classes",35)]:
            ttk.Label(row,text=label).pack(side="left")
            entry=ttk.Entry(row,textvariable=self.live_vars[key],width=width)
            entry.pack(side="left",padx=8)
            entry._help=Tooltip(entry,{"confidence":"Minimum model score, from 0 to 1. A score is not measured recognition accuracy.",
                                    "iou":"Class-aware box suppression overlap threshold, from 0 to 1.",
                                    "classes":"Comma-separated exact model class names. Leave blank to show every class."}[key])
        row=ttk.Frame(self.content);row.pack(fill="x",pady=8)
        for label,command in [("Start camera",lambda:self.start_live("camera")),
                              ("Test image…",lambda:self.start_live("image")),
                              ("Test video…",lambda:self.start_live("video")),
                              ("Stop preview",self.stop_preview)]:
            ttk.Button(row,text=label,command=command,style="Primary.TButton" if label=="Start camera" else "TButton").pack(side="left",padx=(0,8))
        body=ttk.Frame(self.content);body.pack(fill="both",expand=True)
        self.preview_canvas=tk.Canvas(body,bg="#dce0e4",highlightthickness=0)
        self.preview_canvas.pack(side="left",fill="both",expand=True)
        self.preview_canvas.create_text(300,100,text="Preview is off. Choose a model and source to begin.",fill="#526170",font=("Segoe UI",12))
        self.detections=ttk.Treeview(body,columns=("label","score"),show="headings",height=5)
        self.detections.heading("label",text="Detected class");self.detections.heading("score",text="Score")
        self.detections.column("label",width=155);self.detections.column("score",width=65)
        self.detections.pack(side="right",fill="y",padx=(12,0))
        self.preview_info=tk.StringVar(value="No camera is open. Nothing is recorded or uploaded.")
        ttk.Label(self.content,textvariable=self.preview_info,style="Sub.TLabel",wraplength=1000).pack(anchor="w",pady=(8,0))
        self.preview_frame=0
        self.preview_controls_last=0

    def browse_live(self,key):
        types=[("Trained models","*.pt *.onnx")] if key=="model" else [("Model contract","*.json")]
        path=filedialog.askopenfilename(filetypes=types)
        if path:
            self.live_vars[key].set(path)
            if key=="model":
                contract=Path(path).with_suffix(".json")
                self.live_vars["contract"].set(str(contract) if contract.exists() else "")

    def live_config(self):
        cfg={k:v.get() for k,v in self.live_vars.items()}
        for name in ("confidence","iou"):
            try:value=float(cfg[name])
            except ValueError:raise UserError(name+" must be between zero and one.")
            if not 0<=value<=1:raise UserError(name+" must be between zero and one.")
            cfg[name]=value
        return cfg

    def start_live(self,source_type):
        if self.jobs.active:raise UserError("Stop the active worker or wait for it to finish before testing a model.")
        cfg=self.live_config()
        if not Path(cfg["model"]).is_file() or Path(cfg["model"]).suffix.lower() not in {".pt",".onnx"}:
            raise UserError("Choose an existing PT checkpoint or standard detection ONNX model.")
        if source_type=="camera":
            if not cfg["camera"].isdigit():raise UserError("Camera index must be a nonnegative integer.")
            source=cfg["camera"]
        else:
            source=filedialog.askopenfilename(title="Test "+source_type,filetypes=[("Images","*.jpg *.jpeg *.png *.bmp *.webp")] if source_type=="image" else [("Videos","*.mp4 *.avi *.mov *.mkv *.webm")])
            if not source:return
        cfg.update(source_type=source_type,source=source)
        self.settings["live_test"]={k:str(v) for k,v in cfg.items() if k not in {"source","source_type"}}
        write(self.home/"settings.json",self.settings)
        job=self.jobs.start(self.settings["interpreter"],"live_test",cfg)
        self.live_job=self.last_job=job["id"];self.preview_frame=0
        self.preview_info.set("Loading model and opening "+source_type+"…")
        self.status.set("Local preview job "+self.live_job)

    def stop_preview(self):
        if self.live_job in self.jobs.active:
            self.jobs.request_preview_stop(self.live_job)
            self.preview_info.set("Stopping preview and releasing capture…")
        elif self.page=="Live test":
            self.preview_canvas.delete("all");self.live_photo=None
            self.preview_info.set("Preview stopped. No camera is open.")

    def poll_preview(self):
        if self.page=="Live test" and self.live_job:
            identifier=self.live_job
            state=self.jobs.folder/(identifier+".preview.json")
            frame=self.jobs.folder/(identifier+".preview.jpg")
            try:
                if identifier in self.jobs.active and time.monotonic()-self.preview_controls_last>.3:
                    try:
                        cfg=self.live_config()
                        write(self.jobs.folder/(identifier+".controls"),{k:cfg[k] for k in ("confidence","iou","classes")})
                    except (ValueError,UserError):
                        pass
                    self.preview_controls_last=time.monotonic()
                data=read(state,{})
                if data and data["frame"]!=self.preview_frame and frame.exists():
                    with Image.open(frame) as raw:
                        preview=raw.convert("RGB")
                    width,height=self.preview_canvas.winfo_width(),self.preview_canvas.winfo_height()
                    if width>10 and height>10:
                        preview.thumbnail((width,height))
                        self.live_photo=ImageTk.PhotoImage(preview)
                        self.preview_canvas.delete("all")
                        self.preview_canvas.create_image(width/2,height/2,image=self.live_photo,anchor="center")
                    self.preview_frame=data["frame"]
                    self.detections.delete(*self.detections.get_children())
                    for detection in data["detections"]:
                        self.detections.insert("","end",values=(detection["label"],f'{detection["confidence"]:.2f}'))
                    self.preview_info.set(f'{data["width"]} × {data["height"]}  ·  {data["fps"]:.1f} FPS  ·  {data["inference_ms"]:.1f} ms inference  ·  {len(data["detections"])} objects  ·  local preview')
                if identifier not in self.jobs.active:
                    job=read(self.jobs.folder/(identifier+".json"),{})
                    if job.get("status")=="failed":
                        self.preview_info.set("Test failed: "+job.get("result",{}).get("error","See Jobs for details."))
                    elif job.get("status") in {"completed","stopped"}:
                        self.preview_info.set(job.get("result",{}).get("message","Preview stopped."))
                    if job.get("config",{}).get("source_type")!="image":
                        self.preview_canvas.delete("all");self.live_photo=None
            except (OSError,ValueError,tk.TclError):
                # Preview image replacement is deliberately lossy; worker failures are reported by Jobs.
                pass
        self.after(100,self.poll_preview)

