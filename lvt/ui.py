"""Conventional, local-only desktop interface."""
import copy, json, os, secrets, subprocess, sys, time, tkinter as tk
from pathlib import Path
from tkinter import ttk, filedialog, simpledialog, messagebox
from PIL import Image, ImageTk, ImageOps, ImageEnhance
from . import __version__
from .core import Project, Diagnostics, UserError, IMAGE_EXTS, COLORS, read, write, now
from .jobs import Jobs
from .tooltips import attach_tree, Tooltip
from .catalog import FAMILIES, SIZES, filename, resolve, model_url
from .features import Features
from .splits import plan_balanced_split, plan_conflict_fix, apply_split_plan
from .cutout import auto_pick_mask, freehand_mask, paint_mask, FILL_MODES

FILL_LABEL_TO_KEY = {label: key for key, (label, _) in FILL_MODES.items()}
FILL_KEY_TO_LABEL = {key: label for key, (label, _) in FILL_MODES.items()}

class Application(Features,tk.Tk):
    def __init__(self, home):
        super().__init__()
        self.home = Path(home).resolve()
        self.home.mkdir(parents=True, exist_ok=True)
        self.diag = Diagnostics(self.home)
        self.jobs = Jobs(self.home)
        self.settings = read(self.home / "settings.json", {"interpreter": sys.executable, "recent": []})
        self.project, self.page, self.index = None, "", 0
        self.selected, self.scale, self.offset = None, 1, [0,0]
        self.grid_on, self.photo, self.raw_image = False, None, None
        self.clean_image = None
        self.tool_mode = "box"  # "box" | "select" | "auto_erase" | "freehand"
        self.refine_mode = "pick"  # "pick" | "keep_brush" | "erase_brush"
        self.cutout_mask = None
        self.cutout_polygon = []
        self.cutout_xyxy = None
        self.cutout_seed = None
        self.cutout_fg_strokes = []
        self.cutout_bg_strokes = []
        self.freehand_points = []
        self.last_job = None
        self.ready=False
        self.initial_boot=True
        self.health_report={}
        self.live_job=None
        self.live_photo=None
        self.preview_frame=0
        self.title("Local Vision Trainer  |  " + __version__)
        self.geometry("1360x860")
        self.minsize(1140, 720)
        self.configure(bg="#f4f6f8")
        self.option_add("*Font", ("Segoe UI", 10))
        self.report_callback_exception = self.callback_error
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.style = ttk.Style(self)
        self.style.theme_use("clam")
        self.style.configure(".", background="#f4f6f8", foreground="#1b242d", font=("Segoe UI", 10))
        self.style.configure("TButton", padding=(11,6), background="#e4e9ee", foreground="#1b242d", borderwidth=1)
        self.style.map("TButton", background=[("active","#d5dde5"),("disabled","#edf0f3")], foreground=[("disabled","#8894a0")])
        self.style.configure("Primary.TButton", background="#1e5a8a", foreground="white", font=("Segoe UI", 10, "bold"))
        self.style.map("Primary.TButton", background=[("active","#17476e"),("disabled","#9fb6c8")], foreground=[("disabled","#eef3f7")])
        self.style.configure("Success.TButton", background="#1f7a4c", foreground="white", font=("Segoe UI", 10, "bold"))
        self.style.map("Success.TButton", background=[("active","#17613c")])
        self.style.configure("Tool.TButton", padding=(10,6), background="#e4e9ee", foreground="#1b242d")
        self.style.map("Tool.TButton", background=[("active","#d5dde5")])
        self.style.configure("ActiveTool.TButton", padding=(10,6), background="#1e5a8a", foreground="white", font=("Segoe UI", 10, "bold"))
        self.style.map("ActiveTool.TButton", background=[("active","#17476e")])
        self.style.configure("Title.TLabel", font=("Segoe UI", 21, "bold"), foreground="#1b242d")
        self.style.configure("Sub.TLabel", foreground="#44515e")
        self.style.configure("Card.TFrame", background="#ffffff", relief="solid", borderwidth=1)
        self.style.configure("Card.TLabel", background="#ffffff", foreground="#1b242d")
        self.style.configure("CardSub.TLabel", background="#ffffff", foreground="#44515e")
        self.style.configure("TEntry", fieldbackground="white", padding=5)
        self.style.configure("TCombobox", padding=5)
        self.style.configure("Treeview", background="white", fieldbackground="white", rowheight=30)
        self.style.configure("Treeview.Heading", background="#e4e9ee", font=("Segoe UI",10,"bold"))
        self.style.configure("TNotebook.Tab", padding=(14,7))
        self.build_shell()
        self.show("Setup")
        self.bind("<Control-z>", lambda e: self.undo())
        self.bind("<Control-y>", lambda e: self.undo(True))
        self.bind("<Control-s>", lambda e: self.save_project())
        self.bind("<Delete>", self.delete_key)
        self.bind("<Return>", self.return_key)
        self.bind("<Escape>", self.escape_key)
        self.bind("<Left>", lambda e: self.arrow_nav(-1))
        self.bind("<Right>", lambda e: self.arrow_nav(1))
        self.bind("<KeyPress>", self.shortcut)
        self.after(700, self.poll_jobs)
        self.after(150,self.auto_check)
        self.after(120,self.poll_preview)
        if self.diag.previous and not self.diag.previous.get("clean_exit"):
            self.after(500, lambda: self.notice("The previous session did not exit cleanly. Project edits were autosaved. See Diagnostics and Jobs for recovery details."))

    def build_shell(self):
        menu = tk.Menu(self)
        file = tk.Menu(menu, tearoff=False)
        for label, command in [("New project…",self.new_project),("Open project…",self.open_project),
                                ("Save project",self.save_project),("Open workspace folder",lambda:self.open_folder(self.home))]:
            file.add_command(label=label, command=command)
        file.add_separator()
        file.add_command(label="Exit", command=self.close)
        menu.add_cascade(label="File", menu=file)
        help_menu = tk.Menu(menu, tearoff=False)
        help_menu.add_command(label="User guide",command=self.help)
        help_menu.add_command(label="About",command=lambda:messagebox.showinfo("About", "Local Vision Trainer\nVersion "+__version__+"\nLocal object-detection trainer\nNo telemetry or cloud uploads."))
        menu.add_cascade(label="Help",menu=help_menu)
        self.config(menu=menu)
        sidebar = tk.Frame(self,bg="#1d2630",width=224)
        sidebar.pack(side="left",fill="y")
        sidebar.pack_propagate(False)
        tk.Label(sidebar,text="LOCAL VISION\nTRAINER",font=("Segoe UI",15,"bold"),
                 bg="#1d2630",fg="white",justify="left",anchor="w").pack(fill="x",padx=20,pady=(22,2))
        tk.Label(sidebar,text="Local Studio  ·  v"+__version__,bg="#1d2630",fg="#9fb0c0",
                 font=("Segoe UI",9),anchor="w").pack(fill="x",padx=20,pady=(0,16))
        self.nav = {}
        self.nav_bars = {}
        sections = [
            ("WORKFLOW", [
                ("Start", "Start"),
                ("Library", "1. Library"),
                ("Annotate", "2. Annotate"),
                ("Dataset", "3. Dataset"),
                ("Train", "4. Train"),
                ("Export weights", "5. Export Weights"),
                ("Live test", "6. Live Test"),
            ]),
            ("SYSTEM", [
                ("Jobs", "Jobs & Outputs"),
                ("Setup", "Setup"),
                ("Diagnostics", "Diagnostics"),
            ]),
        ]
        for heading, items in sections:
            tk.Label(sidebar,text=heading,bg="#1d2630",fg="#7c91a6",font=("Segoe UI",8,"bold"),
                     anchor="w").pack(fill="x",padx=20,pady=(10,4))
            for key, label in items:
                row = tk.Frame(sidebar, bg="#1d2630")
                row.pack(fill="x")
                bar = tk.Frame(row, bg="#1d2630", width=4)
                bar.pack(side="left", fill="y")
                b=tk.Button(row,text=label,anchor="w",relief="flat",bd=0,padx=16,pady=9,
                            bg="#1d2630",fg="#dce4ec",activebackground="#2d3c4b",activeforeground="white",
                            font=("Segoe UI",10),cursor="hand2",
                            command=lambda n=key:self.show(n))
                b.pack(side="left",fill="x",expand=True)
                self.nav[key]=b
                self.nav_bars[key]=bar
        footer = tk.Frame(sidebar, bg="#172029", padx=16, pady=12)
        footer.pack(side="bottom", fill="x")
        self.env_badge = tk.Label(footer, text="● Checking environment…", bg="#172029", fg="#f0c36d",
                                  font=("Segoe UI", 9, "bold"), anchor="w", justify="left")
        self.env_badge.pack(fill="x")
        self.project_label=tk.Label(footer,text="No project open",bg="#172029",fg="#a9bac9",
                                    font=("Segoe UI",9),wraplength=188,justify="left",anchor="w")
        self.project_label.pack(fill="x",pady=(4,0))
        outer=ttk.Frame(self);outer.pack(side="left",fill="both",expand=True)
        self.content=ttk.Frame(outer,padding=(26,20));self.content.pack(fill="both",expand=True)
        self.status=tk.StringVar(value="Ready  ·  All work stays on this computer")
        ttk.Label(outer,textvariable=self.status,padding=(20,8),style="Sub.TLabel").pack(fill="x")
        attach_tree(self)

    def update_env_badge(self):
        if not hasattr(self, "env_badge"): return
        if self.ready:
            label = "● Ready (GPU)" if self.health_report.get("gpu_ready") else "● Ready (CPU)"
            self.env_badge.config(text=label, fg="#6ee7a8")
        elif self.health_report.get("check_error") or self.health_report.get("errors"):
            self.env_badge.config(text="● Setup required", fg="#f28b82")
        else:
            self.env_badge.config(text="● Checking environment…", fg="#f0c36d")

    def bind_mousewheel(self, canvas):
        def _on_wheel(event):
            if canvas.winfo_exists():
                canvas.yview_scroll(-int(event.delta / 120), "units")
        canvas.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", _on_wheel))
        canvas.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))

    def reveal_file(self, path):
        p = Path(path).resolve()
        if sys.platform == "win32":
            if p.is_file():
                subprocess.Popen(["explorer", "/select,", str(p)])
            else:
                self.open_folder(p if p.is_dir() else p.parent)
        else:
            self.open_folder(p.parent if p.is_file() else p)

    def copy_text(self, text, label="Path"):
        self.clipboard_clear()
        self.clipboard_append(str(text))
        self.status.set(f"{label} copied to clipboard: {text}")

    def title_block(self,title,subtitle):
        ttk.Label(self.content,text=title,style="Title.TLabel").pack(anchor="w")
        ttk.Label(self.content,text=subtitle,style="Sub.TLabel",wraplength=1040).pack(anchor="w",pady=(3,14))

    def show(self,page):
        if page == "Convert / export":
            page = "Export weights"
        if not self.ready and page not in {"Setup","Diagnostics","Jobs"}:
            page="Setup"
        if self.page=="Live test" and page!="Live test" and self.live_job in self.jobs.active:
            self.jobs.request_preview_stop(self.live_job)
        self.unbind_all("<MouseWheel>")
        self.page=page
        for child in self.content.winfo_children():child.destroy()
        for name,b in self.nav.items():
            allowed=self.ready or name in {"Setup","Diagnostics","Jobs"}
            active=(name==page)
            b.config(bg="#2b3a4a" if active else "#1d2630",
                     fg="white" if active else ("#dce4ec" if allowed else "#607080"),
                     state="normal" if allowed else "disabled")
            self.nav_bars[name].config(bg="#4da3ff" if active else "#1d2630")
        self.project_label.config(text="Project: " + self.project.data["name"] if self.project else "No project open")
        self.update_env_badge()
        functions={"Start":self.start_page,"Library":self.library_page,"Annotate":self.annotation_page,
                   "Dataset":self.dataset_page,"Train":self.train_page,"Export weights":self.convert_page,
                   "Live test":self.live_page,"Jobs":self.jobs_page,"Diagnostics":self.diagnostics_page,"Setup":self.setup_page}
        functions[page]()
        attach_tree(self.content)

    def require_project(self):
        if self.project:return True
        ttk.Label(self.content,text="Create or open a project to work with its images and labels.").pack(anchor="w")
        row=ttk.Frame(self.content);row.pack(anchor="w",pady=15)
        ttk.Button(row,text="New project",command=self.new_project,style="Primary.TButton").pack(side="left",padx=(0,8))
        ttk.Button(row,text="Open project",command=self.open_project).pack(side="left")
        return False

    def notice(self,text):
        self.status.set(text)
        messagebox.showinfo("Local Vision Trainer",text,parent=self)

    def callback_error(self,etype,error,tb):
        import traceback
        issue=self.diag.issue(error,self.page, "".join(traceback.format_exception(etype,error,tb)))
        self.status.set("Issue "+issue["id"]+" recorded")
        messagebox.showerror("Action could not finish",str(error)+"\n\n"+issue["suggestion"]+"\n\nIssue ID: "+issue["id"],parent=self)

    def new_project(self):
        if not self.ready:
            self.show("Setup");return
        dialog=tk.Toplevel(self);dialog.title("New project");dialog.geometry("560x390");dialog.transient(self);dialog.grab_set()
        f=ttk.Frame(dialog,padding=24);f.pack(fill="both",expand=True)
        name=tk.StringVar(value="New detection project")
        classes=tk.StringVar(value="object")
        folder=tk.StringVar(value=str(self.home/"projects"))
        for label,var in [("Project name",name),("Classes, in order (comma separated)",classes),("Parent folder",folder)]:
            ttk.Label(f,text=label).pack(anchor="w",pady=(10,4))
            ttk.Entry(f,textvariable=var).pack(fill="x")
        ttk.Button(f,text="Choose parent folder…",command=lambda:folder.set(filedialog.askdirectory(parent=dialog) or folder.get())).pack(anchor="w",pady=7)
        def create():
            safe="".join(c if c.isalnum() or c in "-_ " else "_" for c in name.get()).strip()
            self.project=Project.create(Path(folder.get())/safe,name.get(),classes.get().split(","))
            self.index=0;self.remember_project()
            dialog.destroy();self.show("Library")
        ttk.Button(f,text="Create project",command=create,style="Primary.TButton").pack(anchor="e",pady=18)
        attach_tree(dialog)

    def open_project(self):
        if not self.ready:
            self.show("Setup");return
        file=filedialog.askopenfilename(title="Open project.json",filetypes=[("Local Vision project","project.json")])
        if file:
            self.project=Project(Path(file).parent);self.index=0;self.remember_project();self.show("Library")

    def remember_project(self):
        p=str(self.project.folder)
        self.settings["recent"]=[p]+[x for x in self.settings.get("recent",[]) if x!=p][:9]
        write(self.home/"settings.json",self.settings)

    def save_project(self):
        if self.project:
            self.project.save();self.status.set("Project saved "+now())

    def open_folder(self,path):
        path=Path(path)
        path.mkdir(parents=True,exist_ok=True)
        if sys.platform=="win32":os.startfile(str(path))
        else:subprocess.Popen(["xdg-open",str(path)])

    def help(self):
        text=(Path(__file__).resolve().parents[1]/"USER_GUIDE.md").read_text(encoding="utf-8")
        window=tk.Toplevel(self);window.title("User guide");window.geometry("850x650")
        widget=tk.Text(window,wrap="word",font=("Segoe UI",11),padx=20,pady=20)
        widget.pack(fill="both",expand=True);widget.insert("1.0",text);widget.config(state="disabled")

    def start_page(self):
        self.title_block("Where are you starting?","Choose a workflow step below. All training, background erasing, and ONNX exports stay 100% local.")
        cards=ttk.Frame(self.content);cards.pack(fill="x")
        routes=[
            ("1. Import raw photos","Create or open a project, import photos, then label with Boxes, Auto Background Eraser, or Freehand Keep.","Library","Open Library"),
            ("2. Label & erase backgrounds","Draw boxes, click an object to auto-erase its background, or trace freehand shapes to keep.","Annotate","Open Annotate"),
            ("3. Prepare dataset & train","Balance train/val/test splits, freeze a snapshot, and train YOLO (.pt) + ONNX (.onnx) weights.","Dataset","Open Dataset"),
            ("4. Export existing .pt to ONNX","Convert any local YOLO detection .pt weight file into a validated ONNX (.onnx) model without retraining.","Export weights","Open Export Weights"),
        ]
        for i,(title,desc,route,btn) in enumerate(routes):
            row=ttk.Frame(cards,padding=(16,12),style="Card.TFrame")
            row.pack(fill="x",pady=(0,9))
            left=ttk.Frame(row,style="Card.TFrame");left.pack(side="left",fill="x",expand=True)
            ttk.Label(left,text=title,font=("Segoe UI",11,"bold"),style="Card.TLabel").pack(anchor="w")
            ttk.Label(left,text=desc,style="CardSub.TLabel",wraplength=760).pack(anchor="w",pady=(3,0))
            ttk.Button(row,text=btn,style="Primary.TButton" if i==0 else "TButton",
                       command=lambda r=route:self.show(r)).pack(side="right",padx=(12,0))
        bottom=ttk.Frame(self.content);bottom.pack(fill="x",pady=(10,0))
        recent=ttk.Frame(bottom);recent.pack(side="left",fill="x",expand=True)
        ttk.Label(recent,text="Recent projects",font=("Segoe UI",11,"bold")).pack(anchor="w")
        rrow=ttk.Frame(recent);rrow.pack(anchor="w",pady=6)
        for path in self.settings.get("recent",[])[:4]:
            if not Path(path).exists():continue
            def reopen(p=path):
                self.project=Project(p);self.index=0;self.remember_project();self.show("Library")
            ttk.Button(rrow,text=Path(path).name,command=reopen).pack(side="left",padx=(0,8))
        ttk.Button(rrow,text="Open sample project",command=self.open_sample).pack(side="left",padx=(0,8))
        if self.project:
            runs_dir=self.project.folder/"runs"
            if runs_dir.exists():
                ttk.Button(rrow,text="Open project weights folder",command=lambda:self.open_folder(runs_dir)).pack(side="left")

    def open_sample(self):
        from PIL import ImageDraw
        folder=self.home/"examples"/"shapes"
        if not (folder/"project.json").exists():
            project=Project.create(folder,"Sample · colored blocks",["block"])
            source=folder/"sample-inputs";source.mkdir()
            for i in range(6):
                image=Image.new("RGB",(640,420),(234-i*3,236,239))
                x,y=140+i*25,100+i*12
                ImageDraw.Draw(image).rectangle((x,y,x+180,y+140),fill=(65,115+i*5,154))
                file=source/("sample-"+str(i+1)+".png");image.save(file)
                project.import_images([file]);row=project.data["images"][-1]
                row.update(group="sample-session-"+str(i),split="train" if i<4 else "val" if i==4 else "test",
                           boxes=[{"class":0,"xyxy":[x/640,y/420,(x+180)/640,(y+140)/420]}],status="edited")
            project.save("Created synthetic review example")
        self.project=Project(folder);self.index=0;self.remember_project();self.show("Annotate")

    def import_photos(self,folder=False):
        if folder:
            selected=filedialog.askdirectory(title="Image folder (subfolders included)")
            if not selected:return
            paths=[p for p in Path(selected).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        else:
            paths=filedialog.askopenfilenames(filetypes=[("Images","*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff")])
        if paths:
            self.config(cursor="watch");self.update_idletasks()
            try:report=self.project.import_images(paths)
            finally:self.config(cursor="")
            msg=f"Imported {report['added']} new photo(s)."
            if report["duplicates"]:msg+=f"\nSkipped {report['duplicates']} duplicate(s) already in the library."
            if report["errors"]:msg+="\n\nErrors:\n• "+"\n• ".join(report["errors"][:10])
            self.notice(msg);self.show("Library")

    def library_page(self):
        self.title_block("Image library","Originals are retained. Normalized display copies and annotations stay inside this project.")
        if not self.require_project():return
        row=ttk.Frame(self.content);row.pack(fill="x",pady=(0,14))
        for label,cmd in [("Import images…",self.import_photos),("Import folder…",lambda:self.import_photos(True)),
                          ("Edit class list…",self.edit_classes),("Open project folder",lambda:self.open_folder(self.project.folder))]:
            ttk.Button(row,text=label,command=cmd).pack(side="left",padx=(0,8))
        views=ttk.Frame(self.content);views.pack(fill="x",pady=(0,10))
        ttk.Label(views,text="View").pack(side="left",padx=(0,6))
        self.library_view=tk.StringVar(value=self.settings.get("library_view","Thumbnails"))
        view=ttk.Combobox(views,textvariable=self.library_view,values=["Details","Thumbnails","Large preview"],state="readonly",width=16)
        view.pack(side="left")
        view.bind("<<ComboboxSelected>>",self.change_library_view)
        view._help=Tooltip(view,"Details shows image metadata. Thumbnails shows small photos alongside filenames. Large preview shows the selected image at a larger size. Double-click a row to label it.")
        body=ttk.Frame(self.content);body.pack(fill="both",expand=True)
        table=ttk.Frame(body,width=380,height=350);table.pack(side="left",fill="both",expand=True)
        table.pack_propagate(False)
        self.library=ttk.Treeview(table,columns=("name","review","boxes","group","split"),show="headings",selectmode="extended")
        for col,width in [("name",300),("review",100),("boxes",60),("group",170),("split",70)]:
            self.library.heading(col,text=col.title());self.library.column(col,width=width)
        self.library.column("#0",width=126,minwidth=126,stretch=False)
        self.library.heading("#0",text="Photo")
        vertical=ttk.Scrollbar(table,orient="vertical",command=self.scroll_library)
        vertical.pack(side="right",fill="y")
        horizontal=ttk.Scrollbar(table,orient="horizontal",command=self.library.xview)
        horizontal.pack(side="bottom",fill="x")
        self.library.configure(yscrollcommand=vertical.set,xscrollcommand=horizontal.set)
        self.library.pack(fill="both",expand=True)
        self.library_thumbnails={}
        self.library_thumb_pending=None
        self.library_preview_source=None
        self.library_preview_index=None
        self.library_preview_photo=None
        self.library_preview_panel=ttk.Frame(body,padding=(14,0,0),width=440)
        self.library_preview_panel.pack_propagate(False)
        self.library_preview_canvas=tk.Canvas(self.library_preview_panel,bg="#dce0e4",highlightthickness=0)
        self.library_preview_canvas.pack(fill="both",expand=True)
        self.library_preview_note=tk.StringVar(value="Select an image to preview it.")
        ttk.Label(self.library_preview_panel,textvariable=self.library_preview_note,wraplength=390).pack(fill="x",pady=8)
        self.library_preview_canvas.bind("<Configure>",lambda event:self.draw_library_preview())
        for i,r in enumerate(self.project.data["images"]):
            self.library.insert("", "end",iid=str(i),values=(r["name"],r["status"],len(r["boxes"]),r["group"],r["split"]))
        def opened(e=None):
            selected=self.library.selection()
            if selected:self.index=int(selected[0]);self.show("Annotate")
        self.library.bind("<Double-1>",opened)
        self.library.bind("<<TreeviewSelect>>",self.select_library_preview)
        self.library.bind("<Configure>",lambda event:self.queue_library_thumbnails())
        self.library.bind("<MouseWheel>",lambda event:self.after_idle(self.queue_library_thumbnails),add="+")
        actions=ttk.Frame(self.content);actions.pack(fill="x",pady=12)
        ttk.Button(actions,text="Set capture group…",command=self.set_capture_group).pack(side="left")
        ttk.Label(actions,text="Select photos from the same session with Ctrl or Shift.",style="Sub.TLabel").pack(side="left",padx=12)
        ttk.Button(actions,text="Annotate selected image",command=opened,style="Primary.TButton").pack(side="right")
        ttk.Label(self.content,text=f'{len(self.project.data["images"])} images  ·  '+", ".join(self.project.data["classes"]),style="Sub.TLabel",wraplength=1000).pack(anchor="w")
        self.change_library_view(save=False)
        if self.project.data["images"]:
            self.library.selection_set(str(min(self.index,len(self.project.data["images"])-1)))

    def change_library_view(self,event=None,save=True):
        mode=self.library_view.get()
        self.style.configure("Photos.Treeview",rowheight=84)
        self.library.configure(style="Photos.Treeview" if mode=="Thumbnails" else "Treeview",
                               show="tree headings" if mode=="Thumbnails" else "headings")
        self.library_preview_panel.pack_forget()
        if mode=="Large preview":
            self.library_preview_panel.pack(side="right",fill="both")
        if save:
            self.settings["library_view"]=mode
            write(self.home/"settings.json",self.settings)
        self.queue_library_thumbnails()
        self.select_library_preview()

    def scroll_library(self,*args):
        self.library.yview(*args)
        self.queue_library_thumbnails()

    def queue_library_thumbnails(self):
        if self.library_thumb_pending:
            self.after_cancel(self.library_thumb_pending)
        self.library_thumb_pending=self.after(30,self.load_library_thumbnail)

    def load_library_thumbnail(self):
        self.library_thumb_pending=None
        if self.page!="Library" or not self.library.winfo_exists() or self.library_view.get()!="Thumbnails":return
        for key in self.library.get_children():
            if key in self.library_thumbnails or not self.library.bbox(key):continue
            row=self.project.data["images"][int(key)]
            try:
                with Image.open(self.project.image_path(row)) as raw:
                    raw.thumbnail((112,72))
                    photo=ImageTk.PhotoImage(raw.convert("RGB"))
                self.library.item(key,image=photo)
                self.library_thumbnails[key]=photo
                if len(self.library_thumbnails)>80:
                    oldest=next(iter(self.library_thumbnails))
                    self.library.item(oldest,image="")
                    del self.library_thumbnails[oldest]
            except (OSError,UserError):
                self.library.item(key,text="Unavailable")
                self.library_thumbnails[key]=None
            self.library_thumb_pending=self.after(15,self.load_library_thumbnail)
            break

    def select_library_preview(self,event=None):
        if self.page!="Library" or self.library_view.get()!="Large preview":return
        selected=self.library.selection()
        if not selected:return
        index=int(self.library.focus() or selected[0])
        row=self.project.data["images"][index]
        if index!=self.library_preview_index:
            self.library_preview_index=index
            try:
                with Image.open(self.project.image_path(row)) as raw:
                    raw.thumbnail((1200,1000))
                    self.library_preview_source=raw.convert("RGB")
            except (OSError,UserError):
                self.library_preview_source=None
        self.library_preview_note.set(f"{row['name']}\n{row['width']} × {row['height']} · {row['status']} · {row['split']}\n{row['group']}")
        self.draw_library_preview()

    def draw_library_preview(self):
        if self.page!="Library" or self.library_view.get()!="Large preview":return
        canvas=self.library_preview_canvas
        canvas.delete("all")
        if self.library_preview_source is None:
            canvas.create_text(20,30,text="Image preview unavailable",anchor="nw",fill="#202832")
            return
        image=self.library_preview_source.copy()
        width,height=canvas.winfo_width(),canvas.winfo_height()
        if width<20 or height<20:return
        image.thumbnail((width-16,height-16))
        self.library_preview_photo=ImageTk.PhotoImage(image)
        canvas.create_image(width/2,height/2,image=self.library_preview_photo)

    def edit_classes(self):
        names=simpledialog.askstring("Ordered class list","Comma separated. Existing class order cannot be changed once boxes exist.",initialvalue=", ".join(self.project.data["classes"]),parent=self)
        if names is None:return
        new=[n.strip() for n in names.split(",") if n.strip()]
        old=self.project.data["classes"]
        if not new or len(new)!=len(set(new)):raise UserError("Class names must be nonempty and unique.")
        if any(r["boxes"] for r in self.project.data["images"]) and new[:len(old)]!=old:
            raise UserError("Existing annotations use this class order. You may append classes; existing renaming/remapping needs explicit migration.")
        self.project.checkpoint();self.project.data["classes"]=new;self.project.save("Changed class schema");self.show(self.page)

    def set_capture_group(self):
        selection=self.library.selection()
        if not selection:
            self.notice("Select photos from one capture session in the library first.")
            return
        group=simpledialog.askstring("Capture session", "Name this capture session or burst, for example room1-session1.\nSelect related photos together. Separate sessions can use the same object class.", parent=self)
        if group is None:return
        group=group.strip()
        if not group or group=="ungrouped":raise UserError("Enter a name for this capture session.")
        self.project.checkpoint()
        for index in selection:
            row=self.project.data["images"][int(index)]
            row["group"]=group
            row.pop("source_capture_group",None)
        self.project.save("Assigned capture group " + group + " to " + str(len(selection)) + " images")
        self.show("Library")

    def row(self):
        if not self.project or not self.project.data["images"]:return None
        self.index=max(0,min(self.index,len(self.project.data["images"])-1))
        return self.project.data["images"][self.index]

    def annotation_page(self):
        self.dragging=False
        self.clear_cutout_preview(redraw=False)
        self.title_block("Annotation & Background Eraser","Box (B)  ·  Select (V)  ·  Auto Erase / Pick Object (W)  ·  Freehand Keep (L)  ·  Zoom: wheel  ·  Pan: middle drag")
        if not self.require_project():return
        if not self.row():
            ttk.Button(self.content,text="Import photos…",command=self.import_photos,style="Primary.TButton").pack(anchor="w");return
        # Primary unified toolbar: Tool selector + Nav/View/History
        toolbar=ttk.Frame(self.content);toolbar.pack(fill="x",pady=(0,6))
        self.tool_buttons={}
        for key,label in [("box","Box (B)"),("select","Select (V)"),("auto_erase","Auto Erase (W)"),("freehand","Freehand Keep (L)")]:
            btn=ttk.Button(toolbar,text=label,command=lambda k=key:self.set_tool_mode(k))
            btn.pack(side="left",padx=(0,4))
            self.tool_buttons[key]=btn
        ttk.Separator(toolbar,orient="vertical").pack(side="left",fill="y",padx=8,pady=2)
        for label,cmd in [("← Prev",lambda:self.navigate(-1)),("Next →",lambda:self.navigate(1)),
                          ("Fit",self.fit),("Grid",self.toggle_grid),
                          ("Undo",self.undo),("Redo",lambda:self.undo(True))]:
            ttk.Button(toolbar,text=label,command=cmd,padding=(8,5)).pack(side="left",padx=(0,3))
        # Contextual Cutout / Background Eraser bar
        self.cutout_bar=ttk.Frame(self.content,padding=(10,6),style="Card.TFrame")
        self.cutout_hint=tk.StringVar(value="")
        hint_row=ttk.Frame(self.cutout_bar,style="Card.TFrame");hint_row.pack(fill="x")
        ttk.Label(hint_row,textvariable=self.cutout_hint,style="CardSub.TLabel",wraplength=860).pack(side="left")
        self.bg_status_label=ttk.Label(hint_row,text="",style="Card.TLabel",font=("Segoe UI",9,"bold"))
        self.bg_status_label.pack(side="right")
        ctrl_row=ttk.Frame(self.cutout_bar,style="Card.TFrame");ctrl_row.pack(fill="x",pady=(5,0))
        ttk.Label(ctrl_row,text="Sensitivity:",style="Card.TLabel").pack(side="left",padx=(0,4))
        self.cutout_tol=tk.DoubleVar(value=0.28)
        self.tol_pending=None
        self.tol_scale=tk.Scale(ctrl_row,from_=0.08,to=0.75,resolution=0.02,orient="horizontal",showvalue=False,
                                length=110,variable=self.cutout_tol,command=self.schedule_tolerance_update,
                                bg="#ffffff",highlightthickness=0,troughcolor="#dce3e9",bd=1)
        self.tol_scale.pack(side="left",padx=(0,8))
        self.refine_buttons={}
        for rkey,rlabel in [("pick","Pick / Draw"),("keep_brush","+ Keep Brush"),("erase_brush","- Erase Brush")]:
            rb=ttk.Button(ctrl_row,text=rlabel,padding=(7,3),command=lambda rk=rkey:self.set_refine_mode(rk))
            rb.pack(side="left",padx=(0,3))
            self.refine_buttons[rkey]=rb
        self.erase_bg_var=tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl_row,text="Erase background",variable=self.erase_bg_var).pack(side="left",padx=(8,6))
        self.bg_fill_var=tk.StringVar(value=FILL_KEY_TO_LABEL.get(self.row().get("bg_fill","gray"),"Neutral gray (YOLO)"))
        ttk.Combobox(ctrl_row,textvariable=self.bg_fill_var,values=list(FILL_LABEL_TO_KEY.keys()),state="readonly",width=18).pack(side="left",padx=(0,8))
        self.confirm_cutout_btn=ttk.Button(ctrl_row,text="Confirm Object",style="Success.TButton",command=self.confirm_cutout,state="disabled")
        self.confirm_cutout_btn.pack(side="left",padx=(0,4))
        self.cancel_cutout_btn=ttk.Button(ctrl_row,text="Cancel",command=self.clear_cutout_preview,state="disabled")
        self.cancel_cutout_btn.pack(side="left",padx=(0,4))
        self.restore_bg_btn=ttk.Button(ctrl_row,text="Restore Original",command=self.restore_background)
        self.restore_bg_btn.pack(side="right")

        # Main workspace: Canvas + Streamlined Right Inspector
        body=ttk.Frame(self.content);body.pack(fill="both",expand=True,pady=(4,0))
        self.canvas=tk.Canvas(body,bg="#d8dee4",highlightthickness=1,highlightbackground="#c2cbd4",cursor="crosshair")
        self.canvas.pack(side="left",fill="both",expand=True)

        right_outer=ttk.Frame(body,width=274,padding=(14,0,0));right_outer.pack(side="right",fill="y");right_outer.pack_propagate(False)
        # Pinned footer for Review & Next (always visible, no hidden tab)
        footer=ttk.Frame(right_outer,padding=(0,8,0,0));footer.pack(side="bottom",fill="x")
        ttk.Separator(footer,orient="horizontal").pack(fill="x",pady=(0,8))
        done_row=ttk.Frame(footer);done_row.pack(fill="x",pady=(0,6))
        ttk.Label(done_row,text="Done labeling",font=("Segoe UI",10,"bold")).pack(side="left")
        self.finished_var=tk.IntVar(value=int(self.row()["status"] in {"approved","negative"}))
        self.finished_slider=tk.Scale(done_row,from_=0,to=1,resolution=1,orient="horizontal",showvalue=False,
                                     length=72,sliderlength=32,variable=self.finished_var,command=self.finish_image,
                                     bg="#f4f6f8",highlightthickness=0,troughcolor="#cfd8e2",bd=1,takefocus=True)
        self.finished_slider.pack(side="right")
        self.finished_slider._help=Tooltip(self.finished_slider,"Slide right after checking every visible target. Slide left to resume editing.")
        ttk.Button(footer,text="Save & Next →",style="Primary.TButton",command=self.save_and_next).pack(fill="x",pady=(0,4))
        neg_row=ttk.Frame(footer);neg_row.pack(fill="x")
        ttk.Button(neg_row,text="Mark reviewed negative",command=lambda:self.review(True)).pack(side="left",fill="x",expand=True,padx=(0,3))
        ttk.Button(neg_row,text="Flag",command=self.flag,padding=(8,5)).pack(side="right")

        # Inspector body
        right=ttk.Frame(right_outer);right.pack(side="top",fill="both",expand=True)
        self.class_var=tk.StringVar(value=self.project.data["classes"][0])
        cls_hdr=ttk.Frame(right);cls_hdr.pack(fill="x")
        ttk.Label(cls_hdr,text="Object class",font=("Segoe UI",10,"bold")).pack(side="left")
        ttk.Label(cls_hdr,text="Keys 1–9",style="Sub.TLabel",font=("Segoe UI",9)).pack(side="right")
        self.classes=ttk.Combobox(right,textvariable=self.class_var,values=self.project.data["classes"],state="readonly")
        self.classes.pack(fill="x",pady=(4,8));self.classes.bind("<<ComboboxSelected>>",self.reclassify)

        ttk.Label(right,text="Objects on image",font=("Segoe UI",10,"bold")).pack(anchor="w")
        self.object_list=tk.Listbox(right,height=5,exportselection=False,relief="solid",bd=1,bg="white",selectbackground="#1e5a8a")
        self.object_list.pack(fill="x",pady=(4,4));self.object_list.bind("<<ListboxSelect>>",self.select_object)
        obj_btns=ttk.Frame(right);obj_btns.pack(fill="x",pady=(0,4))
        for lbl,cmd in [("Duplicate",self.duplicate_box),("Delete",self.delete_box),("Coords…",self.numeric_box)]:
            ttk.Button(obj_btns,text=lbl,command=cmd,padding=(6,3)).pack(side="left",fill="x",expand=True,padx=(0,3))
        flags_row=ttk.Frame(right);flags_row.pack(fill="x",pady=(0,6))
        self.occluded=tk.BooleanVar();self.difficult=tk.BooleanVar()
        ttk.Checkbutton(flags_row,text="Occluded",variable=self.occluded,command=self.object_flags).pack(side="left")
        ttk.Checkbutton(flags_row,text="Difficult",variable=self.difficult,command=self.object_flags).pack(side="right")

        ttk.Separator(right,orient="horizontal").pack(fill="x",pady=6)
        ttk.Label(right,text="Image info & split",font=("Segoe UI",10,"bold")).pack(anchor="w",pady=(0,4))
        g_row=ttk.Frame(right);g_row.pack(fill="x",pady=2)
        ttk.Label(g_row,text="Group",width=7).pack(side="left")
        self.group_var=tk.StringVar(value=self.row()["group"]);ttk.Entry(g_row,textvariable=self.group_var).pack(side="left",fill="x",expand=True)
        s_row=ttk.Frame(right);s_row.pack(fill="x",pady=2)
        ttk.Label(s_row,text="Split",width=7).pack(side="left")
        self.split_var=tk.StringVar(value=self.row()["split"])
        ttk.Combobox(s_row,textvariable=self.split_var,values=["train","val","test"],state="readonly").pack(side="left",fill="x",expand=True)
        n_row=ttk.Frame(right);n_row.pack(fill="x",pady=2)
        ttk.Label(n_row,text="Note",width=7).pack(side="left")
        self.note_var=tk.StringVar(value=self.row().get("note",""));ttk.Entry(n_row,textvariable=self.note_var).pack(side="left",fill="x",expand=True)
        info_btns=ttk.Frame(right);info_btns.pack(fill="x",pady=(6,4))
        ttk.Button(info_btns,text="Save info",command=self.save_attributes,padding=(6,4)).pack(side="left",fill="x",expand=True,padx=(0,3))
        ttk.Button(info_btns,text="Suggest labels…",command=self.start_suggestions,padding=(6,4)).pack(side="right",fill="x",expand=True)

        ttk.Label(right,text="Display brightness (preview only)",style="Sub.TLabel",font=("Segoe UI",9)).pack(anchor="w",pady=(6,0))
        self.brightness=tk.DoubleVar(value=1)
        ttk.Scale(right,from_=.4,to=1.8,variable=self.brightness,command=lambda v:self.draw()).pack(fill="x")

        self.image_info=tk.StringVar()
        ttk.Label(self.content,textvariable=self.image_info,style="Sub.TLabel").pack(anchor="w",pady=(6,0))
        self.canvas.bind("<ButtonPress-1>",self.press);self.canvas.bind("<B1-Motion>",self.motion);self.canvas.bind("<ButtonRelease-1>",self.release)
        self.canvas.bind("<MouseWheel>",self.wheel)
        self.canvas.bind("<ButtonPress-2>",lambda e:setattr(self,"pan_last",(e.x,e.y)))
        self.canvas.bind("<B2-Motion>",self.pan)
        self.canvas.bind("<Configure>",lambda e:self.after_idle(self.fit) if self.page=="Annotate" else None)
        self.raw_image=Image.open(self.project.image_path(self.row())).convert("RGB")
        self.clean_image=self.project.clean_source_image(self.row())
        self.selected=None
        self.set_tool_mode(self.tool_mode,redraw=False)
        self.set_refine_mode("pick")
        self.after_idle(self.fit)

    def set_tool_mode(self,mode,redraw=True):
        self.tool_mode=mode
        self.refine_mode="pick"
        self.clear_cutout_preview(redraw=False)
        cursors={"box":"crosshair","select":"arrow","auto_erase":"tcross","freehand":"pencil"}
        if hasattr(self,"canvas") and self.canvas.winfo_exists():
            self.canvas.config(cursor=cursors.get(mode,"crosshair"))
        for k,btn in getattr(self,"tool_buttons",{}).items():
            if btn.winfo_exists():
                btn.config(style="ActiveTool.TButton" if k==mode else "Tool.TButton")
        self.update_cutout_bar()
        if redraw:self.draw()

    def set_refine_mode(self,mode):
        self.refine_mode=mode
        for k,btn in getattr(self,"refine_buttons",{}).items():
            if btn.winfo_exists():
                btn.config(style="ActiveTool.TButton" if k==mode else "Tool.TButton")
        if hasattr(self,"canvas") and self.canvas.winfo_exists() and self.tool_mode in {"auto_erase","freehand"}:
            self.canvas.config(cursor="circle" if mode!="pick" else ("tcross" if self.tool_mode=="auto_erase" else "pencil"))

    def update_cutout_bar(self):
        if self.page!="Annotate" or not hasattr(self,"cutout_bar") or not self.cutout_bar.winfo_exists():return
        row=self.row()
        erased=bool(row and row.get("bg_erased"))
        show_bar=self.tool_mode in {"auto_erase","freehand"} or erased
        if show_bar:
            if not self.cutout_bar.winfo_ismapped():
                self.cutout_bar.pack(fill="x",pady=(0,6),before=self.canvas.master)
        else:
            self.cutout_bar.pack_forget()
        if self.tool_mode=="auto_erase":
            self.cutout_hint.set("Auto Erase: click any object to extract its shape and ignore the background. Adjust Sensitivity or refine with +Keep/-Erase, then press Enter.")
        elif self.tool_mode=="freehand":
            self.cutout_hint.set("Freehand Keep: click and drag around the object you want to keep. Release to preview, refine if needed, then press Enter.")
        elif erased:
            self.cutout_hint.set("Background has been erased on this training image copy. Your original photo is preserved untouched.")
        self.bg_status_label.config(text="● Background Erased" if erased else "",foreground="#1f7a4c" if erased else "#44515e")
        has_preview=self.cutout_mask is not None and self.cutout_xyxy is not None
        self.confirm_cutout_btn.config(state="normal" if has_preview else "disabled")
        self.cancel_cutout_btn.config(state="normal" if has_preview else "disabled")
        self.restore_bg_btn.config(state="normal" if erased else "disabled")

    def clear_cutout_preview(self,redraw=True):
        self.cutout_mask=None
        self.cutout_polygon=[]
        self.cutout_xyxy=None
        self.cutout_seed=None
        self.cutout_fg_strokes=[]
        self.cutout_bg_strokes=[]
        self.freehand_points=[]
        self.update_cutout_bar()
        if redraw and self.page=="Annotate":self.draw()

    def schedule_tolerance_update(self,value=None):
        if self.cutout_seed is None or self.tool_mode!="auto_erase":return
        if self.tol_pending:self.after_cancel(self.tol_pending)
        self.tol_pending=self.after(60,self.run_auto_pick_preview)

    def run_auto_pick_preview(self):
        self.tol_pending=None
        if self.cutout_seed is None or self.clean_image is None:return
        self.config(cursor="watch");self.update_idletasks()
        try:
            mask,poly,xyxy=auto_pick_mask(self.clean_image,self.cutout_seed,tolerance=self.cutout_tol.get(),
                                          fg_strokes=self.cutout_fg_strokes,bg_strokes=self.cutout_bg_strokes)
            self.cutout_mask,self.cutout_polygon,self.cutout_xyxy=mask,poly,xyxy
        finally:
            self.config(cursor="")
        self.update_cutout_bar()
        self.draw()

    def confirm_cutout(self):
        if self.page!="Annotate" or self.cutout_mask is None or self.cutout_xyxy is None:return
        row=self.row()
        boxes=copy.deepcopy(row["boxes"])
        new_box={"class":self.project.data["classes"].index(self.class_var.get()),
                 "xyxy":self.cutout_xyxy,"polygon":self.cutout_polygon,
                 "source":self.tool_mode,"occluded":False,"difficult":False}
        boxes.append(new_box)
        if self.erase_bg_var.get():
            fill_key=FILL_LABEL_TO_KEY.get(self.bg_fill_var.get(),"gray")
            self.project.apply_cutout_background(row,self.cutout_mask,fill_mode=fill_key,boxes=boxes,merge_existing=True)
            self.raw_image=Image.open(self.project.image_path(row)).convert("RGB")
            self.status.set("Object kept and background erased (original photo preserved).")
        else:
            self.project.set_boxes(row,boxes)
            self.status.set("Object shape added with tight YOLO bounding box.")
        self.selected=len(boxes)-1
        self.clear_cutout_preview(redraw=False)
        self.draw()

    def restore_background(self):
        if self.page!="Annotate" or not self.row():return
        self.project.restore_original_background(self.row())
        self.raw_image=Image.open(self.project.image_path(self.row())).convert("RGB")
        self.clear_cutout_preview(redraw=False)
        self.status.set("Original background restored.")
        self.draw()

    def save_and_next(self):
        if self.page!="Annotate" or not self.row():return
        self.save_attributes()
        if self.row()["boxes"] and self.row()["status"] not in {"approved","negative"}:
            self.project.approve(self.row(),False)
        self.navigate(1)

    def navigate(self,delta):
        self.save_attributes()
        self.index=(self.index+delta)%len(self.project.data["images"])
        self.show("Annotate")

    def save_attributes(self):
        if self.page!="Annotate" or not self.row():return
        row=self.row()
        group=self.group_var.get().strip() or "ungrouped"
        if group!=row["group"]:row.pop("source_capture_group",None)
        row.update(group=self.group_var.get().strip() or "ungrouped",split=self.split_var.get(),note=self.note_var.get())
        self.project.save()

    def review(self,negative):
        self.save_attributes();self.project.approve(self.row(),negative);self.update_objects()

    def finish_image(self,value):
        finished=bool(int(float(value)))
        current=self.row()["status"] in {"approved","negative"}
        if finished==current:return
        try:
            self.save_attributes()
            self.project.set_finished(self.row(),finished)
        finally:
            self.finished_var.set(int(self.row()["status"] in {"approved","negative"}))
        self.update_objects()

    def flag(self):
        self.row()["status"]="flagged";self.project.save("Flagged image");self.update_objects()

    def fit(self):
        if self.page!="Annotate" or not self.raw_image or not hasattr(self,"canvas") or not self.canvas.winfo_exists():return
        w,h=self.canvas.winfo_width(),self.canvas.winfo_height()
        self.scale=min(max(w-28,10)/self.raw_image.width,max(h-28,10)/self.raw_image.height)
        self.offset=[(w-self.raw_image.width*self.scale)/2,(h-self.raw_image.height*self.scale)/2]
        self.draw()

    def draw(self):
        if self.page!="Annotate" or not self.raw_image:return
        c=self.canvas;c.delete("all")
        w,h=max(1,int(self.raw_image.width*self.scale)),max(1,int(self.raw_image.height*self.scale))
        if w*h>60_000_000:return
        # Show clean source image when actively previewing a cutout so user sees full object context
        source_img=self.clean_image if (self.cutout_mask is not None and self.clean_image is not None) else self.raw_image
        image=source_img.resize((w,h),Image.Resampling.BILINEAR)
        if hasattr(self,"brightness"):image=ImageEnhance.Brightness(image).enhance(self.brightness.get())
        if self.cutout_mask is not None:
            m_small=self.cutout_mask.resize((w,h),Image.Resampling.NEAREST)
            dimmed=ImageEnhance.Brightness(image).enhance(0.32)
            image=Image.composite(image,dimmed,m_small)
        self.photo=ImageTk.PhotoImage(image)
        c.create_image(*self.offset,image=self.photo,anchor="nw")
        if self.grid_on:
            for i in range(1,8):
                x=self.offset[0]+w*i/8;y=self.offset[1]+h*i/8
                c.create_line(x,self.offset[1],x,self.offset[1]+h,fill="#9babb4",dash=(2,5))
                c.create_line(self.offset[0],y,self.offset[0]+w,y,fill="#9babb4",dash=(2,5))
        boxes=self.draft if getattr(self,"dragging",False) else self.row()["boxes"]
        for i,b in enumerate(boxes):
            l,t,r,bottom=self.to_canvas(b["xyxy"]);color=COLORS[b["class"]%len(COLORS)]
            if b.get("polygon") and len(b["polygon"])>=3:
                flat=[]
                for px,py in b["polygon"]:
                    flat.extend([self.offset[0]+px*self.raw_image.width*self.scale,
                                 self.offset[1]+py*self.raw_image.height*self.scale])
                c.create_polygon(*flat,outline=color,fill="",width=2,dash=(4,3))
            c.create_rectangle(l,t,r,bottom,outline=color,width=3 if i==self.selected else 2)
            c.create_rectangle(l,t-21,l+max(70,len(self.project.data["classes"][b["class"]])*7),t,fill=color,outline=color)
            c.create_text(l+4,t-11,text=self.project.data["classes"][b["class"]],anchor="w",fill="white",font=("Segoe UI",9))
            if i==self.selected:
                for x,y in [(l,t),(r,t),(l,bottom),(r,bottom)]:
                    c.create_rectangle(x-4,y-4,x+4,y+4,fill="white",outline=color)
        # Draw active cutout preview overlay
        if self.cutout_polygon and len(self.cutout_polygon)>=3:
            flat=[]
            for px,py in self.cutout_polygon:
                flat.extend([self.offset[0]+px*self.raw_image.width*self.scale,
                             self.offset[1]+py*self.raw_image.height*self.scale])
            c.create_polygon(*flat,outline="#22e58a",fill="",width=2)
        if self.cutout_xyxy:
            l,t,r,bottom=self.to_canvas(self.cutout_xyxy)
            c.create_rectangle(l,t,r,bottom,outline="#22e58a",width=2,dash=(6,4))
        # Draw live freehand stroke while dragging
        if len(self.freehand_points)>=2:
            flat=[]
            for px,py in self.freehand_points:
                flat.extend([self.offset[0]+px*self.raw_image.width*self.scale,
                             self.offset[1]+py*self.raw_image.height*self.scale])
            c.create_line(*flat,fill="#22e58a",width=3,smooth=True)
        self.update_objects()

    def update_objects(self):
        if self.page!="Annotate" or not self.row():return
        self.object_list.delete(0,"end")
        for i,b in enumerate(self.row()["boxes"]):
            tag=" [cutout]" if b.get("source") in {"auto_erase","freehand"} else ""
            self.object_list.insert("end",f'{i+1}. {self.project.data["classes"][b["class"]]}{tag}')
        if self.selected is not None and self.selected<len(self.row()["boxes"]):
            self.object_list.selection_set(self.selected)
            b=self.row()["boxes"][self.selected]
            self.occluded.set(b.get("occluded",False));self.difficult.set(b.get("difficult",False))
        r=self.row()
        self.finished_var.set(int(r["status"] in {"approved","negative"}))
        bg_note="   ·   BG ERASED" if r.get("bg_erased") else ""
        self.image_info.set(f'{self.index+1} / {len(self.project.data["images"])}   {r["name"]}   {r["width"]} × {r["height"]}   {r["status"].upper()}   {len(r["boxes"])} objects{bg_note}')

    def to_canvas(self,box):
        return [self.offset[i%2]+v*(self.raw_image.width if i%2==0 else self.raw_image.height)*self.scale for i,v in enumerate(box)]

    def point(self,x,y):
        return [min(1,max(0,(x-self.offset[0])/(self.raw_image.width*self.scale))),
                min(1,max(0,(y-self.offset[1])/(self.raw_image.height*self.scale)))]

    def press(self,e):
        pt=self.point(e.x,e.y)
        if self.tool_mode=="auto_erase":
            if self.refine_mode in {"keep_brush","erase_brush"} and self.cutout_mask is not None:
                self.brush_points=[tuple(pt)]
                self.dragging=True;self.drag_mode="brush"
                return
            self.cutout_seed=tuple(pt)
            self.cutout_fg_strokes=[];self.cutout_bg_strokes=[]
            self.run_auto_pick_preview()
            return
        if self.tool_mode=="freehand":
            if self.refine_mode in {"keep_brush","erase_brush"} and self.cutout_mask is not None:
                self.brush_points=[tuple(pt)]
                self.dragging=True;self.drag_mode="brush"
                return
            self.clear_cutout_preview(redraw=False)
            self.freehand_points=[tuple(pt)]
            self.dragging=True;self.drag_mode="freehand"
            self.draw()
            return
        self.start_point=pt;self.draft=copy.deepcopy(self.row()["boxes"])
        self.selected=None;self.drag_mode="draw";self.corner=None
        for i in (range(len(self.draft)-1,-1,-1) if self.tool_mode=="select" else []):
            l,t,r,b=self.to_canvas(self.draft[i]["xyxy"])
            corners=[(l,t),(r,t),(l,b),(r,b)]
            for j,(x,y) in enumerate(corners):
                if abs(e.x-x)<9 and abs(e.y-y)<9:
                    self.selected=i;self.drag_mode="resize";self.corner=j;break
            if self.selected is not None:break
            if l<=e.x<=r and t<=e.y<=b:
                self.selected=i;self.drag_mode="move";break
        self.dragging=True
        if self.selected is None:
            if self.tool_mode=="select":
                self.dragging=False;self.draw();return
            self.draft.append({"class":self.project.data["classes"].index(self.class_var.get()),
                               "xyxy":self.start_point*2,"occluded":False,"difficult":False})
            self.selected=len(self.draft)-1
        self.original_box=self.draft[self.selected]["xyxy"][:]
        self.draw()

    def motion(self,e):
        if not getattr(self,"dragging",False):return
        pt=self.point(e.x,e.y)
        if self.drag_mode=="freehand":
            self.freehand_points.append(tuple(pt))
            self.draw()
            return
        if self.drag_mode=="brush":
            self.brush_points.append(tuple(pt))
            if self.cutout_mask is not None:
                radius=max(6,int(round(16/max(self.scale,0.25))))
                mask,poly,xyxy=paint_mask(self.cutout_mask,self.brush_points[-2:],radius_px=radius,keep=(self.refine_mode=="keep_brush"))
                self.cutout_mask,self.cutout_polygon,self.cutout_xyxy=mask,poly,xyxy
                self.draw()
            return
        x,y=pt;sx,sy=self.start_point
        l,t,r,b=self.original_box
        if self.drag_mode=="draw":box=[min(x,sx),min(y,sy),max(x,sx),max(y,sy)]
        elif self.drag_mode=="move":
            dx=max(-l,min(1-r,x-sx));dy=max(-t,min(1-b,y-sy));box=[l+dx,t+dy,r+dx,b+dy]
        else:
            if self.corner in (0,2):l=x
            else:r=x
            if self.corner in (0,1):t=y
            else:b=y
            box=[min(l,r),min(t,b),max(l,r),max(t,b)]
        self.draft[self.selected]["xyxy"]=box;self.draw()

    def release(self,e):
        if not getattr(self,"dragging",False):return
        self.dragging=False
        if self.drag_mode=="freehand":
            pts=self.freehand_points[:]
            self.freehand_points=[]
            if len(pts)>=3 and self.clean_image is not None:
                mask,poly,xyxy=freehand_mask(self.clean_image.size,pts)
                self.cutout_mask,self.cutout_polygon,self.cutout_xyxy=mask,poly,xyxy
            self.update_cutout_bar()
            self.draw()
            return
        if self.drag_mode=="brush":
            self.brush_points=[]
            self.update_cutout_bar()
            self.draw()
            return
        self.draft=[b for b in self.draft if (b["xyxy"][2]-b["xyxy"][0])*self.raw_image.width>=2 and (b["xyxy"][3]-b["xyxy"][1])*self.raw_image.height>=2]
        if self.draft!=self.row()["boxes"]:self.project.set_boxes(self.row(),self.draft)
        if self.selected is not None and self.selected>=len(self.row()["boxes"]):self.selected=None
        self.draw()

    def wheel(self,e):
        if not self.raw_image:return
        factor=1.15 if e.delta>0 else 1/1.15
        new=max(.05,min(8,self.scale*factor));factor=new/self.scale
        self.offset=[e.x-(e.x-self.offset[0])*factor,e.y-(e.y-self.offset[1])*factor]
        self.scale=new;self.draw()

    def pan(self,e):
        if not hasattr(self,"pan_last"):self.pan_last=(e.x,e.y);return
        x,y=self.pan_last;self.offset[0]+=e.x-x;self.offset[1]+=e.y-y;self.pan_last=(e.x,e.y);self.draw()

    def toggle_grid(self):
        self.grid_on=not self.grid_on;self.draw()

    def select_object(self,e=None):
        selected=self.object_list.curselection()
        if selected:
            self.selected=selected[0]
            self.class_var.set(self.project.data["classes"][self.row()["boxes"][self.selected]["class"]]);self.draw()

    def reclassify(self,e=None):
        if self.selected is not None:
            boxes=copy.deepcopy(self.row()["boxes"]);boxes[self.selected]["class"]=self.project.data["classes"].index(self.class_var.get())
            self.project.set_boxes(self.row(),boxes);self.draw()

    def object_flags(self):
        if self.selected is None:return
        boxes=copy.deepcopy(self.row()["boxes"])
        boxes[self.selected].update(occluded=self.occluded.get(),difficult=self.difficult.get())
        self.project.set_boxes(self.row(),boxes);self.draw()

    def delete_box(self):
        if self.page!="Annotate" or self.selected is None:return
        boxes=copy.deepcopy(self.row()["boxes"]);boxes.pop(self.selected);self.selected=None
        self.project.set_boxes(self.row(),boxes);self.draw()

    def duplicate_box(self):
        if self.selected is None:return
        boxes=copy.deepcopy(self.row()["boxes"]);b=copy.deepcopy(boxes[self.selected])
        l,t,r,bottom=b["xyxy"];dx=min(.02,1-r);dy=min(.02,1-bottom)
        b["xyxy"]=[l+dx,t+dy,r+dx,bottom+dy];boxes.append(b)
        self.project.set_boxes(self.row(),boxes);self.selected=len(boxes)-1;self.draw()

    def numeric_box(self):
        if self.selected is None:raise UserError("Select an object box first.")
        b=self.row()["boxes"][self.selected]
        value=simpledialog.askstring("Box coordinates","Normalized x1, y1, x2, y2 (0 to 1)",initialvalue=", ".join(f"{v:.5f}" for v in b["xyxy"]),parent=self)
        if value is None:return
        coords=[float(v) for v in value.split(",")]
        if len(coords)!=4 or not all(0<=v<=1 for v in coords) or not(coords[0]<coords[2] and coords[1]<coords[3]):
            raise UserError("Enter four valid increasing normalized coordinates.")
        boxes=copy.deepcopy(self.row()["boxes"]);boxes[self.selected]["xyxy"]=coords
        self.project.set_boxes(self.row(),boxes);self.draw()

    def undo(self,redo=False):
        if not self.project or self.entry_focused():return
        self.project.undo(redo)
        if self.page in {"Annotate","Dataset","Library"}:self.show(self.page)

    def entry_focused(self):
        return isinstance(self.focus_get(),(tk.Entry,ttk.Entry,tk.Text,ttk.Combobox))

    def delete_key(self,e):
        if not self.entry_focused():self.delete_box()

    def return_key(self,e):
        if self.page=="Annotate" and not self.entry_focused() and self.cutout_mask is not None:
            self.confirm_cutout()

    def escape_key(self,e):
        if self.page=="Annotate" and self.cutout_mask is not None:
            self.clear_cutout_preview()

    def arrow_nav(self,delta):
        if self.page=="Annotate" and not self.entry_focused() and self.project and self.project.data["images"]:
            self.navigate(delta)

    def shortcut(self,e):
        if self.page!="Annotate" or self.entry_focused() or not e.char:return
        ch=e.char.lower()
        if ch in "123456789":
            i=int(ch)-1
            if i<len(self.project.data["classes"]):self.class_var.set(self.project.data["classes"][i]);self.reclassify()
        elif ch=="b":self.set_tool_mode("box")
        elif ch=="v":self.set_tool_mode("select")
        elif ch=="w":self.set_tool_mode("auto_erase")
        elif ch=="l":self.set_tool_mode("freehand")
        elif ch=="a":self.navigate(-1)
        elif ch=="d":self.navigate(1)

    def start_suggestions(self):
        file=filedialog.askopenfilename(title="Compatible local detector checkpoint",filetypes=[("YOLO checkpoint","*.pt")])
        if file:
            self.launch("suggest",{"checkpoint":file,"project":str(self.project.folder),"device":"0","imgsz":512})

    def dataset_page(self):
        self.title_block("Dataset preparation","Review labels, choose dataset percentages, and freeze a reproducible dataset.")
        if not self.require_project():return
        row=ttk.Frame(self.content);row.pack(fill="x")
        for label,cmd in [("Import images…",self.import_photos),("Import YOLO labels…",self.import_labels),
                          ("Import COCO boxes…",self.import_coco),("Edit classes…",self.edit_classes),
                          ("Export COCO…",self.export_coco)]:
            ttk.Button(row,text=label,command=cmd).pack(side="left",padx=(0,6))
        ttk.Button(self.content,text="Inspect / import YOLO dataset YAML…",command=self.inspect_dataset).pack(anchor="w",pady=8)
        split_panel=ttk.LabelFrame(self.content,text="Dataset split",padding=(12,8));split_panel.pack(fill="x",pady=(4,0))
        reviewed=sum(image["status"] in {"approved","negative"} for image in self.project.data["images"])
        ttk.Label(split_panel,text=f"{reviewed} / {len(self.project.data['images'])} images finished. Targets apply to finished images.",
                  style="Sub.TLabel",wraplength=950).pack(anchor="w")
        options=ttk.Frame(split_panel);options.pack(fill="x",pady=(5,0))
        self.split_method=tk.StringVar(value="Keep capture groups" if self.project.data.get("split_mode")=="groups" else "Random photos")
        ttk.Label(options,text="Split method").pack(side="left",padx=(0,8))
        method=ttk.Combobox(options,textvariable=self.split_method,values=["Random photos","Keep capture groups"],state="readonly",width=23)
        method.pack(side="left")
        method.bind("<<ComboboxSelected>>",self.split_method_changed)
        method._help=Tooltip(method,"Random photos shuffles individual photos and creates group names automatically. Keep capture groups allocates complete original capture sessions. Exact duplicate photos stay together in both modes.")
        sliders=ttk.Frame(split_panel);sliders.pack(fill="x",pady=4)
        ratios=self.project.data.get("split_ratios",{"train":34,"val":33,"test":33})
        self.ratio_vars={key:tk.IntVar(value=ratios[key]) for key in ("train","val","test")}
        self.adjusting_ratios=False
        for key,label in (("train","Training"),("val","Validation"),("test","Test")):
            cell=ttk.Frame(sliders);cell.pack(side="left",fill="x",expand=True,padx=(0,12))
            heading=ttk.Frame(cell);heading.pack(fill="x")
            ttk.Label(heading,text=label).pack(side="left")
            ttk.Label(heading,text="%").pack(side="right")
            ttk.Label(heading,textvariable=self.ratio_vars[key],width=3,anchor="e").pack(side="right")
            scale=tk.Scale(cell,from_=0,to=100,resolution=1,orient="horizontal",showvalue=False,
                           variable=self.ratio_vars[key],command=lambda value,k=key:self.ratio_changed(k,value),
                           bg="#f3f4f5",highlightthickness=0,troughcolor="#dce3e9",bd=1,takefocus=True)
            scale.pack(fill="x")
            scale._help=Tooltip(scale,"Set the target image percentage. Other targets adjust to total 100%. Random photos uses the nearest whole-image counts; exact duplicates stay together.")
        controls=ttk.Frame(split_panel);controls.pack(fill="x")
        ttk.Button(controls,text="Equal thirds",command=self.equal_split).pack(side="left",padx=(0,6))
        ttk.Button(controls,text="Preview balanced split",command=self.preview_split).pack(side="left",padx=(0,6))
        self.apply_split_button=ttk.Button(controls,text="Apply preview",command=self.apply_split,state="disabled")
        self.apply_split_button.pack(side="left",padx=(0,6))
        repairs=ttk.Frame(split_panel);repairs.pack(fill="x",pady=(6,0))
        ttk.Button(repairs,text="Auto-fix split conflicts",command=self.fix_split_conflicts).pack(side="left")
        ttk.Button(repairs,text="Undo split change",command=self.undo_split).pack(side="right")
        self.pending_split=None
        report=self.project.validate()
        self.report_text=tk.Text(self.content,height=5,wrap="word",relief="solid",bd=1,padx=14,pady=12,font=("Segoe UI",10))
        self.report_text.pack(fill="both",expand=True,pady=12)
        self.report_text.insert("1.0",self.format_validation(report))
        self.report_text.config(state="disabled")
        row=ttk.Frame(self.content);row.pack(fill="x")
        ttk.Button(row,text="Refresh validation",command=lambda:self.show("Dataset")).pack(side="left",padx=(0,8))
        ttk.Button(row,text="Freeze YOLO dataset",command=self.freeze,style="Primary.TButton").pack(side="left")
        ttk.Button(row,text="Review images",command=lambda:self.show("Annotate")).pack(side="right")
        self.split_help=ttk.Label(self.content,style="Sub.TLabel",wraplength=800)
        self.split_help.pack(anchor="w",pady=12)
        self.split_method_changed()
        if self.project.data["snapshots"]:
            ttk.Label(self.content,text="Latest snapshot: "+self.project.data["snapshots"][-1]["path"],style="Sub.TLabel",wraplength=1000).pack(anchor="w")

    def format_validation(self,report):
        counts=report["counts"]
        lines=[f"Finished images — Training {counts.get('train',0)}    Validation {counts.get('val',0)}    Test {counts.get('test',0)}",""]
        if report["errors"]:
            lines.append("Resolve before freezing")
            for error in report["errors"]:
                if error.startswith("Capture group crosses splits:"):
                    group=error.split(":",1)[1].strip()
                    error=f'Capture group "{group}" is in multiple sets. Auto-fix uses the selected split method.'
                lines.append("• "+error)
        else:lines.append("Dataset checks passed. You can freeze this reviewed dataset.")
        if report["warnings"]:
            lines.extend(["","Review notes"]+["• "+warning for warning in report["warnings"]])
        return "\n".join(lines)

    def ratio_changed(self,key,value):
        if self.adjusting_ratios:return
        self.adjusting_ratios=True
        try:
            minimum={"train":1,"val":1,"test":0}
            others=[name for name in self.ratio_vars if name!=key]
            selected=max(minimum[key],min(int(float(value)),100-sum(minimum[name] for name in others)))
            remainder=100-selected
            weights=[max(0,self.ratio_vars[name].get()-minimum[name]) for name in others]
            free=remainder-sum(minimum[name] for name in others)
            first=round(free*weights[0]/sum(weights)) if sum(weights) else free//2
            self.ratio_vars[key].set(selected)
            self.ratio_vars[others[0]].set(minimum[others[0]]+first)
            self.ratio_vars[others[1]].set(minimum[others[1]]+free-first)
            self.pending_split=None
            self.apply_split_button.config(state="disabled")
        finally:self.adjusting_ratios=False

    def equal_split(self):
        for key,value in (("train",34),("val",33),("test",33)):self.ratio_vars[key].set(value)
        self.pending_split=None
        self.apply_split_button.config(state="disabled")

    def split_method_changed(self,event=None):
        self.pending_split=None
        self.apply_split_button.config(state="disabled")
        text=("Random photos generates group names automatically. Photos from one session may appear in different sets."
              if self.split_method.get()=="Random photos" else
              "Keep capture groups uses whole original capture sessions. Assign session names in Library when needed.")
        self.split_help.config(text=text)

    def build_split_plan(self):
        mode="images" if self.split_method.get()=="Random photos" else "groups"
        return plan_balanced_split(self.project,{key:var.get() for key,var in self.ratio_vars.items()},
                                   mode=mode,seed=secrets.randbits(32))

    def split_message(self,plan):
        current=self.project.validate(require_splits=False)["counts"]
        lines=["Proposed split — finished images",""]
        for key,label in (("train","Training"),("val","Validation"),("test","Test")):
            lines.append(f"{label}    {current.get(key,0)} → {plan['counts'][key]}")
        lines.extend(["",f"{plan['changed_images']} image assignments will change."])
        if plan.get("mode")=="images":
            lines.append(f"Automatic photo group names will be saved. Random seed {plan['seed']}.")
        lines.extend(plan["warnings"])
        return "\n".join(lines)

    def preview_split(self):
        self.config(cursor="watch");self.update_idletasks()
        try:self.pending_split=self.build_split_plan()
        except UserError as error:
            self.pending_split=None
            self.apply_split_button.config(state="disabled")
            self.notice(str(error));return
        finally:self.config(cursor="")
        self.report_text.config(state="normal");self.report_text.delete("1.0","end")
        self.report_text.insert("1.0",self.split_message(self.pending_split));self.report_text.config(state="disabled")
        self.apply_split_button.config(state="normal")

    def apply_split(self):
        if not self.pending_split:return
        apply_split_plan(self.project,self.pending_split)
        self.show("Dataset")
        self.status.set("Split saved. Ctrl+Z or Undo split change restores the previous assignments and group names.")

    def undo_split(self):
        self.project.undo()
        self.show("Dataset")

    def fix_split_conflicts(self):
        self.config(cursor="watch");self.update_idletasks()
        try:
            plan=self.build_split_plan() if self.split_method.get()=="Random photos" else plan_conflict_fix(self.project)
            if not plan["changed_images"]:
                self.notice("Capture groups and identical images already stay within one set.");return
            apply_split_plan(self.project,plan)
        except UserError as error:
            self.notice(str(error));return
        finally:self.config(cursor="")
        self.show("Dataset")
        counts=plan["counts"]
        details=f"Saved splits — Training {counts['train']}, Validation {counts['val']}, Test {counts['test']}. Undo split change restores the previous assignments and group names."
        if plan["warnings"]:details+="\n\n"+"\n".join(plan["warnings"])
        self.notice(details)

    def import_labels(self):
        folder=filedialog.askdirectory(title="YOLO labels folder (subfolders included)")
        if folder:
            r=self.project.import_yolo(folder)
            msg=f"Labeled {r['labeled']} image(s) ({r['negatives']} empty/negative).\nMissing label files: {r['missing']}."
            if r["errors"]:msg+="\n\nErrors:\n• "+"\n• ".join(r["errors"][:10])
            self.notice(msg);self.show("Dataset")

    def inspect_dataset(self):
        file=filedialog.askopenfilename(title="YOLO detection dataset YAML",filetypes=[("Dataset YAML","*.yaml *.yml")])
        if file:self.launch("inspect_dataset",{"dataset":file,"project":str(self.project.folder)})

    def import_coco(self):
        file=filedialog.askopenfilename(filetypes=[("COCO JSON","*.json")])
        if file:self.project.import_coco(file);self.show("Dataset")

    def export_coco(self):
        file=filedialog.asksaveasfilename(defaultextension=".json",initialfile="annotations.json",filetypes=[("COCO JSON","*.json")])
        if file:self.project.export_coco(file);self.notice("COCO boxes exported. Image paths are relative to the project folder.")

    def freeze(self):
        path=self.project.snapshot();self.notice("Dataset frozen:\n"+str(path));self.show("Dataset")

    def field(self,frame,label,var,choices=None,browse=None):
        row=ttk.Frame(frame);row.pack(fill="x",pady=5)
        ttk.Label(row,text=label,width=23).pack(side="left")
        widget=ttk.Combobox(row,textvariable=var,values=choices,state="readonly") if choices else ttk.Entry(row,textvariable=var)
        widget.pack(side="left",fill="x",expand=True)
        if browse:ttk.Button(row,text="Browse…",command=browse).pack(side="left",padx=(8,0))
        return widget

    def training_form(self,convert=False):
        container=ttk.Frame(self.content);container.pack(fill="both",expand=True)
        scroll=tk.Canvas(container,bg="#f4f6f8",highlightthickness=0)
        bar=ttk.Scrollbar(container,orient="vertical",command=scroll.yview)
        bar.pack(side="right",fill="y");scroll.pack(side="left",fill="both",expand=True)
        scroll.configure(yscrollcommand=bar.set)
        frame=ttk.Frame(scroll,padding=(0,0,12,12))
        inner=scroll.create_window(0,0,anchor="nw",window=frame)
        frame.bind("<Configure>",lambda e:scroll.configure(scrollregion=scroll.bbox("all")))
        scroll.bind("<Configure>",lambda e:scroll.itemconfigure(inner,width=e.width))
        self.bind_mousewheel(scroll)
        base=self.project.folder/"runs" if self.project else self.home/"exports"
        latest=self.project.data["snapshots"][-1]["path"]+"/data.yaml" if self.project and self.project.data["snapshots"] else ""
        self.form={k:tk.StringVar(value=v) for k,v in {
            "checkpoint":str(Path(__file__).resolve().parents[1]/"models"/"yolo11n.pt") if (Path(__file__).resolve().parents[1]/"models"/"yolo11n.pt").exists() else "",
            "dataset":latest,
            "output":str(base/("run-"+time.strftime("%Y%m%d-%H%M%S"))),
            "epochs":"30","batch":"8","imgsz":"512","device":"0",
            "format":"ONNX" if convert else "Both"}.items()}
        def select_file(key,types):
            value=filedialog.askopenfilename(filetypes=types)
            if value:
                self.form[key].set(value)
                if key=="checkpoint" and not convert:self.family.set("Custom checkpoint")

        # Section 1: Input Weights
        in_sec=ttk.LabelFrame(frame,text="1. Input Starting Weights (.pt)" if not convert else "1. Trained YOLO Weights to Convert (.pt)",padding=(14,10))
        in_sec.pack(fill="x",pady=(0,10))
        self.field(in_sec,"Starting base weights (.pt)" if not convert else "Trained YOLO (.pt) file",
                   self.form["checkpoint"],browse=lambda:select_file("checkpoint",[("YOLO Weights","*.pt")]))
        if not convert:
            self.family=tk.StringVar(value="YOLO11");self.model_size=tk.StringVar(value="n")
            self.family.trace_add("write",self.catalog_changed);self.model_size.trace_add("write",self.catalog_changed)
            self.field(in_sec,"YOLO family",self.family,choices=FAMILIES)
            self.field(in_sec,"Model size",self.model_size,choices=list(SIZES))
            model_buttons=ttk.Frame(in_sec);model_buttons.pack(fill="x",pady=4)
            ttk.Button(model_buttons,text="Use selected model",command=self.use_catalog_model).pack(side="left",padx=(0,8))
            ttk.Button(model_buttons,text="Download selected weights",command=self.download_model).pack(side="left")
            ttk.Label(in_sec,text="Pretrained starting point — your newly trained .pt and .onnx files will be saved separately in the Output folder below.",style="Sub.TLabel",wraplength=920).pack(anchor="w",pady=(4,0))

        # Section 2: Training / Export Settings
        cfg_sec=ttk.LabelFrame(frame,text="2. Training Settings" if not convert else "2. Export Settings",padding=(14,10))
        cfg_sec.pack(fill="x",pady=(0,10))
        if not convert:
            self.field(cfg_sec,"Frozen dataset YAML",self.form["dataset"],browse=lambda:select_file("dataset",[("Snapshot YAML","*.yaml")]))
            self.field(cfg_sec,"Epochs",self.form["epochs"])
            self.field(cfg_sec,"Batch size",self.form["batch"])
            self.form["device"].set("0" if self.health_report.get("gpu_ready") else "cpu")
            self.field(cfg_sec,"Device",self.form["device"],choices=["0","cpu"] if self.health_report.get("gpu_ready") else ["cpu"])
        self.field(cfg_sec,"Image size (px)",self.form["imgsz"],choices=["320","512","640"])
        self.field(cfg_sec,"Output format",self.form["format"],choices=["ONNX","Both"] if convert else ["Both","YOLO checkpoint","ONNX"])
        if not convert:
            self.resume=tk.BooleanVar(value=False)
            ttk.Checkbutton(cfg_sec,text="Resume an interrupted last.pt checkpoint (backend restores its run settings)",variable=self.resume).pack(anchor="w",pady=6)

        # Section 3: Clear Output Weight File Locations
        out_sec=ttk.LabelFrame(frame,text="3. Where Your Actual Weight Files Will Be Saved (.pt & .onnx)",padding=(14,10))
        out_sec.pack(fill="x",pady=(0,10))
        self.field(out_sec,"Output folder",self.form["output"],browse=lambda:self.choose_output())
        preview_card=ttk.Frame(out_sec,padding=(12,10),style="Card.TFrame")
        preview_card.pack(fill="x",pady=(6,2))
        ttk.Label(preview_card,text="Output file locations (created when job finishes):",font=("Segoe UI",9,"bold"),style="Card.TLabel").pack(anchor="w")
        self.pt_out_preview=tk.StringVar()
        self.onnx_out_preview=tk.StringVar()
        self.bundle_out_preview=tk.StringVar()
        ttk.Label(preview_card,textvariable=self.pt_out_preview,font=("Consolas",9),style="Card.TLabel",wraplength=920).pack(anchor="w",pady=(4,1))
        ttk.Label(preview_card,textvariable=self.onnx_out_preview,font=("Consolas",9),style="Card.TLabel",wraplength=920).pack(anchor="w",pady=1)
        ttk.Label(preview_card,textvariable=self.bundle_out_preview,font=("Consolas",9),style="CardSub.TLabel",wraplength=920).pack(anchor="w",pady=1)

        def refresh_weight_preview(*_):
            out_dir=Path(self.form["output"].get() or ".")
            fmt=self.form["format"].get()
            if convert:
                self.pt_out_preview.set("YOLO (.pt):   " + (str(out_dir/"model.pt") if fmt=="Both" else "(Source .pt kept unchanged; select 'Both' to copy into output folder)"))
                self.onnx_out_preview.set("ONNX (.onnx): " + str(out_dir/"model.onnx"))
                self.bundle_out_preview.set("Metadata:     " + str(out_dir/"model.json") + "  ·  labels.json  ·  integration-bundle.zip")
            else:
                self.pt_out_preview.set("YOLO (.pt):   " + str(out_dir/"model.pt") + "   (also training/weights/best.pt & last.pt)")
                if fmt in ("ONNX","Both"):
                    self.onnx_out_preview.set("ONNX (.onnx): " + str(out_dir/"export"/"model.onnx"))
                    self.bundle_out_preview.set("Metadata:     " + str(out_dir/"export"/"model.json") + "  ·  labels.json  ·  integration-bundle.zip")
                else:
                    self.onnx_out_preview.set("ONNX (.onnx): (Not exported — switch Output format to 'Both' or 'ONNX' to generate .onnx)")
                    self.bundle_out_preview.set("Tip: You can also export any .pt file later on the Export Weights screen.")

        self.form["output"].trace_add("write",refresh_weight_preview)
        self.form["format"].trace_add("write",refresh_weight_preview)
        refresh_weight_preview()

        action_row=ttk.Frame(frame);action_row.pack(fill="x",pady=(8,4))
        ttk.Label(action_row,text="Training Python: "+self.settings["interpreter"],style="Sub.TLabel",wraplength=680).pack(side="left")
        ttk.Button(action_row,text="Export ONNX Weights" if convert else "Start Local Training",style="Primary.TButton",
                   command=lambda:self.submit_model_job(convert)).pack(side="right")
        if convert:
            ttk.Label(frame,text="Checkpoint-only export verifies ONNX graph & host runtime parity (not dataset accuracy).",style="Sub.TLabel",wraplength=960).pack(anchor="w",pady=4)

    def choose_output(self):
        parent=filedialog.askdirectory(title="Parent folder for a new export/run")
        if parent:self.form["output"].set(str(Path(parent)/("run-"+time.strftime("%Y%m%d-%H%M%S"))))

    def train_page(self):
        self.title_block("Train locally","Fine-tune a YOLO detector on your frozen dataset and save ready-to-use .pt and .onnx weight files.")
        if not self.require_project():return
        self.training_form()

    def convert_page(self):
        self.title_block("Export weights (.pt → .onnx)","Convert any trained YOLO detection .pt weight file into a validated ONNX (.onnx) model without retraining.")
        self.training_form(True)

    def submit_model_job(self,convert):
        cfg={k:v.get() for k,v in self.form.items()}
        if not Path(cfg["checkpoint"]).is_file() or Path(cfg["checkpoint"]).suffix.lower()!=".pt":
            raise UserError("Select an existing .pt weight file. Label TXT/YAML files belong in Dataset.")
        for key in (["imgsz"] if convert else ["epochs","batch","imgsz"]):
            if not cfg[key].isdigit() or int(cfg[key])<1:raise UserError(key+" must be a positive integer.")
        if not convert:
            if not Path(cfg["dataset"]).is_file():raise UserError("Freeze a dataset in Dataset, then select its data.yaml.")
            cfg["resume"]=self.resume.get()
            cfg["family"]=self.family.get();cfg["model_size"]=self.model_size.get()
        self.launch("export" if convert else "train",cfg)

    def launch(self,action,config):
        if not self.ready and action not in {"environment","install_environment"}:
            self.show("Setup");raise UserError("Complete the dependency check before starting a worker.")
        self.save_project()
        job=self.jobs.start(self.settings["interpreter"],action,config)
        self.last_job=job["id"];self.show("Jobs")
        self.status.set("Worker started: "+action+"  ·  "+job["id"])

    def jobs_page(self):
        self.title_block("Jobs & Output Weight Files","Track worker jobs and directly access your trained YOLO (.pt) and ONNX (.onnx) weight files.")
        self.job_tree=ttk.Treeview(self.content,columns=("id","action","status","started"),show="headings",height=6)
        for c,w in [("id",140),("action",130),("status",100),("started",220)]:
            self.job_tree.heading(c,text=c.title());self.job_tree.column(c,width=w)
        self.job_tree.pack(fill="x")
        self.job_tree.bind("<<TreeviewSelect>>",lambda e:self.render_job())
        row=ttk.Frame(self.content);row.pack(fill="x",pady=8)
        ttk.Button(row,text="Refresh",command=self.refresh_jobs).pack(side="left",padx=(0,6))
        ttk.Button(row,text="Stop active worker",command=self.stop_job).pack(side="left",padx=(0,6))
        ttk.Button(row,text="Apply reviewed suggestions…",command=self.apply_suggestions).pack(side="left",padx=(0,6))
        ttk.Button(row,text="Import inspected dataset",command=self.apply_dataset).pack(side="left")
        ttk.Button(row,text="Open output folder",command=self.open_job_output).pack(side="right")
        # Dedicated Weight Files Panel for train / export jobs
        self.weights_panel=ttk.LabelFrame(self.content,text="Your Weight Files (.pt & .onnx)",padding=(12,8))
        self.job_log=tk.Text(self.content,wrap="word",font=("Consolas",10),bg="#ffffff",fg="#1b242d",padx=12,pady=12)
        self.job_log.pack(fill="both",expand=True)
        self.refresh_jobs()

    def extract_job_weights(self,job):
        """Return list of (label, path, testable) tuples for a completed train/export job."""
        if not job or job.get("status")!="completed":return []
        res=job.get("result",{}) or {}
        items=[]
        if res.get("checkpoint"):
            items.append(("YOLO Weights (.pt)",res["checkpoint"],True))
        if isinstance(res.get("export"),dict):
            if res["export"].get("onnx"):
                items.append(("ONNX Model (.onnx)",res["export"]["onnx"],True))
            if res["export"].get("bundle"):
                items.append(("Integration Bundle (.zip)",res["export"]["bundle"],False))
        if res.get("onnx"):
            items.append(("ONNX Model (.onnx)",res["onnx"],True))
        if res.get("bundle"):
            items.append(("Integration Bundle (.zip)",res["bundle"],False))
        return items

    def open_in_live_test(self,model_path):
        p=Path(model_path)
        contract=p.with_suffix(".json")
        saved=self.settings.get("live_test",{})
        saved["model"]=str(p)
        saved["contract"]=str(contract) if contract.exists() else ""
        self.settings["live_test"]=saved
        write(self.home/"settings.json",self.settings)
        self.show("Live test")

    def render_weights_panel(self,job):
        if not hasattr(self,"weights_panel") or not self.weights_panel.winfo_exists():return
        for child in self.weights_panel.winfo_children():child.destroy()
        items=self.extract_job_weights(job)
        if not items:
            self.weights_panel.pack_forget()
            return
        if not self.weights_panel.winfo_ismapped():
            self.weights_panel.pack(fill="x",pady=(0,8),before=self.job_log)
        for label,path,testable in items:
            r=ttk.Frame(self.weights_panel);r.pack(fill="x",pady=3)
            ttk.Label(r,text=label,font=("Segoe UI",9,"bold"),width=24).pack(side="left")
            ent=ttk.Entry(r,font=("Consolas",9))
            ent.insert(0,path);ent.config(state="readonly")
            ent.pack(side="left",fill="x",expand=True,padx=(4,8))
            ttk.Button(r,text="Reveal in Explorer",padding=(8,3),command=lambda p=path:self.reveal_file(p)).pack(side="left",padx=(0,4))
            ttk.Button(r,text="Copy Path",padding=(8,3),command=lambda p=path,l=label:self.copy_text(p,l)).pack(side="left",padx=(0,4))
            if testable:
                ttk.Button(r,text="Open in Live Test",padding=(8,3),style="Primary.TButton",command=lambda p=path:self.open_in_live_test(p)).pack(side="left")
        attach_tree(self.weights_panel)

    def refresh_jobs(self):
        if self.page!="Jobs":return
        selected=self.job_tree.selection()
        self.job_tree.delete(*self.job_tree.get_children())
        for j in self.jobs.list():
            self.job_tree.insert("","end",iid=j["id"],values=(j["id"],j["action"],j["status"],j["started"]))
        wanted=selected[0] if selected else self.last_job
        if wanted and self.job_tree.exists(wanted):self.job_tree.selection_set(wanted)
        self.render_job()

    def selected_job(self):
        if self.page!="Jobs":return None
        ids=self.job_tree.selection()
        return read(self.jobs.folder/(ids[0]+".json")) if ids else None

    def render_job(self):
        job=self.selected_job()
        self.render_weights_panel(job)
        if not job:return
        log=Path(job["log"]).read_text(encoding="utf-8",errors="replace") if Path(job["log"]).exists() else ""
        position=self.job_log.yview()
        self.job_log.config(state="normal");self.job_log.delete("1.0","end")
        self.job_log.insert("1.0",json.dumps(job.get("result",{}),indent=2)+"\n\n"+log[-100000:])
        self.job_log.config(state="disabled")
        if position and position[1]<.98:self.job_log.yview_moveto(position[0])
        else:self.job_log.see("end")

    def stop_job(self):
        if self.jobs.active and messagebox.askyesno("Stop worker","Stop the active worker? Completed checkpoints are kept. The current epoch may be lost.",parent=self):
            self.jobs.stop();self.status.set("Stop requested")

    def open_job_output(self):
        job=self.selected_job()
        if job:self.open_folder(job["config"].get("output",self.jobs.folder))

    def apply_suggestions(self):
        job=self.selected_job()
        if not job or not job.get("result",{}).get("proposals"):raise UserError("Select a completed suggestion job.")
        if not self.project:raise UserError("Open the matching project first.")
        data=read(job["result"]["proposals"])
        if Path(data["project"]).resolve()!=self.project.folder:raise UserError("Suggestion job belongs to a different project.")
        if not messagebox.askyesno("Apply suggestions","Replace unapproved boxes with these proposals? Approved labels are kept.",parent=self):return
        self.project.checkpoint()
        for row in self.project.data["images"]:
            if row["status"] not in {"approved","negative"} and row["id"] in data["proposals"]:
                row["boxes"]=data["proposals"][row["id"]];row["status"]="proposed"
        self.project.save("Applied model proposals; review required");self.show("Annotate")

    def apply_dataset(self):
        job=self.selected_job()
        if not job or job["action"]!="inspect_dataset" or job["status"]!="completed":
            raise UserError("Select a completed dataset inspection job first.")
        if not self.project or Path(job["config"]["project"]).resolve()!=self.project.folder:
            raise UserError("Open the project used for this dataset inspection.")
        data=job["result"]
        if self.project.data["images"] and self.project.data["classes"]!=data["names"]:
            raise UserError("Dataset classes differ from this nonempty project. Create an empty project to import its schema.")
        if not messagebox.askyesno("Import inspected dataset","Import images and proposed labels? Capture groups and label review are still required.",parent=self):return
        if not self.project.data["images"]:self.project.data["classes"]=data["names"]
        report=self.project.import_images([e["source"] for e in data["entries"]])
        for entry in data["entries"]:
            row=next((r for r in self.project.data["images"] if entry["source"] in r["aliases"]),None)
            if row and row["status"] not in {"approved","negative"}:
                row["split"]=entry["split"]
                if entry["boxes"] is not None:row["boxes"]=entry["boxes"];row["status"]="edited"
        self.project.save("Imported inspected YOLO dataset; review/groups required")
        msg=f"Imported {report['added']} image(s) from inspected dataset."
        if report["duplicates"]:msg+=f"\nSkipped {report['duplicates']} duplicate(s)."
        self.notice(msg);self.show("Dataset")

    def poll_jobs(self):
        for job in self.jobs.poll():
            if job["action"]=="environment" and job["status"]=="completed" and job["config"]["interpreter"]==self.settings["interpreter"]:
                self.health_report=job["result"]
                self.ready=bool(self.health_report.get("ready"))
                self.settings["environment_check"]=self.health_report
                write(self.home/"settings.json",self.settings)
                self.update_env_badge()
                if self.ready and self.initial_boot and self.page=="Setup":
                    self.initial_boot=False
                    self.show("Start")
                elif self.page=="Setup":
                    self.initial_boot=False
                    self.show("Setup")
                else:
                    for name,b in self.nav.items():
                        allowed=self.ready or name in {"Setup","Diagnostics","Jobs"}
                        b.config(state="normal" if allowed else "disabled",fg="white" if name==self.page else ("#dce4ec" if allowed else "#607080"))
            if job["action"]=="environment" and job["status"]=="failed":
                self.ready=False
                self.initial_boot=False
                self.health_report={"ready":False,"check_error":job.get("result",{}).get("error","Worker exited; inspect Jobs for the exit code and log.")}
                self.update_env_badge()
                if self.page=="Setup":self.show("Setup")
            if job["action"]=="install_environment" and job["status"]=="completed":
                self.settings["interpreter"]=job["result"]["interpreter"]
                write(self.home/"settings.json",self.settings)
                self.ready=False;self.show("Setup");self.after(50,self.auto_check)
            if job["action"]=="download_model" and job["status"]=="completed":
                self.notice("Weights downloaded: "+job["result"]["checkpoint"]+"\nSelect that family/size in Train, then use the local checkpoint.")
            if job["action"] in {"train","export"} and job["status"]=="completed":
                weights=self.extract_job_weights(job)
                if weights:
                    lines=["Finished! Your actual weight files are ready:",""]+[f"• {lbl}:\n  {path}" for lbl,path,_ in weights]
                    lines.append("\nUse the 'Your Weight Files' panel in Jobs & Outputs to Reveal in Explorer, Copy Path, or Open in Live Test.")
                    self.notice("\n".join(lines))
            self.status.set(job["action"]+" "+job["status"]+"  ·  "+job["id"])
            if job["status"]=="failed":
                result=job.get("result",{})
                issue=self.diag.issue(RuntimeError(result.get("error","Worker failed")),job["id"],result.get("traceback"))
                self.status.set("Worker failed  ·  issue "+issue["id"]+"  ·  see Jobs")
        if self.page=="Jobs":self.refresh_jobs()
        self.after(1000,self.poll_jobs)

    def diagnostics_page(self):
        self.title_block("Diagnostics & recovery","Errors stay on this computer. Reports include version, traceback, context and suggested next steps.")
        rows=ttk.Frame(self.content);rows.pack(fill="x")
        ttk.Button(rows,text="Export support ZIP…",command=self.support_bundle).pack(side="left",padx=(0,8))
        ttk.Button(rows,text="Open diagnostics folder",command=lambda:self.open_folder(self.diag.folder)).pack(side="left",padx=(0,8))
        ttk.Button(rows,text="Verify error reporting",command=self.diagnostic_test).pack(side="left")
        text=tk.Text(self.content,wrap="word",font=("Consolas",10),padx=14,pady=14)
        text.pack(fill="both",expand=True,pady=15)
        text.insert("end","Application "+__version__+"\nWorkspace: "+str(self.home)+"\n")
        if self.diag.previous and not self.diag.previous.get("clean_exit"):
            text.insert("end","\nPrevious session was interrupted. Autosaved project data is retained.\n")
        issues=sorted(self.diag.folder.glob("*.json"),reverse=True)
        for file in issues:
            if file.name=="session.json":continue
            issue=read(file)
            text.insert("end","\n"+issue["id"]+"  "+issue["time"]+"\n"+issue["context"]+"\n"+issue["error"]+"\n"+issue["suggestion"]+"\n")
        text.config(state="disabled")
        ttk.Label(self.content,text="Support ZIPs contain local paths, logs and error details. Review before sharing. Images and checkpoints are not included.",style="Sub.TLabel",wraplength=1000).pack(anchor="w")

    def diagnostic_test(self):
        issue=self.diag.issue(RuntimeError("Deliberate diagnostics self-check; the app did not crash."),"self-check")
        self.notice("Test report saved: "+issue["id"]);self.show("Diagnostics")

    def support_bundle(self):
        path=filedialog.asksaveasfilename(defaultextension=".zip",initialfile="lvt-support-"+__version__+".zip")
        if path:self.diag.bundle(path,self.jobs.folder);self.notice("Support report saved. Review its logs and paths before sharing.")

    def setup_page(self):
        self.title_block("Setup & requirements","The workspace stays locked until Python and required library checks pass. CUDA is optional; CPU mode is supported.")
        body=self.scroll_body()
        self.interpreter=tk.StringVar(value=self.settings["interpreter"])
        self.field(body,"Training Python",self.interpreter,browse=self.browse_interpreter)
        row=ttk.Frame(body);row.pack(fill="x",pady=15)
        ttk.Button(row,text="Save interpreter",command=self.save_interpreter).pack(side="left",padx=(0,8))
        ttk.Button(row,text="Check environment",command=self.check_environment,style="Primary.TButton").pack(side="left")
        health=self.health_report
        checklist=ttk.Treeview(body,columns=("component","status","detail"),show="headings",height=10)
        for col,width in [("component",150),("status",95),("detail",620)]:
            checklist.heading(col,text=col.title());checklist.column(col,width=width)
        checklist.pack(fill="x",pady=5)
        python_problem=health.get("errors",{}).get("python",health.get("errors",{}).get("python_version"))
        checklist.insert("","end",values=("Python",("Unsupported" if python_problem else "Ready" if health.get("bits")==64 else "Checking"),python_problem or str(health.get("python","Waiting for worker" )).splitlines()[0]))
        from .setup_runtime import REQUIRED
        for module,package in REQUIRED.items():
            ok=health.get("packages",{}).get(module)
            problem=health.get("errors",{}).get(module)
            checklist.insert("","end",values=(package,"Incompatible" if problem and ok else "Ready" if ok else "Missing / broken" if ok is False else "Checking",problem or health.get("versions",{}).get(module,"")))
        ttk.Label(body,text=("Requirements passed. " if self.ready else "Requirements not yet verified. ")+ (health.get("gpu") or "No verified CUDA GPU; CPU mode will be used.")+("\n"+health["gpu_warning"] if health.get("gpu_warning") else ""),style="Sub.TLabel",wraplength=1000).pack(anchor="w",pady=8)
        if health.get("check_error"):
            ttk.Label(body,text="Requirement check failed: "+health["check_error"]+" See Jobs for details.",foreground="#983b32",wraplength=1000).pack(anchor="w",pady=5)
        self.install_channel=tk.StringVar(value="CPU")
        self.field(body,"Install compute build",self.install_channel,choices=["CPU","NVIDIA CUDA 12.8"])
        row=ttk.Frame(body);row.pack(fill="x",pady=10)
        ttk.Button(row,text="Create / repair app environment",command=self.install_environment).pack(side="left",padx=(0,8))
        ttk.Button(row,text="Open Python download page",command=lambda:self.open_url("https://www.python.org/downloads/windows/")).pack(side="left",padx=(0,8))
        ttk.Button(row,text="Open PyTorch setup guide",command=lambda:self.open_url("https://pytorch.org/get-started/locally/")).pack(side="left")
        ttk.Button(body,text="Continue to workspace",command=lambda:self.show("Start"),state="normal" if self.ready else "disabled",style="Primary.TButton").pack(anchor="e",pady=8)
        ttk.Label(body,text="Install uses an isolated workspace/training-env, not your selected environment. Downloads may be several GB. GPU drivers are not installed or changed. No installation starts without confirmation.",style="Sub.TLabel",wraplength=1000).pack(anchor="w",pady=6)

    def scroll_body(self):
        container=ttk.Frame(self.content);container.pack(fill="both",expand=True)
        canvas=tk.Canvas(container,bg="#f4f6f8",highlightthickness=0)
        scrollbar=ttk.Scrollbar(container,orient="vertical",command=canvas.yview)
        scrollbar.pack(side="right",fill="y");canvas.pack(side="left",fill="both",expand=True)
        canvas.configure(yscrollcommand=scrollbar.set)
        frame=ttk.Frame(canvas,padding=(0,0,10,8))
        item=canvas.create_window(0,0,anchor="nw",window=frame)
        frame.bind("<Configure>",lambda e:canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>",lambda e:canvas.itemconfigure(item,width=e.width))
        self.bind_mousewheel(canvas)
        return frame

    def browse_interpreter(self):
        file=filedialog.askopenfilename(title="64-bit training Python executable",filetypes=[("Python","python.exe"),("All files","*")])
        if file:self.interpreter.set(file)

    def save_interpreter(self):
        if not Path(self.interpreter.get()).is_file():raise UserError("Python executable does not exist.")
        if self.settings["interpreter"]!=self.interpreter.get():
            self.ready=False;self.health_report={}
        self.settings["interpreter"]=self.interpreter.get();write(self.home/"settings.json",self.settings)
        self.status.set("Training interpreter saved")

    def check_environment(self):
        self.save_interpreter();self.ready=False;self.auto_check()

    def auto_check(self):
        if self.jobs.active:return
        if not Path(self.settings["interpreter"]).is_file():
            self.status.set("Select an installed 64-bit Python, then check requirements.");return
        job=self.jobs.start(self.settings["interpreter"],"environment",{})
        self.last_job=job["id"]
        self.status.set("Checking Python, libraries and compute devices…")

    def open_url(self,url):
        import webbrowser
        webbrowser.open(url)

    def install_environment(self):
        self.save_interpreter()
        if self.jobs.active:raise UserError("Wait for the active requirement check/job to finish.")
        channel=self.install_channel.get()
        if not messagebox.askyesno("Install local training environment","Create or repair the app's isolated training-env using "+channel+"?\n\nPackages will be downloaded from PyPI and the official PyTorch index. This can use several GB. GPU drivers and your existing Python environment are not changed.",parent=self):return
        config={"base_python":self.settings["interpreter"],"environment":str(self.home/"training-env"),"home":str(self.home),"channel":channel}
        job=self.jobs.start(sys.executable,"install_environment",config)
        self.last_job=job["id"];self.ready=False;self.show("Jobs")

    def close(self):
        if self.jobs.active:
            if not messagebox.askyesno("Active worker","Stop the active worker and exit? Completed checkpoints and logs will be kept.",parent=self):return
            self.jobs.stop()
            for process,handle in self.jobs.active.values():
                try:process.wait(timeout=8)
                except subprocess.TimeoutExpired:process.kill();process.wait()
                handle.close()
            self.jobs.poll()
        self.save_project();self.diag.close();self.destroy()

def main():
    home=os.environ.get("LOCALVISION_HOME",str(Path(__file__).resolve().parents[1]/"workspace"))
    app=Application(home)
    app.mainloop()

if __name__=="__main__":
    main()

