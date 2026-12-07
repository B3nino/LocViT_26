"""Process-isolated worker jobs with durable status and recovery."""
import os, subprocess, sys, uuid
from pathlib import Path
from .core import read, write, now, UserError, retry_file_operation

class Jobs:
    def __init__(self, home):
        self.folder = Path(home) / "jobs"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.active = {}
        for preview in self.folder.glob("*.preview.jpg"):
            # A prior camera session must never surface as a new live frame.
            retry_file_operation(preview.unlink,missing_ok=True)
        for file in self.folder.glob("*.json"):
            job = read(file)
            if job.get("status") == "running":
                # Never kill a process from a reused PID. Recovery does not claim completion.
                job["status"] = "interrupted"
                job["recovery"] = "Previous app session ended. Check the log and retained outputs before retrying."
                write(file, job)

    def start(self, interpreter, action, config):
        if self.active:
            raise UserError("A worker is already running. Wait or stop it before starting another.")
        exe = Path(interpreter)
        if not exe.is_file():
            raise UserError("Select an existing Python executable in Setup.")
        job_id = uuid.uuid4().hex[:12]
        config = {**config, "action": action, "job_id": job_id, "jobs_folder": str(self.folder), "parent_pid": os.getpid(), "interpreter":str(exe)}
        request = self.folder / (job_id + ".request")
        write(request, config)
        job = {"id": job_id, "action": action, "status": "running", "started": now(),
               "config": config, "log": str(self.folder / (job_id + ".log"))}
        handle = open(job["log"], "w", encoding="utf-8")
        env = dict(os.environ, PYTHONUNBUFFERED="1", YOLO_AUTOINSTALL="false",
                   YOLO_OFFLINE="true",
                   YOLO_CONFIG_DIR=str(self.folder / "yolo-config"),
                   MPLCONFIGDIR=str(self.folder / "matplotlib"), WANDB_MODE="disabled")
        try:
            process = subprocess.Popen([str(exe), "-u", "-m", "lvt.worker", str(request)],
                      cwd=Path(__file__).resolve().parents[1], stdout=handle, stderr=subprocess.STDOUT,
                      env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception:
            handle.close()
            raise
        job["pid"] = process.pid
        write(self.folder / (job_id + ".json"), job)
        self.active[job_id] = (process, handle)
        return job

    def poll(self):
        changed = []
        for job_id, (process, handle) in list(self.active.items()):
            code = process.poll()
            if code is None:
                continue
            handle.close()
            path = self.folder / (job_id + ".json")
            job = read(path)
            if job["status"] != "stopped":
                job["status"] = "completed" if code == 0 else "failed"
            job["exit_code"], job["ended"] = code, now()
            result = read(self.folder / (job_id + ".result"), {})
            job["result"] = result
            if code != 0 and not result:
                job["result"] = {"error": "Worker exited without a result; inspect the full log.",
                                 "suggestion": "Check the selected interpreter, packages and available memory."}
            write(path, job)
            self.active.pop(job_id)
            if job["action"]=="live_test" and job["config"].get("source_type")!="image":
                retry_file_operation((self.folder/(job_id+".preview.jpg")).unlink,missing_ok=True)
            changed.append(job)
        return changed

    def stop(self):
        for job_id, (process, _) in self.active.items():
            if process.poll() is not None:continue
            if os.name=="nt":
                subprocess.run(["taskkill","/PID",str(process.pid),"/T","/F"],capture_output=True,
                               creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            else:process.terminate()
            job = read(self.folder / (job_id + ".json"))
            job["status"] = "stopped"
            job["recovery"] = "Stopped by user; only checkpoints already written can be resumed."
            write(self.folder / (job_id + ".json"), job)

    def request_preview_stop(self,job_id):
        if job_id in self.active:
            (self.folder/(job_id+".stop")).write_text("stop",encoding="utf-8")

    def list(self):
        jobs = (read(p) for p in self.folder.glob("*.json") if not p.name.endswith(".preview.json"))
        return sorted(jobs,
                      key=lambda j: j.get("started", ""), reverse=True)

