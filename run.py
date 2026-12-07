"""Entry point; startup failures are written even when the UI cannot initialize."""
import os, sys, traceback, json
from pathlib import Path
if __name__ == "__main__":
    if "--version" in sys.argv:
        from lvt import __version__
        print(__version__)
        raise SystemExit(0)
    try:
        config_path=Path(__file__).parent / "runtime.local.json"
        config=json.loads(config_path.read_text(encoding="utf-8-sig")) if config_path.exists() else {}
        for key,env in [("tcl_library","TCL_LIBRARY"),("tk_library","TK_LIBRARY")]:
            if config.get(key) and Path(config[key]).is_dir():
                os.environ.setdefault(env,config[key])
        from lvt.locking import acquire
        instance_lock=acquire(os.environ.get("LOCALVISION_HOME",str(Path(__file__).parent/"workspace")))
        from lvt.ui import main
        main()
        instance_lock.close()
    except BaseException as error:
        if isinstance(error, SystemExit):
            raise
        home = Path(os.environ.get("LOCALVISION_HOME", str(Path(__file__).parent / "workspace")))
        home.mkdir(parents=True, exist_ok=True)
        (home / "startup-error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        try:
            import tkinter.messagebox
            tkinter.messagebox.showerror("Local Vision Trainer could not start", str(error) + "\n\nDetails: " + str(home / "startup-error.txt"))
        except Exception:
            pass
        raise

