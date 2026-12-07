"""One application instance per portable workspace, released by the OS on crashes."""
from pathlib import Path
from .core import UserError

def acquire(home):
    path=Path(home)/"application.lock"
    path.parent.mkdir(parents=True,exist_ok=True)
    handle=path.open("a+b")
    handle.seek(0,2)
    if handle.tell()==0:
        handle.write(b"0");handle.flush()
    handle.seek(0)
    try:
        import os
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise UserError("Local Vision Trainer is already running with this workspace. Switch to its window.")
    return handle

