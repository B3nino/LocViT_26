"""Process lifecycle integration: real environment worker and intentional error worker."""
import sys, time, tempfile
from pathlib import Path
from lvt.jobs import Jobs
from lvt.core import write

def run(jobs,interpreter,action):
    job=jobs.start(interpreter,action,{})
    until=time.monotonic()+45
    while jobs.active and time.monotonic()<until:
        jobs.poll()
        time.sleep(.1)
    if jobs.active:
        jobs.stop()
        raise RuntimeError("Worker exceeded smoke-test deadline")
    return next(j for j in jobs.list() if j["id"]==job["id"])

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as folder:
        jobs=Jobs(folder)
        env=run(jobs,sys.argv[1],"environment")
        assert env["status"]=="completed",env
        assert env["result"]["cuda_available"] is True
        failure=run(jobs,sys.argv[1],"intentional_invalid_action")
        assert failure["status"]=="failed",failure
        assert failure["result"]["traceback"]
        assert failure["exit_code"]!=0
        write("workspace/qa/job-smoke-result.json",{"environment":"passed","failed_worker_reporting":"passed",
                                                "gpu":env["result"]["gpu"]})
        print("JOB SMOKE PASSED")

