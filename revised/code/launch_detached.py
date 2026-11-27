"""Start shell commands in new sessions (detached from the caller's process group)."""
import os, subprocess, sys
for spec in sys.argv[1:]:
    log, cmd = spec.split("::", 1)
    with open(log, "w") as f:
        p = subprocess.Popen(["/bin/bash", "-c", cmd], stdout=f, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True, cwd=os.getcwd())
    print(p.pid, log)
