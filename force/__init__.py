# QAI flags screened out of every FORCE TSA run, for training sampling and inference
# alike. One definition so the two parameter files cannot drift apart; the value is
# also written to preprocess_settings.json next to each model.
SCREEN_QAI = "NODATA CLOUD_OPAQUE CLOUD_CIRRUS CLOUD_SHADOW SUBZERO SATURATION"
FORCE_IMAGE = "davidfrantz/force:3.10.04"

import subprocess
import sys

def run_force(cmd, hold=False):
    """Run one FORCE docker command.

    hold=True: xterm window that stays open (needs a display); it provides a TTY, so
    docker gets -it and FORCE prints live, as before.
    hold=False: current shell, raise if FORCE exits with an error. If the script runs
    in a real terminal, docker gets -t for live output; in a non-TTY console (IDE run
    window, nohup) FORCE's output is buffered and appears when the step finishes.
    """
    print(f"[FORCE] {cmd}")
    if hold:
        subprocess.run(['xterm', '-hold', '-e', cmd.replace('docker run', 'docker run -it', 1)])
        return
    if sys.stdout.isatty():
        cmd = cmd.replace('docker run', 'docker run -t', 1)
    subprocess.run(['bash', '-lc', cmd], check=True)