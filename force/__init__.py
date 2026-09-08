# QAI flags screened out of every FORCE TSA run, for training sampling and inference
# alike. One definition so the two parameter files cannot drift apart; the value is
# also written to preprocess_settings.json next to each model.
SCREEN_QAI = "NODATA CLOUD_OPAQUE CLOUD_CIRRUS CLOUD_SHADOW SUBZERO SATURATION"
FORCE_IMAGE = "davidfrantz/force:3.10.04"

import subprocess

def run_force(cmd, hold=False):
    """Run one FORCE docker command in an xterm window (needs a display).

    hold=True:  window stays open after FORCE finishes.
    hold=False: window closes when FORCE finishes.

    xterm always exits 0, so a FORCE failure is NOT raised here - the pipeline
    notices later, when the expected TSS files are missing.
    """
    #print(f"[FORCE] {cmd}")
    if hold:
        subprocess.run(['xterm', '-fa', 'Monospace', '-fs', '10', '-hold', '-e',
                        cmd.replace('docker run', 'docker run -it', 1)])
        return 
    subprocess.run(['xterm', '-fa', 'Monospace', '-fs', '10', '-e',
                    cmd.replace('docker run', 'docker run -it', 1)])
    # detached = cmd.replace('docker run --rm', 'docker run -d', 1)
    # cid = subprocess.check_output(['bash', '-lc', detached]).decode().strip()
    # try:
    #     rc = int(subprocess.check_output(['sudo', 'docker', 'wait', cid]).decode())
    #     if rc != 0:
    #         tail = subprocess.check_output(['sudo', 'docker', 'logs', '--tail', '30', cid]).decode()
    #         raise RuntimeError(f"FORCE exited with {rc}:\n{tail}")
    # finally:
    #     subprocess.run(['sudo', 'docker', 'rm', '-f', cid], stdout=subprocess.DEVNULL)