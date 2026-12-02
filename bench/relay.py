# SPDX-License-Identifier: GPL-3.0-only
"""SSH helpers that keep transport resets distinct from remote command results."""
import subprocess
import time

SSH_FAILURE = 255  # OpenSSH exit status for connection/transport errors.


def run_ssh(cmd, attempts=6, delay=5., runner=subprocess.run, **kw):
    kw.setdefault('capture_output', True)
    kw.setdefault('text', True)
    kw.setdefault('timeout', 45)
    for attempt in range(attempts):
        result = runner(cmd, **kw)
        if result.returncode != SSH_FAILURE:
            return result
        if attempt + 1 < attempts:
            time.sleep(delay)
    raise ConnectionError(f'SSH transport failed {attempts} times: {result.stderr.strip()}')


def process_alive(ssh, pid, **kw):
    """True unless the remote host itself reports that the PID no longer exists."""
    return run_ssh(ssh + ['kill -0 ' + str(int(pid))], **kw).returncode == 0
