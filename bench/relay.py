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


def collect_evidence(source, destination, *, timeout=600., attempts=3, delay=5., runner=subprocess.run):
    """Resume evidence copies without rerunning a completed trial.

    Rsync preserves partial files and retries transport failures only. Its
    process deadline is separate from the simulation and SSH command deadlines.
    """
    if attempts < 1 or timeout <= 0:
        raise ValueError('Transfer attempts and timeout must be positive')
    cmd = ['rsync', '-az', '--partial', '-e',
           'ssh -T -o BatchMode=yes -o ForwardAgent=no -o ConnectTimeout=15',
           str(source), str(destination)]
    for attempt in range(attempts):
        try:
            result = runner(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            if attempt + 1 == attempts:
                raise
        else:
            if result.returncode not in (10, 12, 30, 35, SSH_FAILURE) or attempt + 1 == attempts:
                result.check_returncode()
                return result
        time.sleep(delay)
