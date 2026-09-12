#!/usr/bin/env python3
"""Run a command on the logged-in Ubuntu NVIDIA console desktop."""
import os
import pathlib
import subprocess
import sys

uid = os.getuid()
authority = pathlib.Path('/run/user') / str(uid) / 'gdm/Xauthority'
if not authority.is_file():
    raise SystemExit('Ubuntu GDM console session is not ready (missing Xauthority)')

env = os.environ.copy()
env['XAUTHORITY'] = str(authority)
env['XDG_RUNTIME_DIR'] = f'/run/user/{uid}'
env['DBUS_SESSION_BUS_ADDRESS'] = f'unix:path=/run/user/{uid}/bus'
for socket in sorted(pathlib.Path('/tmp/.X11-unix').glob('X[0-9]*')):
    env['DISPLAY'] = ':' + socket.name[1:]
    try:
        status = subprocess.run(['xdpyinfo'], env=env, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, timeout=3)
    except subprocess.TimeoutExpired:
        continue
    if status.returncode == 0:
        if len(sys.argv) < 2:
            print('DISPLAY=' + env['DISPLAY'] + ' XAUTHORITY=' + env['XAUTHORITY'])
            sys.exit(0)
        os.execvpe(sys.argv[1], sys.argv[1:], env)

raise SystemExit('No accessible Ubuntu console Xorg display found')
