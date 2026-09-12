#!/bin/bash
set -euo pipefail
# Run as root on the project workstation after enabling EC2 instance metadata
# tags and setting AutoStopAtUTC. Missing/invalid deadline tags fail closed.
cat > /etc/systemd/system/cis5650-autostop.service <<'EOF'
[Unit]
Description=Stop the CIS5650 workstation at its spending deadline
[Service]
Type=oneshot
ExecStart=/usr/sbin/shutdown -h now
EOF
cat > /usr/local/sbin/cis5650-refresh-deadline <<'PY'
#!/usr/bin/env python3
import datetime
import pathlib
import subprocess
import urllib.request

try:
    base = 'http://169.254.169.254/latest/'
    request = urllib.request.Request(
        base + 'api/token', data=b'', method='PUT',
        headers={'X-aws-ec2-metadata-token-ttl-seconds': '60'})
    token = urllib.request.urlopen(request, timeout=8).read().decode()
    request = urllib.request.Request(
        base + 'meta-data/tags/instance/AutoStopAtUTC',
        headers={'X-aws-ec2-metadata-token': token})
    value = urllib.request.urlopen(request, timeout=8).read().decode().strip()
    deadline = datetime.datetime.fromisoformat(value.replace('Z', '+00:00'))
    deadline = deadline.astimezone(datetime.timezone.utc)
    formatted = deadline.strftime('%Y-%m-%d %H:%M:%S UTC')
    timer = ('[Unit]\nDescription=CIS5650 absolute session deadline\n'
             '[Timer]\nOnCalendar=' + formatted + '\nPersistent=true\n'
             'AccuracySec=1s\nUnit=cis5650-autostop.service\n')
    pathlib.Path('/etc/systemd/system/cis5650-autostop.timer').write_text(timer)
    subprocess.run(['systemctl', 'daemon-reload'], check=True)
    subprocess.run(['systemctl', 'restart', 'cis5650-autostop.timer'], check=True)
    print('Workstation automatic stop deadline:', formatted)
except Exception as error:
    print('Cannot arm spending guard; stopping workstation:', type(error).__name__)
    subprocess.run(['shutdown', '-h', 'now'])
    raise
PY
chmod 755 /usr/local/sbin/cis5650-refresh-deadline
cat > /etc/systemd/system/cis5650-deadline.service <<'EOF'
[Unit]
Description=Arm workstation timer from its EC2 session deadline tag
Wants=network-online.target
After=network-online.target
[Service]
Type=oneshot
ExecStart=/usr/local/sbin/cis5650-refresh-deadline
RemainAfterExit=yes
[Install]
WantedBy=multi-user.target
EOF
# Leave the active deadline running; boot starts it only after reading the new tag.
if [ "$(systemctl is-enabled cis5650-autostop.timer 2>/dev/null || true)" = enabled ]; then
    systemctl disable cis5650-autostop.timer
fi
systemctl daemon-reload
systemctl enable cis5650-deadline.service
systemctl restart cis5650-deadline.service
systemctl list-timers cis5650-autostop.timer --no-pager
