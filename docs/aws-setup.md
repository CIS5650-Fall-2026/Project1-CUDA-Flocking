# AWS CUDA/OpenGL workstation

This project uses one On-Demand `g6.xlarge` in `us-east-1`: four vCPUs, one NVIDIA L4, and an 80 GiB encrypted gp3 root volume. The instance is stopped between sessions. Code and results live on EBS; the instance-store disk is not used.

Verified setup on September 12, 2026:

| Component | Installed/observed version |
| --- | --- |
| OS / kernel | Ubuntu 24.04.4 LTS / `6.8.0-1063-aws` |
| CPU / GPU | AMD EPYC 7R13, 4 vCPUs / NVIDIA L4, compute capability 8.9, 23034 MiB |
| GRID driver | `580.178.04`, NVIDIA RTX Virtual Workstation licensed |
| CUDA toolkit / compiler | 12.8.1 / `nvcc 12.8.93`; GCC 13.3 |
| OpenGL | Direct NVIDIA L4 rendering, OpenGL 4.6 |
| Profilers | Nsight Compute 2025.1.1; Nsight Systems 2024.6.2 |
| Tools / desktop | Compute Sanitizer 2025.1.0; DCV 2025.0.20103 |

A checked CUDA arithmetic probe and an actual Nsight Compute GPU-duration capture passed during setup. The application-specific CUDA/OpenGL, debugger, and sanitizer checks are recorded separately in the project validation results. `nvidia-smi` reports the driver's CUDA 13.0 compatibility; the installed compilation toolkit is CUDA 12.8.1.

## Cost and access

The AWS Pricing API quote checked on September 12, 2026 was **$0.8048/hour** for Linux EC2, **$0.005/hour** for its public IPv4 address, and **$6.40/month** for the 80 GiB gp3 volume. An eight-hour session is approximately **$6.55**, excluding data transfer and taxes. This is an estimate, not an AWS invoice; Cost Explorer reporting is delayed. EBS remains billable while the instance is stopped.

The workstation has a dedicated security group with inbound TCP 22 restricted to the owner's public IPv4 address. DCV listens only on `127.0.0.1:8443`; its desktop travels through an SSH tunnel. There is no public DCV port, Elastic IP, NAT gateway, or Marketplace subscription. The instance requires IMDSv2 and has an IAM instance role limited to the AWS GRID driver prefix and regional DCV license objects in S3. AWS account credentials are never copied onto the instance.

Instance IDs, addresses, SSH keys, the desktop password, and provisioning records are kept in ignored `.local/aws/`. Do not add that directory to Git. `connection.json` contains the connection metadata; the private SSH key and desktop password are separate files with mode `0600`.

## Base image and operating system

Use Canonical's standard Ubuntu Server 24.04 LTS x86-64 AMI, with no Marketplace product codes. Resolve it from the regional SSM parameter:

```sh
aws ssm get-parameter --region us-east-1 \
  --name /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id \
  --query Parameter.Value --output text
```

The September 4, 2026 image was used. Because its default kernel had advanced to 7.0, this workstation selects Canonical's maintained **6.8 AWS kernel** for the CUDA 12.8 toolchain. The older kernel is selected explicitly in GRUB; changing the graphics driver or kernel during a benchmark run is discouraged.

Before installing the desktop, preserve the cloud network's renderer by creating `/etc/netplan/99-cis5650-networkd.yaml` (mode `0600`) with `network: {version: 2, renderer: networkd}`. The desktop package otherwise changes the default to NetworkManager, which can interrupt SSH/DNS until reboot and leave network-online waiting on the wrong manager. Generate the configuration with `sudo netplan generate`; retain systemd-networkd for the cloud Ethernet interface.

On the new instance, install the compiler, build system, desktop and graphics headers:

```sh
sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
  build-essential cmake ninja-build pkg-config git libglm-dev libglfw3-dev libglew-dev \
  libgl1-mesa-dev mesa-utils ubuntu-desktop gdm3 dkms \
  linux-aws-6.8 linux-headers-aws-6.8 \
  python3-pip python3-venv python3-matplotlib ffmpeg imagemagick \
  xdotool x11-utils curl wget unzip
```

Select the installed `6.8.*-aws` kernel using `GRUB_DEFAULT="Advanced options for Ubuntu>Ubuntu, with Linux <installed-kernel>"` in `/etc/default/grub.d/99-cis5650-kernel.cfg`, run `sudo update-grub`, and reboot. Verify `uname -r` before installing the driver. Matching headers are required; the newer stock AWS kernel does not supply a separate `linux-modules-extra` package.

## Graphics driver, CUDA and desktop

Follow the [AWS GRID driver procedure](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/nvidia-GRID-driver.html). Use AWS's complete graphics installer, **GRID 19.6 / 580.178.04**, from `s3://ec2-linux-nvidia-drivers/grid-19.6/`. The instance role permits read access to this prefix. Install AWS CLI v2 using its official installer if necessary.

Before the driver install, disable Nouveau in `/etc/modprobe.d/cis5650-nvidia.conf`:

```text
blacklist nouveau
options nouveau modeset=0
options nvidia NVreg_RestrictProfilingToAdminUsers=0
```

The profiling setting permits this single-user workstation to collect GPU performance counters. Run `sudo update-initramfs -u`, stop `gdm3`, and install the full GRID driver with its DKMS support. Do not apply the G4/G5-specific GSP-disable workaround to this G6 instance.

Install NVIDIA's official Ubuntu 24.04 CUDA keyring and **`cuda-toolkit-12-8=12.8.1-1`**. Use the toolkit package because it does not replace the separately installed GRID graphics driver. Pin the CUDA 12.8 meta-packages to `12.8.1-1` and `libcublas-12-8`/`libcublas-dev-12-8` to `12.8.4.1-1` to reproduce this release. Inspect an `apt-get -s install` first: it must not add `cuda-drivers`, `nvidia-driver*`, or `libnvidia*` graphics packages. Add `/usr/local/cuda-12.8/bin` to `PATH`.

The toolkit supplies `nvcc`, `cuda-gdb`, Compute Sanitizer, Nsight Compute and Nsight Systems. Set `WaylandEnable=false` in `/etc/gdm3/custom.conf`, generate NVIDIA's Xorg configuration with `nvidia-xconfig --preserve-busid --enable-all-gpus`, and select `graphical.target`. Use a real NVIDIA-backed console Xorg session for CUDA/OpenGL interoperability.

Install the official Ubuntu 24.04 x86-64 [Amazon DCV server and web viewer](https://docs.aws.amazon.com/dcv/latest/adminguide/setting-up-installing-linux-server.html). Add `dcv` to the `video` group. Configure `/etc/dcv/dcv.conf` with:

```ini
[session-management]
create-session = true
[session-management/automatic-console-session]
owner = 'ubuntu'
[connectivity]
web-listen-endpoints = ['127.0.0.1:8443']
enable-quic-frontend = false
[security]
authentication = 'system'
```

Set a strong password for the `ubuntu` desktop account without enabling SSH password authentication. Enable `dcvserver` and restart the workstation. Follow the [DCV graphics prerequisites](https://docs.aws.amazon.com/dcv/latest/adminguide/setting-up-installing-linux-prereq.html) and [EC2 license access policy](https://docs.aws.amazon.com/dcv/latest/adminguide/setting-up-license.html).

This dedicated workstation enables GDM automatic login for `ubuntu` and disables desktop idle locking/suspension, allowing repeatable viewer runs through SSH without an attached DCV client. External access still requires the SSH key; DCV additionally requires the desktop account password. The [display helper](../scripts/aws-with-display.py), installed remotely as `~/cis5650/with-display`, selects the accessible console display using Ubuntu's GDM Xauthority file. For example, `~/cis5650/with-display glxinfo -B` runs in the same real Xorg session as the desktop.

## Connect and verify

Read the private connection file locally and connect with the dedicated key:

```sh
ssh -i <private-key-path> ubuntu@<current-public-ip>
ssh -i <private-key-path> -N -L 8443:127.0.0.1:8443 ubuntu@<current-public-ip>
```

Open `https://localhost:8443` for the desktop. DCV's generated certificate is self-signed; the SSH tunnel authenticates the remote host. Use the private desktop password for the `ubuntu` login.

From a desktop terminal, verify:

```sh
uname -r
nvidia-smi
nvcc --version
glxinfo -B
dcv list-sessions
```

The GPU must be an NVIDIA L4, and the OpenGL vendor and renderer must identify NVIDIA and L4. `llvmpipe` or a CUDA-only `nvidia-smi` success is insufficient. Project 0's actual CUDA/OpenGL program and Project 1's viewer then validate buffer interoperability. Run sanitizer and profiler checks on the application as described in the project README.

## Stop and spending guard

The workstation is configured with `InstanceInitiatedShutdownBehavior=stop`. A persistent systemd `cis5650-autostop.timer` holds an absolute eight-hour deadline, so rebooting during installation does not extend the session. The `AutoStopAtUTC` EC2 tag contains this deadline. Instance metadata tags are enabled; the boot service reads this one tag using IMDSv2 and arms the timer before work begins. It stops the workstation if it cannot read a valid deadline. This requires no extra IAM permissions. The installer is [aws-install-guard.sh](../scripts/aws-install-guard.sh); configure the metadata option and deadline tag before running it as root. Check the active timer with:

```sh
sudo systemctl list-timers cis5650-autostop.timer
```

Copy results locally before stopping. To stop only this project instance, use its ID from the private connection file:

```sh
aws ec2 stop-instances --region us-east-1 --instance-ids <project-instance-id>
aws ec2 wait instance-stopped --region us-east-1 --instance-ids <project-instance-id>
```

Do not terminate the instance to end a session: termination deletes its root volume. No other instances in the account are part of this project.

For subsequent sessions, the local [workstation helper](../scripts/aws-workstation.py) operates only on the existing `g6.xlarge` with the correct Project tag. It reads ignored connection metadata and refreshes the public address after a stop/start. The start command sets a new deadline before starting a stopped instance; it refuses to extend the deadline of an already running instance. Options go before the action:

```sh
python3 scripts/aws-workstation.py status
python3 scripts/aws-workstation.py --hours 4 start
python3 scripts/aws-workstation.py ssh
python3 scripts/aws-workstation.py tunnel
python3 scripts/aws-workstation.py stop
```

`start` and `stop` request state changes; run `status` to confirm completion. Starting through the AWS console without first setting a fresh deadline tag can cause the spending guard to stop the instance immediately. If the owner's internet address changes, update the dedicated SSH security-group rule to the new address before reconnecting.
