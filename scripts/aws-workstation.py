#!/usr/bin/env python3
"""Operate the one existing workstation identified by ignored local metadata."""

import argparse
import datetime as dt
import json
import pathlib
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "start", "stop", "ssh", "tunnel"))
    parser.add_argument("--config", type=pathlib.Path,
                        default=pathlib.Path(__file__).resolve().parents[1] / ".local/aws/connection.json")
    parser.add_argument("--hours", type=float, default=8,
                        help="stop deadline for a new session, greater than zero and at most 8 hours")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="optional remote SSH command")
    args = parser.parse_args()
    if args.action != "ssh" and args.command:
        parser.error("put options such as --hours before the action; only ssh accepts a remote command")
    if not 0 < args.hours <= 8:
        parser.error("--hours must be greater than zero and at most eight")
    config = json.loads(args.config.read_text())
    instance_id = config["instance_id"]

    def aws(*arguments):
        command = ["aws", *arguments, "--region", config["region"], "--output", "json"]
        output = subprocess.check_output(command, text=True)
        return json.loads(output) if output.strip() else None

    def describe():
        info = aws("ec2", "describe-instances", "--instance-ids", instance_id)
        instance = info["Reservations"][0]["Instances"][0]
        tags = {tag["Key"]: tag["Value"] for tag in instance.get("Tags", [])}
        if tags.get("Project") != "CIS5650-Project1" or instance["InstanceType"] != "g6.xlarge":
            raise RuntimeError("Refusing to operate on an instance outside this project's configuration")
        return instance

    def save(instance):
        config["public_ip"] = instance.get("PublicIpAddress")
        config["last_observed_state"] = instance["State"]["Name"]
        args.config.write_text(json.dumps(config, indent=2) + "\n")
        args.config.chmod(0o600)

    instance = describe()
    state = instance["State"]["Name"]
    if args.action == "status":
        save(instance)
        print(json.dumps({"state": state, "type": instance["InstanceType"],
                          "region": config["region"],
                          "session_stop_deadline_utc": config.get("shutdown_utc"),
                          "estimated_running_usd_per_hour": config.get("hourly_estimate_usd")}, indent=2))
    elif args.action == "start":
        if state != "stopped":
            raise RuntimeError(f"Start requires a stopped instance; current state is {state}. Deadline unchanged.")
        deadline = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=args.hours)
        deadline_text = deadline.strftime("%Y-%m-%dT%H:%M:%SZ")
        aws("ec2", "create-tags", "--resources", instance_id,
            "--tags", "Key=AutoStopAtUTC,Value=" + deadline_text)
        aws("ec2", "start-instances", "--instance-ids", instance_id)
        config["shutdown_utc"] = deadline_text
        config["session_start_requested_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        save(describe())
        print(f"Start requested. Automatic stop deadline: {deadline_text}. Run status after boot, then ssh or tunnel.")
    elif args.action == "stop":
        if state not in ("running", "pending"):
            print(f"Instance is {state}; no stop request necessary.")
            return
        aws("ec2", "stop-instances", "--instance-ids", instance_id)
        save(describe())
        print("Stop requested. Run status to verify that the state becomes stopped. EBS remains billable.")
    else:
        if state != "running" or not instance.get("PublicIpAddress"):
            raise RuntimeError(f"SSH requires a running instance with an address; current state is {state}")
        save(instance)
        command = ["ssh", "-i", config["ssh_key_path"], "-o", "IdentitiesOnly=yes",
                   "-o", "StrictHostKeyChecking=accept-new", "-o",
                   "UserKnownHostsFile=" + str(args.config.parent / "known_hosts")]
        if args.action == "tunnel":
            command += ["-N", "-o", "ExitOnForwardFailure=yes", "-L", "8443:127.0.0.1:8443"]
            print("Desktop tunnel: https://localhost:8443 (leave this command running)", flush=True)
        command.append("ubuntu@" + instance["PublicIpAddress"])
        if args.action == "ssh":
            command += args.command
        raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Workstation operation failed: {error}", file=sys.stderr)
        raise SystemExit(1)
