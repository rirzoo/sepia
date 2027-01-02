"""sepiactl: control the running sepiad.

Run: sepiactl on|off|status, or sepiactl blur|edges|model VALUE
"""
import argparse
import subprocess
import sys

from sepiacam.control import CHOICES, request


def main():
    p = argparse.ArgumentParser(prog="sepiactl", description="Control sepiad, the Sepia camera daemon.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("on", help="start sepiad now and at every login; Sepia Cam appears in apps")
    sub.add_parser("off", help="stop sepiad and keep it off at login; Sepia Cam disappears from apps")
    sub.add_parser("status", help="show the settings and whether the camera is on")
    for key, values in CHOICES.items():
        sub.add_parser(key, help=", ".join(values)).add_argument("value", choices=values)
    args = p.parse_args()
    if args.cmd in ("on", "off"):
        sys.exit(subprocess.run(["systemctl", "--user", "enable" if args.cmd == "on" else "disable", "--now",
                                 "sepiad"]).returncode)
    try:
        state = request({"get": True} if args.cmd == "status" else {"set": {args.cmd: args.value}})
    except OSError:
        sys.exit("sepiactl: sepiad isn't running; start it with: sepiactl on")
    if "blur" not in state:
        sys.exit(f"sepiactl: {state['error']}")
    print(f"blur    {state['blur']}\nedges   {state['edges']}\nmodel   {state['model']}\n"
          f"camera  {'on' if state['camera'] else 'off'}{', used by an app' if state['app'] else ''}")
    if state["error"]:
        print(f"error   {state['error']}")


if __name__ == "__main__":
    main()
