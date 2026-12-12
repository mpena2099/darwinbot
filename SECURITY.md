# Security

DarwinBot is a simulation and robot-design project run by one person. It has no
servers and stores no user data. The firmware in `firmware/esp32` serves a web
page and a serial console on the robot's own network.

To report a vulnerability, open a
[private security advisory](https://github.com/mpena2099/darwinbot/security/advisories/new)
instead of a public issue. I answer within a week. Only the latest release and
`main` get fixes.

## Files that run code when opened

Archives (`*.pkl`) and snapshots (`*.snap.pkl`) are Python pickles: opening one
with `replay.py`, `validate.py`, `export.py` or any other script runs code stored
in the file. Open only archives and snapshots you made yourself or downloaded
from this repository's releases. A `--plugin` file is Python code too and runs
when it is loaded.

The firmware's web page and WebSocket accept commands from any client on the
robot's network and have no login. Keep the robot on its own access point with
a password you chose, not on a shared network.
