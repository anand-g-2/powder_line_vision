#!/usr/bin/env bash
# Installs and starts the maintenance remote desktop (VNC display :2).
#
#   sudo bash deploy/install_vnc.sh
#
# Needs a VNC password first: run `vncpasswd` as cvoperator (no sudo).
# See docs/DEPLOYMENT.md, "Remote desktop".
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "Run with sudo: sudo bash $0" >&2
  exit 1
fi

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SERVICE=powder-line-vnc.service
VNC_DIR=/home/cvoperator/.config/tigervnc

for f in passwd xstartup; do
  if [ ! -s "$VNC_DIR/$f" ]; then
    echo "Missing $VNC_DIR/$f -- see docs/DEPLOYMENT.md, \"Remote desktop\"." >&2
    exit 1
  fi
done

# A server started by hand would hold display :2; the service takes over.
sudo -u cvoperator /usr/bin/vncserver -kill :2 >/dev/null 2>&1 || true

install -m 644 "$REPO_DIR/deploy/$SERVICE" "/etc/systemd/system/$SERVICE"
systemctl daemon-reload
systemctl enable "$SERVICE"
systemctl restart "$SERVICE"

sleep 5
systemctl --no-pager --lines=5 status "$SERVICE" || true
echo
echo "From your laptop: ssh -L 5902:localhost:5902 cvoperator@$(hostname -I | awk '{print $1}')"
echo "then point the VNC viewer at localhost:5902"
