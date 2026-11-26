#!/usr/bin/env bash
# Installs and starts the powder_line_vision webapp as a boot-time service.
# Safe to re-run (e.g. after editing deploy/powder-line-webapp.service).
#
#   sudo bash deploy/install_service.sh
#
# See docs/DEPLOYMENT.md.
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "Run with sudo: sudo bash $0" >&2
  exit 1
fi

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SERVICE=powder-line-webapp.service
TOKEN_FILE=/home/cvoperator/.config/powder_line_vision/station.env

if [ ! -s "$TOKEN_FILE" ]; then
  echo "Missing $TOKEN_FILE -- create it first (docs/DEPLOYMENT.md, step 2)." >&2
  exit 1
fi

# Lets manual camera runs over SSH open the cameras too (the service itself
# gets this group via SupplementaryGroups). Takes effect at next login.
usermod -aG video cvoperator

install -m 644 "$REPO_DIR/deploy/$SERVICE" "/etc/systemd/system/$SERVICE"
systemctl daemon-reload
systemctl enable "$SERVICE"
systemctl restart "$SERVICE"

if command -v ufw >/dev/null && ufw status | grep -q "Status: active"; then
  ufw allow 5000/tcp
fi

sleep 5
systemctl --no-pager --lines=5 status "$SERVICE" || true
echo
echo "Dashboard: http://$(hostname -I | awk '{print $1}'):5000"
