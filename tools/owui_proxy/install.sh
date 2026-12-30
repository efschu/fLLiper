#!/bin/bash
# Set up or update OpenWebUI proxy as a systemd service.
# Code to /opt/owui_proxy (independent of the worktree), unit to /etc/systemd/system, restart, probe on :30032.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
install -d /opt/owui_proxy
install -m 0644 "$HERE/owui_proxy.py" /opt/owui_proxy/owui_proxy.py
install -m 0644 "$HERE/owui-proxy.service" /etc/systemd/system/owui-proxy.service
# Take over the model catalog from the earlier manual start, so the list is not empty from the first start
install -d /var/lib/owui_proxy
if [ ! -s /var/lib/owui_proxy/models.json ] && [ -s "$HOME/.owui_proxy_models.json" ]; then
  cp "$HOME/.owui_proxy_models.json" /var/lib/owui_proxy/models.json
fi
systemctl daemon-reload
systemctl enable owui-proxy >/dev/null
systemctl restart owui-proxy
sleep 2
systemctl is-active owui-proxy
curl -sf --max-time 5 http://127.0.0.1:30032/v1/models | head -c 300; echo
