#!/bin/bash
# Runs on the VM (Debian 12) as root, from deploy.sh. Safe to run again: it sets
# up what's missing and restarts the agents with the code just copied over.
#
#   /opt/voice-agent/            home of the "agent" user, which runs the agents
#     pipecat-agent/ livekit-agent/   the code, each with its own Python packages
#     pipecat-agent/.env          the keys, readable by "agent" only
#   Caddy                        HTTPS (a free certificate for <ip>.sslip.io), in
#                                front of the Pipecat page
set -euo pipefail
cd /tmp/voice-agent-deploy

# 1. System packages, from Debian's own archive: Caddy for HTTPS, pipx for uv, rsync.
if ! command -v caddy >/dev/null || ! command -v pipx >/dev/null || ! command -v rsync >/dev/null; then
  apt-get update -q
  apt-get install -y -q caddy pipx rsync
fi

# 2. A user with no login shell runs the agents, so they don't run as root.
id agent >/dev/null 2>&1 || useradd --system --create-home --home-dir /opt/voice-agent --shell /usr/sbin/nologin agent
as_agent() { sudo -u agent -H /bin/bash -c "$1"; }
as_agent 'command -v ~/.local/bin/uv >/dev/null || pipx install uv'

# 3. The code and keys. The .env is only ever readable by "agent".
for app in pipecat-agent livekit-agent s2s-agent web; do
  mkdir -p /opt/voice-agent/$app
  rsync -a --delete --exclude .venv --exclude .env --exclude out ./$app/ /opt/voice-agent/$app/
done
install -o agent -g agent -m 600 ./env /opt/voice-agent/pipecat-agent/.env
# On the VM, Gemini goes through Vertex AI with the VM's own Google identity, so
# no key is needed; GOOGLE_CLOUD_PROJECT tells the code to (see llm_test.py).
PROJECT=$(curl -s -H Metadata-Flavor:Google http://metadata/computeMetadata/v1/project/project-id)
# (A line break first if .env doesn't end with one, or this would join its last line.)
[ -n "$(tail -c1 /opt/voice-agent/pipecat-agent/.env)" ] && echo >> /opt/voice-agent/pipecat-agent/.env
echo "GOOGLE_CLOUD_PROJECT=$PROJECT" >> /opt/voice-agent/pipecat-agent/.env
chown -R agent:agent /opt/voice-agent

# 4. Python packages, from each project's lock file, on Python 3.12 as on the Mac
#    (uv would otherwise pick the newest Python, which onnxruntime doesn't support yet).
as_agent 'cd ~/pipecat-agent && ~/.local/bin/uv sync -q --python 3.12'
as_agent 'cd ~/livekit-agent && ~/.local/bin/uv sync -q --python 3.12'

# 5. The web address: the VM's own public IP as an sslip.io name, e.g.
#    203-0-113-7.sslip.io. sslip.io answers with the IP inside the name, so
#    no domain is needed, and Caddy can still get a real certificate for it.
IP=$(curl -s -H Metadata-Flavor:Google http://metadata/computeMetadata/v1/instance/network-interfaces/0/access-configs/0/external-ip)
HOST="${IP//./-}.sslip.io"

# 6. The Pipecat agent as a service, listening on this machine only; Caddy is
#    the only way in from outside.
sed "s|__HOST__|$HOST|g" ./deploy/voice-pipecat.service > /etc/systemd/system/voice-pipecat.service

# 7. Caddy: HTTPS for $HOST, then the Pipecat page. No password.
sed "s|__HOST__|$HOST|g" ./deploy/Caddyfile > /etc/caddy/Caddyfile

# 8. The LiveKit worker, once the LiveKit Cloud keys are in .env. It connects
#    out to LiveKit Cloud, so it needs no open port.
cp ./deploy/voice-livekit.service /etc/systemd/system/voice-livekit.service

# 9. The speech-to-speech agent, and the page with all three agents on it.
sed "s|__HOST__|$HOST|g" ./deploy/voice-s2s.service > /etc/systemd/system/voice-s2s.service
cp ./deploy/voice-web.service /etc/systemd/system/voice-web.service

systemctl daemon-reload
systemctl enable -q voice-pipecat voice-s2s voice-web caddy
systemctl restart voice-pipecat voice-s2s voice-web
systemctl reload caddy || systemctl restart caddy
if grep -qE '^LIVEKIT_URL=.+' ./env && grep -qE '^LIVEKIT_API_SECRET=.+' ./env; then
  systemctl enable -q voice-livekit
  systemctl restart voice-livekit
  LIVEKIT="LiveKit worker running."
else
  systemctl disable -q --now voice-livekit 2>/dev/null || true
  LIVEKIT="LiveKit worker not started: no LiveKit Cloud keys in .env yet."
fi
rm -rf /tmp/voice-agent-deploy
echo "Deployed. Page with all three agents: https://$HOST. $LIVEKIT"
