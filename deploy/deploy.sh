#!/bin/zsh
# Copy both agents to the VM and (re)start them. Run from your Mac:
#   zsh deploy/deploy.sh
# Sends the code and pipecat-agent/.env (the keys) only: no recordings, test
# output or local Python packages.
set -euo pipefail
cd "${0:A:h}/.."
GC=(--configuration=voice-agents --zone=us-central1-a)
VM=voice-agent

stage=$(mktemp -d)/voice-agent-deploy
mkdir -p $stage
rsync -a --exclude .venv --exclude .env --exclude out --exclude __pycache__ --exclude .DS_Store \
  pipecat-agent livekit-agent s2s-agent web deploy $stage/
cp pipecat-agent/.env $stage/env
chmod 600 $stage/env
COPYFILE_DISABLE=1 tar --no-mac-metadata --no-xattrs -czf $stage.tgz -C ${stage:h} voice-agent-deploy
rm -rf $stage

gcloud compute scp $GC --quiet $stage.tgz $VM:/tmp/voice-agent-deploy.tgz
rm -f $stage.tgz
gcloud compute ssh $GC --quiet $VM --command \
  'cd /tmp && tar xzf voice-agent-deploy.tgz && rm voice-agent-deploy.tgz && chmod 600 voice-agent-deploy/env && sudo bash voice-agent-deploy/deploy/install.sh'
