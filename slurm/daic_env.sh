# Source in a job on DAIC (ENV_SH=~/seahorse_colearn/daic_env.sh; a copy of this file lives on the share).
# The share refuses chmod and the home quota is 5 MB, so the env and repo are one tar on the share, unpacked
# once per node to local disk (same path where it was built, so the venv stays valid).
S="/tudelft.net/staff-umbrella/reformir colearn/seahorse"
L=/tmp/vvjumle-seahorse
(
  flock 9
  if [ "$(cat $L/.stamp 2>/dev/null)" != "$(cat "$S/env.stamp")" ]; then
    rm -rf $L && mkdir -p $L && tar -C $L -xf "$S/env.tar" && cp "$S/env.stamp" $L/.stamp
  fi
) 9>$L.lock
source $L/venv/bin/activate
export HF_HOME="$S/hf_cache" OLLAMA_SRC="$S/ollama" HF_HUB_OFFLINE=1
