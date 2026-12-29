# Source in a job on DAIC (ENV_SH=$HOME/seahorse_colearn/Seahorse/slurm/daic_env.sh). The cluster's container
# (reformir_cu128.sif, read-only: torch 2.7.1+cu128, but transformers 4.46) with DelftBlue's pinned packages
# mounted on top from pkgs.sqsh; python / pytest in the job scripts then run inside it.
S=$HOME/seahorse_colearn            # symlink to my folder on the colearn share (the home quota is 5 MB)
SIF=/tudelft.net/staff-groups/ewi/st/reformir-self-play/reformir_cu128.sif
export HF_HOME=$S/hf_cache OLLAMA_SRC=$S/ollama HF_HUB_OFFLINE=1
_incontainer() {
  apptainer exec --nv --bind /tudelft.net --bind "$S/pkgs.sqsh:/seahorse_pkgs:image-src=/" \
    --env PYTHONPATH=/seahorse_pkgs:$REPO/src "$SIF" "$@"
}
python() { _incontainer python "$@"; }
pytest() { _incontainer python -m pytest "$@"; }
