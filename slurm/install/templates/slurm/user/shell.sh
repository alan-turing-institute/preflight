# User-space Slurm on this machine (${root}, written by slurm/install/install.py apply).
export PATH=${bin}:$$PATH
export SLURM_SACK_SOCKET=${sack_socket}
export GPUJOBS_SITE=${site_copy}
export MANPATH=${man}:$${MANPATH:-}
