#!/bin/bash
# The app with only N% of one CPU core in total (cgroup throttle in 5 ms slices), like a machine
# that a game and OBS keep busy. Prints render ticks, tracked camera frames and face updates per second:
#   scripts/lowend.sh 35 target/release/avatar-rs --debug
q=$1; shift
AVATAR_TRACE=1 systemd-run --user --scope -q -p CPUQuota="$q%" -p CPUQuotaPeriodSec=5ms "$@" 2>&1 | grep --line-buffered "face updates"
