#!/bin/bash
# usage: launch.sh <logname> <args...>   runs python detached, log in $S/logs
source /dev/shm/last-seen-hack/reid/code/run_env.sh
cd $S/code
log=$S/logs/$1.log; shift
setsid nohup $PY "$@" > $log 2>&1 < /dev/null &
echo "pid $! log $log"
