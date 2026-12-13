#!/bin/bash
source /dev/shm/last-seen-hack/reid/code/run_env.sh
cd $S/code
for seed in 1 2; do for arm in A B; do
  name=${arm}_s${seed}
  nv=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)
  echo "$(date -u +%T) start $name gpu_free_mib=$nv"
  $PY train_reid.py --arm $arm --seed $seed --epochs 20 --out $S/ckpt/$name > $S/logs/train_$name.log 2>&1
  echo "$(date -u +%T) train exit $? $name"
  setsid nohup $PY eval_reid.py --ckpt $S/ckpt/$name/final.pth --name $name > $S/logs/eval_$name.log 2>&1 < /dev/null &
done; done
wait
echo "$(date -u +%T) ALL DONE"
