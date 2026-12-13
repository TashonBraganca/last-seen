#!/bin/bash
# strictly one GPU job at a time (7.5 GB total cap)
source /dev/shm/last-seen-hack/reid/code/run_env.sh; cd $S/code
while kill -0 1071995 2>/dev/null; do sleep 10; done
echo "$(date -u +%T) A_s1 train finished"
ev() { echo "$(date -u +%T) eval $1"; $PY eval_reid.py --ckpt $2 --name $1 > $S/logs/eval_$1.log 2>&1; echo "$(date -u +%T) eval $1 exit $?"; }
tr() { echo "$(date -u +%T) train $1 $2"; $PY train_reid.py --arm $1 --seed $2 --epochs 20 --out $S/ckpt/$1_s$2 > $S/logs/train_$1_s$2.log 2>&1; echo "$(date -u +%T) train $1_s$2 exit $?"; }
ev base_msmt17_frozen $S/weights/MSMT17_clipreid_ViT-B-16_60.pth
tr B 1
ev A_s1 $S/ckpt/A_s1/final.pth
ev B_s1 $S/ckpt/B_s1/final.pth
tr A 2
tr B 2
ev A_s2 $S/ckpt/A_s2/final.pth
ev B_s2 $S/ckpt/B_s2/final.pth
echo "$(date -u +%T) xmodal"
$PY eval_xmodal.py --model clipreid:$S/weights/MSMT17_clipreid_ViT-B-16_60.pth --name xm_base --tests llvip_same --market_cells clean_128,dim_48 > $S/logs/xm_base.log 2>&1
$PY eval_xmodal.py --model agw:$S/weights/agw/sysu_awg_p4_n8_lr_0.1_seed_0.t --name xm_agw --tests llvip_same --market_cells clean_128,clean_64,gray_128,gray_64,nir_proxy_128,nir_proxy_64,dim_nir_64,dim_gray_64 > $S/logs/xm_agw.log 2>&1
for r in A_s1 B_s1; do $PY eval_xmodal.py --model clipreid:$S/ckpt/$r/final.pth --name xm_$r --tests llvip_same > $S/logs/xm_$r.log 2>&1; done
echo "$(date -u +%T) ALL DONE"
