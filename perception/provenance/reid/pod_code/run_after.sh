source /dev/shm/last-seen-hack/reid/code/run_env.sh; cd $S/code
until grep -q "ALL DONE" $S/logs/run_serial.log; do sleep 15; done
$PY val_select.py base=$S/weights/MSMT17_clipreid_ViT-B-16_60.pth,A_s1=$S/ckpt/A_s1/final.pth,A_s2=$S/ckpt/A_s2/final.pth,B_s1=$S/ckpt/B_s1/final.pth,B_s2=$S/ckpt/B_s2/final.pth > $S/logs/val_select.log 2>&1
$PY -I compare_ab.py > $S/logs/compare_ab.log 2>&1
echo "$(date -u +%T) AFTER DONE"
