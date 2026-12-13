source /dev/shm/last-seen-hack/reid/code/run_env.sh; cd $S/code
until grep -q "AFTER DONE" $S/logs/run_after.log; do sleep 15; done
for r in base:$S/weights/MSMT17_clipreid_ViT-B-16_60.pth A_s1:$S/ckpt/A_s1/final.pth B_s1:$S/ckpt/B_s1/final.pth A_s2:$S/ckpt/A_s2/final.pth B_s2:$S/ckpt/B_s2/final.pth; do
  n=${r%%:*}; c=${r#*:}; $PY eval_heldout.py --ckpt $c --name ho_$n > $S/logs/ho_$n.log 2>&1; echo "$(date -u +%T) heldout $n exit $?"
done
echo "$(date -u +%T) HELDOUT DONE"
