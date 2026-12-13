source /dev/shm/last-seen-hack/reid/code/run_env.sh; cd $S/code
until grep -q "HELDOUT DONE" $S/logs/run_heldout.log; do sleep 15; done
$PY eval_xmodal_v2.py --model agw:$S/weights/agw/sysu_awg_p4_n8_lr_0.1_seed_0.t --name xm_agw --tests llvip_same --market_cells clean_128,clean_64,gray_128,gray_64,nir_proxy_128,nir_proxy_64,dim_nir_64,dim_gray_64 > $S/logs/xm_agw_v2.log 2>&1
echo "$(date -u +%T) AGW DONE exit $?"
