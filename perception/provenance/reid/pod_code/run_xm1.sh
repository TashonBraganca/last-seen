source /dev/shm/last-seen-hack/reid/code/run_env.sh; cd $S/code
$PY eval_xmodal.py --model clipreid:$S/weights/MSMT17_clipreid_ViT-B-16_60.pth --name xm_base --market_cells clean_128,dim_48
$PY eval_xmodal.py --model agw:$S/weights/agw/sysu_awg_p4_n8_lr_0.1_seed_0.t --name xm_agw --market_cells clean_128,clean_64,gray_128,gray_64,nir_proxy_128,nir_proxy_64,dim_nir_64,dim_gray_64
