sudo GIT_SSH_COMMAND="ssh -i /home/xilinx/.ssh/id_ed25519_jkilgore" git pull

sudo python3 ./examples/snn_tuned_3_group_advanced_hw_delayed_exact_inh.py --datadir ./data/CA3_01 --skip_init --skip_break --runtime 3000 --inputdir ./data/complete_net_map

