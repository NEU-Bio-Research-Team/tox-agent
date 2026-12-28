#!/usr/bin/env bash
# Case Z: is the from-scratch sequence/graph encoder just under-trained? (encoder dropout 0.1; cosine schedule + EMA)
. "$(dirname "$0")/lib.sh"
run_three z "e,base,s,g,Z1_s_d01,Z1_g_d01,Z1_sg_d01,Z2_s_sched,Z2_g_sched,Z2_sg_sched"
summarize z e
