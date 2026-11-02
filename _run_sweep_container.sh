#!/bin/bash
cd /root/intfer
source /opt/intel/oneapi/setvars.sh --force
export INTFER_SYCL_LS=sycl-ls
export INTFER_MODEL=/root/data/models/intfer/Qwen3.8-27B-int2-v2.intifer
export INTFER_QUIET_LOAD=2.0
export INTFER_GATE_NO_BUILD=1
export INTFER_SWEEP_KNOBS="INTFER_WAVE_LAUNCH_FUSE:-,1|INTFER_DECODE1_WG:-,16|INTFER_XMX_WG:-,16|INTFER_LA_CONV_PREP_WG:-,64"
scripts/knob_sweep.sh "$INTFER_MODEL" 3
