#!/bin/bash
set -e
source /scratch/bwei2/InterpretSelfPlayLLM/env.sh
cd /scratch/bwei2/InterpretSelfPlayLLM
P="python scripts/stage2_graft.py"
$P --base base --donor azr --mlp-layers 12-14,16-25 --out /scratch/bwei2/grafts/base+azr_mlp13
$P --base base --donor azr --mlp-layers 12-14,16-25 --heads 19.2,13.6,18.23 --out /scratch/bwei2/grafts/base+azr_top16
$P --base base --donor azr --neurons outputs/stage2/neurons/base_from_azr/decisive/sets/rankings.npz:md_all:4096 --out /scratch/bwei2/grafts/base+azr_neur4096
$P --base base --donor azr --mlp-layers all --out /scratch/bwei2/grafts/base+azr_mlp_all
$P --base base --donor azr --attn-layers all --out /scratch/bwei2/grafts/base+azr_attn_all
$P --base azr --donor base --mlp-layers 12-14,16-25 --out /scratch/bwei2/grafts/azr+base_mlp13
$P --base base --donor azr --mlp-layers 0-11,26 --out /scratch/bwei2/grafts/base+azr_mlp_ctrl13
