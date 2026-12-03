#!/usr/bin/env bash
# Cluster MFU profile (2026-12-03): why feature_compare2 on helios gets ~12% MFU against ~28% for h12 on lem.
# 200 steps each with timers_ms + kernel profile on a 2-file FineWeb copy in /tmp; scripts/node_probe.sh runs first
# (probe lines in the slurm log). W&B tag cluster_mfu_profile. Each <=20 min. Every line also pastes on its own.
# "Failed to get job ID from sbatch output" can be false (slow sbatch): check squeue before resubmitting.
# helios: 2 GPU micro 32 (twin of lem hmslgydj), 4 GPU micro 16 GA 4 (as feature_compare2 ran), 4 GPU micro 32 GA 2
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_profile_ws4_mb16
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_profile_ws2_mb32
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_profile_ws4_mb32
# entropy h100 (3 GPUs free via lukaskoz preemption): 2 GPU micro 32, 2 GPU micro 16 GA 4
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_entropy_profile_ws2_mb32
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_entropy_profile_ws2_mb16
# lem twin of helios ws4_mb16, once the lem pd03 file quota is freed:
# pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_lem_profile_ws4_mb16
