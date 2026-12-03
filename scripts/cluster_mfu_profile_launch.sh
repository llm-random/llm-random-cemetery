#!/usr/bin/env bash
# Cluster MFU profile (2026-12-03): why feature_compare2 on helios gets ~12% MFU against ~28% for h12 on lem.
# 200 steps each with timers_ms + kernel profile on a 2-file FineWeb copy; scripts/node_probe.sh runs first
# (probe lines in the slurm log). W&B tag cluster_mfu_profile. Each <=15 min. Every line also pastes on its own.
# "Failed to get job ID from sbatch output" can be false (slow sbatch): check squeue before resubmitting.
# Don't edit this checkout while run_exp runs from it: its git checkout -f restore reverts the edit.
# ws1 = one GPU, no NCCL (per-GPU compute + host cost); mb16 = feature_compare2's micro batch.
# helios: 1-GPU jobs use QoS now (starts at once, 1 GPU per user); ws4 is the shape feature_compare2 ran
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_profile_ws1_mb16
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_profile_ws1_mb32
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_profile_ws4_mb16
# entropy h100 (preempts lukaskoz_h100 jobs; 3 GPUs free on 2026-12-03)
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_entropy_profile_ws2_mb32
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_entropy_profile_ws1_mb16
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_entropy_profile_ws1_mb32
# lem (the 2-GPU micro-32 reference is run hmslgydj)
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_lem_profile_ws4_mb16
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_lem_profile_ws1_mb16
# spare shapes, not run: h12_helios_profile_ws2_mb32, h12_helios_profile_ws4_mb32, h12_entropy_profile_ws2_mb16
