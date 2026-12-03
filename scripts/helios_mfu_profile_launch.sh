#!/usr/bin/env bash
# helios MFU profile (2026-12-03): why feature_compare2 on helios gets ~12% MFU against ~28% for h12 on lem.
# 3 helios jobs, 300 steps each with timers_ms + kernel profile, scripts/node_probe.sh before training (lines in the slurm log):
#   2 GPU micro 32 (twin of lem hmslgydj), 4 GPU micro 16 GA 4 (as feature_compare2 ran), 4 GPU micro 32 GA 2.
# Each <=1 h (FineWeb indexing ~20 min). Run from the repo root; every line also pastes on its own.
# "Failed to get job ID from sbatch output" can be false (slow sbatch): check squeue before resubmitting.
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_profile_ws2_mb32
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_profile_ws4_mb16
pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_helios_profile_ws4_mb32
# lem twin of ws4_mb16 (4 H100, 45 min), once the lem pd03 file quota is freed:
# pixi run python run_exp.py --config-path configs/jm/mfu --config-name h12_lem_profile_ws4_mb16
