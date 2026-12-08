#!/usr/bin/env bash
# mup_depth sweep (2026-12-08): SP vs width rule on the H family (n_blocks = h), h4-h28, 1B tokens per run, lem; 300 runs, ~700 GPU-h.
# Run from the repo root once these configs have landed; every line also pastes on its own.
# "Failed to get job ID from sbatch output" can be false (slow sbatch): check squeue before resubmitting.
pixi run python run_exp.py --config-path configs/jm/feature --config-name mup_depth_dense_adamw_1gpu
pixi run python run_exp.py --config-path configs/jm/feature --config-name mup_depth_moe_adamw_1gpu
pixi run python run_exp.py --config-path configs/jm/feature --config-name mup_depth_dense_muon_1gpu
pixi run python run_exp.py --config-path configs/jm/feature --config-name mup_depth_moe_muon_1gpu
pixi run python run_exp.py --config-path configs/jm/feature --config-name mup_depth_dense_adamw_4gpu
pixi run python run_exp.py --config-path configs/jm/feature --config-name mup_depth_moe_adamw_4gpu
pixi run python run_exp.py --config-path configs/jm/feature --config-name mup_depth_dense_muon_4gpu
pixi run python run_exp.py --config-path configs/jm/feature --config-name mup_depth_moe_muon_4gpu
