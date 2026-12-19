# Job scripts of documents/notes/context_extension.md

Run from this machine or from LEM as noted; copies of the LEM-side ones live in
`<D>/jobs/` (`<D>` = `/lustre/pd03/plgrid/plgllmefficont3/nano/$USER/ctx_extend`).

| Script | Where | What |
|---|---|---|
| `submit_ctx.sh <config> [overrides]` | here, from the `ctx_extend` worktree | `run_exp.py` in two halves: the local half pushes the cemetery branch with no secrets in the environment and stops; the cluster half clones it on LEM and runs `sbatch exp.job` with the W&B key read from stdin. `CFG_DIR=standard` for a config outside `configs/ctx_extend/`; `DEPEND=afterok:<job id>` holds the run until that job ends well (S7's F2 after F1) |
| `s2_submit.sh` | LEM | S2: zero-shot at 8k of the four h12 start exports, one job per model |
| `s2_f61hxi18_resubmit.sh` | LEM | S2 for `f61hxi18` with LEM's FineWeb as the 2k set (its export names entropy's) |
| `score_exports.sh <code dir name> <export>...` | LEM | one job per finished run: `eval_settings.py` as the run left the model, with `--holdout2k --probes` |
| `score_controls.sh <code dir name> "<setting>" <export>...` | LEM | the controls: their own 2k loss as trained, and 8k zero-shot with the family's start setting, with the probes; two jobs per control |
| `score_after.sh <code dir name> <job id> <W&B id> <export> export\|control ["<setting>"]` | LEM | the jobs of `score_exports.sh` (mode `export`, at 8,193) or `score_controls.sh` (mode `control`) for a run still training, held until its job ends well (`afterok`) and dropped if it does not |
| `s5b_ame_submit.sh [code dir name]` | LEM | S5b, AME: zero-shot at 8k of the h16 `gqa` and `gqka` start exports, S2's five settings |
| `s5b_dense_submit.sh [code dir name]` | LEM | S5b, dense: zero-shot at 8k of S5a's `s6i0dv6j`, plain RoPE and ABF |
