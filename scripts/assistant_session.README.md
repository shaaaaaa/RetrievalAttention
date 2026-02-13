Assistant session script

Purpose
- This provides a ready-to-run command session script `scripts/assistant_session.sh` that the assistant will execute to build the native extensions and run the reproducer with the debugging environment.

How to use
1. Edit `scripts/assistant_session.sh` and set the top section variables to match your environment:
   - `CUDA_VISIBLE_DEVICES` (e.g. "4,5,6,7")
   - `CONDA_ENV_NAME` if you want the script to activate a conda environment
   - `CUDA_VISIBLE_SH` path if you need to source a local cuda_visible.sh
2. Save your changes.
3. Tell the assistant "我已配置好，开始运行" and I'll execute the script and monitor the logs for the error keyword.

Notes
- The script by default sets `TORCH_USE_CUDA_DSA=1`, `RETROINFER_DEBUG=1` and `CUDA_LAUNCH_BLOCKING=1` for stronger diagnostics. Edit these if you want a different configuration.
- The script will write logs to `benchmark/ruler/ruler_run_assistant.log` and will automatically kill the reproducer process if the log contains the string `CUDA error: an illegal memory access was encountered`.
- Do not run the script yourself unless you want to—tell me when you've finished editing and I'll run it.
