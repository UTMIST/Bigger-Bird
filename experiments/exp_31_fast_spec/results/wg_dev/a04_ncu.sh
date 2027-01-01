which ncu; ncu --version | tail -1
ncu --kernel-name regex:"wg_kernel|read_kernel" --launch-skip 2 --launch-count 1 --section SpeedOfLight --section WarpStateStats --section SchedulerStats --section Occupancy --section LaunchStats --section MemoryWorkloadAnalysis python -m experiments.exp_31_fast_spec.prof_wg 1048576 16 wg 2>&1 | grep -v "^==PROF==" | tail -120
