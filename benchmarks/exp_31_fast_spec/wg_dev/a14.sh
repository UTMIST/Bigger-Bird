timeout 900 python -m experiments.exp_31_fast_spec.prof_draft 32768 wg 2>&1 | grep -v -iE "warn|^\s*$" | tail -70
