export PYTHONPATH=/scratch/dwjj/bbdev:/cvmfs/soft.computecanada.ca/easybuild/python/site-packages:/cvmfs/soft.computecanada.ca/custom/python/site-packages
timeout 900 python -m experiments.exp_31_fast_spec.prof_draft 32768 wg 2>&1 | grep -v -iE "warn|^\s*$|Loading weights" | tail -70
