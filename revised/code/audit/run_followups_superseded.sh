#!/bin/bash
# SUPERSEDED - kept as a record only; do not run.
# Original follow-up queue: seeds 2-3 (four Q1 test refits) after each model's main run, then neural
# simulations with Tail-GAN v2.1 and DDPM. The seed runs completed; the neural simulations were stopped
# before any output was saved (protocol Change 5). The DDPM simulations reported in the paper were run
# separately with: sim_study.py --design A|B --n 17520 --gens DDPM --reps 0-3 --R 5 --tag ddpm --cfg ...
cd "$(dirname "$0")/.."
TGC="dict(iters=10000, batch=500, lr_g=1e-4, lr_d=1e-4)"
DDC="dict(iters=6000, batch=128, lr=2e-4, T=200, ch=96, transform='none')"
( until grep -q ALL_NEURAL_main_DONE ../outputs/logs/neural_tg_main.log; do sleep 120; done
  GENS=TG TG_CFG="$TGC" DDPM_CFG="dict()" MODE=seeds W=3 ./run_all_neural.sh > ../outputs/logs/neural_tg_seeds.log 2>&1 ) &
( until grep -q ALL_NEURAL_main_DONE ../outputs/logs/neural_ddpm_main.log; do sleep 120; done
  GENS=DDPM TG_CFG="dict()" DDPM_CFG="$DDC" MODE=seeds W=3 ./run_all_neural.sh > ../outputs/logs/neural_ddpm_seeds.log 2>&1 ) &
wait
for des in A B; do
  ../.venv/bin/python sim_study.py --design $des --n 17520 --gens TG,DDPM --reps 0-3 --R 5 --tag neural \
     --cfg "{'TG': $TGC, 'DDPM': $DDC}" 2>&1 | grep --line-buffered -v -i "warn\|nanmean\|detach"
done
echo FOLLOWUPS_DONE
