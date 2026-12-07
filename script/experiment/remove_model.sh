#!/bin/bash

# MODELS=("TGAT" "TGN" "GraphMixer" "CTAN")
MODELS=("CTAN")
SEEDS=(1 2 3)
LRS=(0.0001 0.0005)
NES=(0 1)

for MODEL in "${MODELS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        for LR in "${LRS[@]}"; do
            for NE in "${NES[@]}"; do
                echo "Running: model=$MODEL, seed=$SEED, lr=$LR, ne=$NE"

                python -m app.experiment.check_experiment \
                    --app_num 4 \
                    --experiment_name TR-NE \
                    --model_name "$MODEL" \
                    --seed "$SEED" \
                    --lr "$LR" \
                    --neural_execution "$NE" 
            done
        done
    done
done