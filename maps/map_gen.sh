#!/bin/bash

start=101
last=500

for i in $(seq $start $last)
do
    ~/miniconda3/envs/rccar/bin/python ~/projects/p-iis/Intelligent-Systems-RLLAB/Intelligent-Systems-2025-Project/maps/random_trackgen.py --seed $i --name map$i
done

# maps=("map18" "map20" "map21" "map26" "map28" "map31" \
#       "map39" "map54" "map62" "map66" "map68" "map83" \
#       "map91" "map93")