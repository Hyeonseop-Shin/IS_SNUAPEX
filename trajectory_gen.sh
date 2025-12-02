#!/bin/bash

maps=("map18" "map20" "map21" "map26" "map28" "map31" "map39" "map54" "map62" "map66" "map68" "map83" "map91" "map93")
i=4

for m in {101..500}
do
    echo "Generating trajectory for map${m}, trial ${i}"
    # Publish with proper bash variable expansion. Wrap the full message in double quotes and
    # use single quotes inside for string values so the message parser receives strings properly.
    ros2 topic pub --once /query message/msg/Query "{id: '0', team: 'SNUAPEX', map: 'map${m}', trial: ${i}, exit: false}"
    sleep 20
done