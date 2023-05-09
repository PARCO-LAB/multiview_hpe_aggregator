#!/bin/bash

NAS=~/nas
SEQUENCE=befine_7cam_multip

python3 json_publisher.py \
    -s $NAS/MAEVE/BEFINE/ice_demo_7cam/jetsonzed0$1/befine_7cam_kuka_world.json \
    -t befine/jetsonzed0$1 \
    -p mqtt \
    --loop \
