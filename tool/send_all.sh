#!/bin/bash

NAS=~/nas
SEQUENCE=befine_7cam_kuka
SEQUENCE=befine_7cam_multip

python3 json_publisher.py \
    -s $NAS/MAEVE/BEFINE/ice_demo_7cam/jetsonzed0{3,4,5,6,7,8,9}/${SEQUENCE}_world.json \
    -t befine/jetsonzed0{3,4,5,6,7,8,9} \
    -p mqtt \
    --loop
