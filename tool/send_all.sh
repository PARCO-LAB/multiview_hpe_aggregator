#!/bin/bash

NAS=~/nas
SEQUENCE=befine_7cam_kuka
# SEQUENCE=test
SEQUENCE=befine_7cam_multip

    # -s /home/saldegheri/git/multiview_hpe_aggregator/tool/interaction3_jetsonzed0{5,9}_390.json \
    # -t befine/jetsonzed05 befine/jetsonzed09 \
python3 json_publisher.py \
    -s /home/saldegheri/git/lib_maeve_py_new/data/interaction_3p/json/jetsonzed0{5,9}.worldview.json \
    -t befine/jetsonzed0{5,9} \
    --extrinsics $NAS/MAEVE/BEFINE/ice_demo_7cam/jetsonzed0{5,9}/extrinsics.txt \
    --intrinsics $NAS/MAEVE/BEFINE/ice_demo_7cam/jetsonzed0{5,9}/intrinsics.txt \
    --is25d 0 0 \
    -p mqtt \
    --multiplier 1 \
    --patch \
    --loop 
# python3 json_publisher.py \
#     -s ~/git/lib_maeve_py_new/data/interaction_3p/json/jetsonzed0{5,6,7,8,9}.worldview.json \
#     -t befine/jetsonzed0{5,6,7,8,9} \
#     --extrinsics $NAS/MAEVE/BEFINE/ice_demo_7cam/jetsonzed0{5,6,7,8,9}/extrinsics.txt \
#     --intrinsics $NAS/MAEVE/BEFINE/ice_demo_7cam/jetsonzed0{5,6,7,8,9}/intrinsics.txt \
#     --is25d {0,0,0,0,0} \
#     -p mqtt \
#     --multiplier 0.3 \
#     --loop


# python3 json_publisher.py \
#     -s $NAS/MAEVE/BEFINE/ice_demo_7cam/jetsonzed0{5,5}/${SEQUENCE}.json \
#     -t befine/jetsonzed0{3,4} \
#     --extrinsics $NAS/MAEVE/BEFINE/ice_demo_7cam/jetsonzed0{5,5}/extrinsics.txt \
#     --intrinsics $NAS/MAEVE/BEFINE/ice_demo_7cam/jetsonzed0{5,5}/intrinsics.txt \
#     --is25d {0,1} \
#     -p mqtt \
#     --loop


# python3 json_publisher.py \
#     -s $NAS/MAEVE/BEFINE/ice_demo_7cam/jetsonzed0{5,5,5}/${SEQUENCE}_world.json \
#     -t befine/jetsonzed0{5_25d,8,9} \
#     --extrinsics $NAS/MAEVE/BEFINE/ice_demo_7cam/jetsonzed0{5,5,5}/extrinsics.txt \
#     --intrinsics $NAS/MAEVE/BEFINE/ice_demo_7cam/jetsonzed0{5,5,5}/intrinsics.txt \
#     --is25d {0,0,1} \
#     -p mqtt \
#     --loop

# python3 json_publisher.py \
#     -s $NAS/MAEVE/BEFINE/ice_demo_7cam/jetsonzed0{9,9}/${SEQUENCE}_world.json \
#     -t befine/jetsonzed0{5_25d,9} \
#     --extrinsics $NAS/MAEVE/BEFINE/ice_demo_7cam/jetsonzed0{9,9}/extrinsics.txt \
#     --intrinsics $NAS/MAEVE/BEFINE/ice_demo_7cam/jetsonzed0{9,9}/intrinsics.txt \
#     --is25d {0,0} \
#     -p mqtt \
#     --loop