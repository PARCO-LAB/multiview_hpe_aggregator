#!/bin/bash

NAS=~/nas
SEQUENCE=befine_7cam_kuka
# SEQUENCE=test
SEQUENCE=befine_7cam_multip

python3 json_publisher.py \
    -s $NAS/MAEVE/BEFINE/ice_demo_7cam/jetsonzed0{3,4,5,6,7,8,9}/${SEQUENCE}_world.json \
    -t befine/jetsonzed0{3,4,5,6,7,8,9} \
    --extrinsics $NAS/MAEVE/BEFINE/ice_demo_7cam/jetsonzed0{3,4,5,6,7,8,9}/extrinsics.txt \
    --intrinsics $NAS/MAEVE/BEFINE/ice_demo_7cam/jetsonzed0{3,4,5,6,7,8,9}/intrinsics.txt \
    --is25d {1,1,1,1,1,1,1} \
    -p mqtt \
    --loop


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