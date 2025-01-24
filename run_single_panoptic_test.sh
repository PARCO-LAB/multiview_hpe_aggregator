#!/bin/bash

json_path=/home/emartini/nas/MAEVE/dataset/panoptic-toolbox/trtpose3D/
sequence_name=$1

names=6.7
files=( "$json_path"$sequence_name.{6,7}.json)
topic=($sequence_name.{6,7})

# names=8
# files=( "$json_path"$sequence_name.8.json)
# topic=($sequence_name.8)

# echo ${topic[@]}

# -----------------------------------------------------------------------------------------------------------------------

# python3 sync_dynamic_aggregator.py \
#         --sources ${files[@]} \
#         --topics befine/${topic[@]} \
#         --output $json_path$sequence_name".cometh."$names".json" --log DEBUG

# python3 to_viewer.py $json_path$sequence_name".cometh."$names".json"  \
#         --rotation 180 --output $json_path$sequence_name".cometh."$names".viewer.json" >> "tmp/$sequence_name_log.txt"

# python3 merge_json.py   $json_path$sequence_name".gt.viewer.json" \
#                         $json_path$sequence_name".cometh."$names".viewer.json" \
#                         $json_path$sequence_name".cometh."$names"_vs_gt.viewer.json"

# -----------------------------------------------------------------------------------------------------------------------

# python3 sync_befine_aggregator.py \
#         --sources ${files[@]} \
#         --topics befine/${topic[@]} \
#         --output $json_path$sequence_name".befine."$names".json" --log FATAL

# python3 to_viewer.py $json_path$sequence_name".befine."$names".json"  \
#         --rotation 180 --output $json_path$sequence_name".befine."$names".viewer.json" >> "tmp/$sequence_name_log.txt"

# python3 merge_json.py   $json_path$sequence_name".gt.viewer.json" \
#                         $json_path$sequence_name".befine."$names".viewer.json" \
#                         $json_path$sequence_name".befine."$names"_vs_gt.viewer.json"

# -----------------------------------------------------------------------------------------------------------------------

python3 sync_openptrack_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".openptrack."$names".json" --log DEBUG

# python3 to_viewer.py $json_path$sequence_name".openptrack."$names".json"  \
#         --rotation 180 --output $json_path$sequence_name".openptrack."$names".viewer.json" >> "tmp/$sequence_name_log.txt"

# python3 merge_json.py   $json_path$sequence_name".gt.viewer.json" \
#                         $json_path$sequence_name".openptrack."$names".viewer.json" \
#                         $json_path$sequence_name".openptrack."$names"_vs_gt.viewer.json"
