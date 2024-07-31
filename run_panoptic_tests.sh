#!/bin/bash

json_path=/home/emartini/nas/MAEVE/dataset/panoptic-toolbox/trtpose3D/
sequence_name=$1

names=6.7
files=( "$json_path"$sequence_name.{6,7}.json)
topic=($sequence_name.{6,7})

echo ${topic[@]}

python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" \
        # --log FATAL > "tmp/$sequence_name_log.txt" &\

echo "here"
exit

python3 sync_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json" \
        --log FATAL > "tmp/$sequence_name_log.txt" &\

wait

python3 to_viewer.py $json_path$sequence_name".befine."$names".json"  \
        --rotation 180 --output $json_path$sequence_name".befine."$names".viewer.json" >> "tmp/$sequence_name_log.txt"\

python3 to_viewer.py $json_path$sequence_name".cometh."$names".json"  \
        --rotation 180 --output $json_path$sequence_name".cometh."$names".viewer.json" >> "tmp/$sequence_name_log.txt"\

names=6.7.8
files=( "$json_path"$sequence_name.{6,7,8}.json)
topic=($sequence_name.{6,7,8})

echo ${topic[@]}

python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" \
        --log FATAL > "tmp/$sequence_name_log.txt" &\

python3 sync_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json" \
        --log FATAL > "tmp/$sequence_name_log.txt" &\

wait

python3 to_viewer.py $json_path$sequence_name".befine."$names".json"  \
        --rotation 180 --output $json_path$sequence_name".befine."$names".viewer.json" >> "tmp/$sequence_name_log.txt"\

python3 to_viewer.py $json_path$sequence_name".cometh."$names".json"  \
        --rotation 180 --output $json_path$sequence_name".cometh."$names".viewer.json" >> "tmp/$sequence_name_log.txt"\



names=6.7.8.9
files=( "$json_path"$sequence_name.{6,7,8,9}.json)
topic=($sequence_name.{6,7,8,9})

echo ${topic[@]}

python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" \
        --log FATAL > "tmp/$sequence_name_log.txt" &\

python3 sync_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json" \
        --log FATAL > "tmp/$sequence_name_log.txt" &\

wait

python3 to_viewer.py $json_path$sequence_name".befine."$names".json"  \
        --rotation 180 --output $json_path$sequence_name".befine."$names".viewer.json" >> "tmp/$sequence_name_log.txt"\

python3 to_viewer.py $json_path$sequence_name".cometh."$names".json"  \
        --rotation 180 --output $json_path$sequence_name".cometh."$names".viewer.json" >> "tmp/$sequence_name_log.txt"\

names=6.7.8.9.10
files=( "$json_path"$sequence_name.{6,7,8,9,10}.json)
topic=($sequence_name.{6,7,8,9,10})

echo ${topic[@]}

python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" \
        --log FATAL > "tmp/$sequence_name_log.txt" &\

python3 sync_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json" \
        --log FATAL > "tmp/$sequence_name_log.txt" &\

wait

python3 to_viewer.py $json_path$sequence_name".befine."$names".json"  \
        --rotation 180 --output $json_path$sequence_name".befine."$names".viewer.json" >> "tmp/$sequence_name_log.txt"\

python3 to_viewer.py $json_path$sequence_name".cometh."$names".json"  \
        --rotation 180 --output $json_path$sequence_name".cometh."$names".viewer.json" >> "tmp/$sequence_name_log.txt"\