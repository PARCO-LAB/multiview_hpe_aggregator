# !/bin/bash

json_path=/home/emartini/nas/MAEVE/dataset/panoptic-toolbox/trtpose3D/
sequence_name=$1

# # # # ------------------------------------------------------------------------------
# # # # One camera

names=6
files=( "$json_path"$sequence_name.6.json)
topic=($sequence_name.6)
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json" >> "tmp/$sequence_name_log.txt"&
wait
names=7
files=( "$json_path"$sequence_name.7.json)
topic=($sequence_name.7)
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json" >> "tmp/$sequence_name_log.txt"&
wait
names=8
files=( "$json_path"$sequence_name.8.json)
topic=($sequence_name.8)
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json" >> "tmp/$sequence_name_log.txt"&
wait
wait
names=9
files=( "$json_path"$sequence_name.9.json)
topic=($sequence_name.9)
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json" >> "tmp/$sequence_name_log.txt"&

wait
names=10
files=( "$json_path"$sequence_name.10.json)
topic=($sequence_name.10)
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json" >> "tmp/$sequence_name_log.txt"&

wait
# # # # # ------------------------------------------------------------------------------
# # # # # Two cameras

wait
names=6.7
files=( "$json_path"$sequence_name.{6,7}.json)
topic=($sequence_name.{6,7})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json" >> "tmp/$sequence_name_log.txt"&

wait
names=6.8
files=( "$json_path"$sequence_name.{6,8}.json)
topic=($sequence_name.{6,8})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=6.9
files=( "$json_path"$sequence_name.{6,9}.json)
topic=($sequence_name.{6,9})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=6.10
files=( "$json_path"$sequence_name.{6,10}.json)
topic=($sequence_name.{6,10})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=7.8
files=( "$json_path"$sequence_name.{7,8}.json)
topic=($sequence_name.{7,8})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=7.9
files=( "$json_path"$sequence_name.{7,9}.json)
topic=($sequence_name.{7,9})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=7.10
files=( "$json_path"$sequence_name.{7,10}.json)
topic=($sequence_name.{7,10})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=8.9
files=( "$json_path"$sequence_name.{8,9}.json)
topic=($sequence_name.{8,9})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=8.10
files=( "$json_path"$sequence_name.{8,10}.json)
topic=($sequence_name.{8,10})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=9.10
files=( "$json_path"$sequence_name.{9,10}.json)
topic=($sequence_name.{9,10})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait

# # # # # # ------------------------------------------------------------------------------
# # # # # # Three cameras

wait
names=6.7.8
files=( "$json_path"$sequence_name.{6,7,8}.json)
topic=($sequence_name.{6,7,8})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=6.7.9
files=( "$json_path"$sequence_name.{6,7,9}.json)
topic=($sequence_name.{6,7,9})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=6.7.10
files=( "$json_path"$sequence_name.{6,7,10}.json)
topic=($sequence_name.{6,7,10})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=6.8.9
files=( "$json_path"$sequence_name.{6,8,9}.json)
topic=($sequence_name.{6,8,9})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=6.8.10
files=( "$json_path"$sequence_name.{6,8,10}.json)
topic=($sequence_name.{6,8,10})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=6.9.10
files=( "$json_path"$sequence_name.{6,9,10}.json)
topic=($sequence_name.{6,9,10})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=7.8.9
files=( "$json_path"$sequence_name.{7,8,9}.json)
topic=($sequence_name.{7,8,9})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=7.8.10
files=( "$json_path"$sequence_name.{7,8,10}.json)
topic=($sequence_name.{7,8,10})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=7.9.10
files=( "$json_path"$sequence_name.{7,9,10}.json)
topic=($sequence_name.{7,9,10})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=8.9.10
files=( "$json_path"$sequence_name.{8,9,10}.json)
topic=($sequence_name.{8,9,10})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &
wait

# ------------------------------------------------------------------------------
# Four cameras

wait
names=6.7.8.9
files=( "$json_path"$sequence_name.{6,7,8,9}.json)
topic=($sequence_name.{6,7,8,9})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=6.7.8.10
files=( "$json_path"$sequence_name.{6,7,8,10}.json)
topic=($sequence_name.{6,7,8,10})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=6.7.9.10
files=( "$json_path"$sequence_name.{6,7,9,10}.json)
topic=($sequence_name.{6,7,9,10})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
wait
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=6.8.9.10
files=( "$json_path"$sequence_name.{6,8,9,10}.json)
topic=($sequence_name.{6,8,9,10})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
wait
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait
names=7.8.9.10
files=( "$json_path"$sequence_name.{7,8,9,10}.json)
topic=($sequence_name.{7,8,9,10})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
wait
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

# # # # # # ------------------------------------------------------------------------------
# # # # # # Five cameras

wait
names=6.7.8.9.10
files=( "$json_path"$sequence_name.{6,7,8,9,10}.json)
topic=($sequence_name.{6,7,8,9,10})
echo ${topic[@]}
python3 sync_dynamic_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".cometh."$names".json" --log FATAL  >> "tmp/$sequence_name_log.txt" &
wait
python3 sync_befine_aggregator.py \
        --sources ${files[@]} \
        --topics befine/${topic[@]} \
        --output $json_path$sequence_name".befine."$names".json"  >> "tmp/$sequence_name_log.txt" &

wait