#!/bin/bash
# Interaction test
# python3 sync_dynamic_aggregator.py \
#         --sources "tmp/json/interaction_"$2p/jetsonzed0{5,6,7,8,9}.worldview.json \
#         --topics befine/jetsonzed0{5,6,7,8,9} \
#         --output "tmp/json/interaction_"$2p"/"$1".json" \
#         --log FATAL > "tmp/interaction_"$2"p_log.txt" \

# python3 COMETH/to_viewer.py tmp/json/interaction_$2p/$1.json  \
#         --output "tmp/json/interaction_"$2p"/"$1".viewer.json" >> "tmp/interaction_"$2"p_log.txt"\

# # Test with FLK as input
# python3 sync_dynamic_aggregator.py \
#         --sources "tmp/json/interaction_"$2p/jetsonzed0{5,6,7,8,9}.worldview.flk.json \
#         --topics befine/jetsonzed0{5,6,7,8,9} \
#         --output "tmp/json/interaction_"$2p"/"$1".json" \
#         --log FATAL > "tmp/interaction_"$2"p_log.txt" \

# BEFINE 24-06-05
# python3 sync_dynamic_aggregator.py \
#         --sources tmp/BEFINE_2024-06-05/stefano/jetsonzed0{5,6,7,8,9}.worldview.json \
#         --topics befine/jetsonzed0{5,6,7,8,9} \
#         --output "tmp/BEFINE_2024-06-05/"$1".json" \
#         --log FATAL > "tmp/BEFINE_2024-06-05_log.txt" \

# python3 COMETH/to_viewer.py tmp/BEFINE_2024-06-05/$1.json  \
#         --output "tmp/BEFINE_2024-06-05/"$1".viewer.json" >> "tmp/BEFINE_2024-06-05_log_2.txt"\

# PANOPTIC from input
# python3 sync_aggregator.py \
#         --sources ../nas/MAEVE/dataset/panoptic-toolbox/trtpose3D/161029_sports1.{6,7,8,9}.json \
#         --topics befine/161029_sports1.{6,7,8,9} \
#         --output "tmp/161029_sports1/"$1".json" \
python3 to_viewer.py tmp/161029_sports1/$1.json  \
        --rotation 180 --output "tmp/161029_sports1/"$1".viewer.json" >> "tmp/161029_sports1_log_2.txt"\


# python3 sync_dynamic_aggregator.py \
#         --sources ../nas/MAEVE/dataset/panoptic-toolbox/trtpose3D/161029_sports1.{6,7,8,9}.json \
#         --topics befine/161029_sports1.{6,7,8,9} \
#         --output "tmp/161029_sports1/"$1".json" \
#         --log FATAL > "tmp/161029_sports1_log.txt" \

# python3 to_viewer.py tmp/161029_sports1/$1.json  \
#         --rotation 180 --output "tmp/161029_sports1/"$1".viewer.json" >> "tmp/161029_sports1_log_2.txt"\

