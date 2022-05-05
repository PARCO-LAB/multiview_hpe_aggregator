import os
import json
from paho.mqtt import client as mqtt_client
import sys
from datetime import datetime, time
from time import sleep
from util import time_ns
from util import KEY_PUBLISH
import argparse
import configparser


parser = argparse.ArgumentParser(description="JsonPub", epilog="Mirco De Marchi & Michele Boldo")
parser.add_argument("--src",
                    "-s",
                    dest="source",
                    required=True,
                    help="Path to the source keypoints file")
parser.add_argument("--tstart",
                    "-t",
                    dest="tstart",
                    required=False,
                    help="Wait until time to start (format <DD/MM/YYYY HH:MM:SS>)",
                    default="00/00/00 00:00:00")
parser.add_argument("--clientid",
                    "-n",
                    dest="client_id",
                    required=False,
                    help="Client name",
                    default="nx")
parser.add_argument("--config",
                    "-c",
                    dest="config_file",
                    required=False,
                    help="path to configuration file with all settings",
                    default="defconfig.ini")
args = parser.parse_args()

def connect_mqtt(uri, port, client_id, username, password):
    def on_connect(client, userdata, flags, rc):
        if rc == 0:
            print("Connected to MQTT Broker!")
        else:
            print("Failed to connect, return code %d\n", rc)
    # Set Connecting Client ID
    client = mqtt_client.Client(client_id)
    client.username_pw_set(username, password)
    client.on_connect = on_connect
    client.connect(uri, port)
    return client

def publishing_loop(client, data, client_id="nvidia", tstart="00/00/00 00:00:00"):
    msg_count = 0
    topic = "/mqtt_maeve/multipose/kp3d/" + client_id
    index = 0
    # print(type(data[index]['timestamp']))
    # while data[index]['timestamp'] < tframe:
    #     print("skipped")
    #     index += 1
    start_time = tstart.split(' ')[-1]
    start_time = time(*(map(int, start_time.split(':'))))
    while start_time > datetime.today().time(): # you can add here any additional variable to break loop if necessary
        pass
        #sleep(1)# you can change 1 sec interval to any other

    for i in range(index, len(data) - 1): 
        data[i][KEY_PUBLISH] = time_ns()*1e-6
        msg = json.dumps(data[i])
        

        time_to_sleep = data[i+1]["timestamp"] - data[i]["timestamp"]

        result = client.publish(topic, msg)
        # result: [0, 1]
        status = result[0]
        # if status == 0:
        #     print(f"Send `{msg}` to topic `{topic}`")
        # else:
        #     print(f"Failed to send message to topic {topic}")
        print(time_to_sleep)
        msg_count += 1
        sleep(time_to_sleep/1000)

    i = len(data) - 1
    data[i][KEY_PUBLISH] = time_ns()*1e-6
    result = client.publish(topic, json.dumps(data[i]))
    sleep(time_to_sleep/1000)
    
    
def main():
    filepath = args.source
    client_id = args.client_id
    tstart = args.tstart
    config_file = os.path.join(os.path.dirname(__file__), args.config_file)
    if not os.path.exists(config_file):
        log.f("Configuration file do not find, exit")
        return

    config = configparser.ConfigParser(allow_no_value=True)
    config.read(config_file)

    uri = config["MQTT"]["uri"]
    port = config["MQTT"].getint("port")
    username = config["MQTT"]["username"]
    password = config["MQTT"]["password"]

    with open(filepath) as json_file:
        data = json.load(json_file)

    print("Number of frames to send: ", len(data))
    client = connect_mqtt(uri, port, client_id, username, password)
    client.loop_start()
    publishing_loop(client, data, client_id, tstart)

if __name__ == "__main__":
    main()