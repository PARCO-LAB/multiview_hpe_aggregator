import json
from scipy.signal import savgol_filter
import numpy as np
from collections import deque

def data_to_numpy(l):
        l =  [[e if len(e) > 0 else [np.nan] * 3 for e in obj["con"]] for obj in l]
        return np.array(l)

def data_to_json(l):
    pass

def preprocess_to_filter(to_filter):
    
    np_arr = data_to_numpy(to_filter)
    filtered_out = []
    
    for i in range(0, 18):
        filtered_tmp = []  

        for j in range (0, 3):
            arr =  np_arr[:, i, j]  
            arr_filtered = savgol_filter(arr, 5, 2)
            filtered_tmp.append(arr_filtered[4])

        filtered_out.append(filtered_tmp)

    return filtered_out
        

def filter_loop(j):

    history = deque()
    to_filter = None
   
    counter = 0
    for i in j:
        print(len(history))
        if counter < 10:
            history.append(i)
            counter +=1
        else:
            to_filter = history.copy()
            out = {}
            out['timestamp'] = to_filter[4]['timestamp']
            out['con'] = preprocess_to_filter(to_filter)
            history.popleft()
            counter -= 1

            #print(out)
            #break





f = 'data_1.txt' #args.file

with open(f, 'r') as fd:
    j = json.load(fd)

filter_loop(j)