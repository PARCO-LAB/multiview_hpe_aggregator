"""Copies the frames of the Kinect scenes from the NAS to a local disk, many at a time (each file takes 0.3 s, whatever its size).

    ~/collaborice_ws/.venv/bin/python bench/paper/prefetch.py <scene> ...      # to $PAPER_CACHE, detect.py reads them there
"""
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.expanduser('~/mqtt_maeve_cpp/tool'), os.path.expanduser('~/mqtt_maeve_cpp')]
import common as C  # noqa: E402

CACHE = os.environ.get('PAPER_CACHE', '/mnt/esterno/paper/kinect')


def copy(job):
    src, dst, offset, size = job
    if os.path.exists(dst):
        return
    if size is None:
        shutil.copyfile(src, dst + '.tmp')
    else:
        np.fromfile(src, np.uint8, size, offset=offset).tofile(dst + '.tmp')
    os.replace(dst + '.tmp', dst)


def main():
    from panoptic import DEPTH_H, DEPTH_W, PanopticKinectSource
    jobs, frame_bytes = [], DEPTH_H * DEPTH_W * 2
    for name in sys.argv[1:]:
        spec = json.load(open(os.path.join(C.DATA, name, 'frames.json')))
        for cam, (root, node) in enumerate(spec['source']):
            s, folder = PanopticKinectSource(root, node), '%s/%s/%d' % (CACHE, name, node)
            os.makedirs(folder, exist_ok=True)
            when, valid = dict((int(i), t) for i, t in s.frames), np.flatnonzero(s.depth_t > 0)
            for i in sorted({f[cam] for f in spec['frame'] if f[cam] >= 0}):
                jobs.append(('%s/kinectImgs/50_%02d/50_%02d_%08d.jpg' % (s.seq.root, node, node, i + 1), '%s/%d.jpg' % (folder, i), 0, None))
                j = valid[np.argmin(np.abs(s.depth_t[valid] - when[i]))]
                jobs.append((s.depth_file, '%s/%d.depth' % (folder, i), int(s.depth_i[j]) * frame_bytes, frame_bytes))
    start = time.time()
    with ThreadPoolExecutor(96) as pool:
        for k, _ in enumerate(pool.map(copy, jobs)):
            if k % 2000 == 0:
                print(k, 'of', len(jobs), '%.0f s' % (time.time() - start), flush=True)
    print('done', len(jobs), '%.0f s' % (time.time() - start))


if __name__ == '__main__':
    main()
