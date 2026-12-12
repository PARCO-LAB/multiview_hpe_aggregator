"""Checks the batched (bevibe_agg/smplx/ik_batch.py) and numba (ik_numba.py) SMPL-X IK against the per-person solver
of the edge node (ik.py).

Runs the aggregator offline on a bench and, at every step, solves the people both ways from the same state (keypoints,
betas, previous rotations); prints the largest differences and the time of each.

    .venv/bin/python bench/check_ik_batch.py panoptic_160422_ultimatum1 [--steps 600]
"""
import argparse
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'bench'))

import sweep  # noqa: E402
from bevibe_agg.aggregator import Params  # noqa: E402
from bevibe_agg.offline import bases_from_topics, load_messages  # noqa: E402
from bevibe_agg.pipeline import Pipeline  # noqa: E402
from bevibe_agg.smplx.skeleton import KP  # noqa: E402
from bevibe_agg.smplx_fit import halpe26  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('bench')
    ap.add_argument('--steps', type=int, default=0, help='stop after this many steps (0 = all)')
    args = ap.parse_args()
    pairs = sweep.bench_pairs(args.bench)
    retained, msgs = load_messages(pairs)
    pipe = Pipeline(bases_from_topics([p.split('=', 1)[0] for p in pairs], '/3d'), Params(), '/3d', 'auto', 0.0,
                    smplx_model=sweep.SMPLX_MODEL)
    fit = pipe.output.smplx
    steps, people, t_ref, t_bat, t_nb = 0, 0, 0.0, 0.0, 0.0
    nworst = {'rotvec': 0.0, 'pelvis': 0.0}
    nbig = 0
    worst = {'rotvec': 0.0, 'pelvis': 0.0, 'joints': 0.0}
    mismatch = 0
    big = []
    for topic, m in retained + msgs:
        frame = pipe.decoder.feed(topic, m)
        if frame is None:
            if topic.endswith('/meta'):
                pipe.agg.centers = {n: c.center for n, c in pipe.decoder.cams.items()}
            continue
        pipe.agg.add_frame(frame)
        if not pipe.agg.due(frame.t):
            continue
        out, _ = pipe.agg.step(frame.t)
        items = [(pid, xyz, tr.ext) for pid, xyz, tr in out]
        if not items:
            continue
        kps, valids, betas, prevs, has = [], [], [], [], []
        for pid, xyz, ext in items:
            st = fit._state(pid)
            kp, valid = halpe26(xyz, ext)
            fit._shape(st, kp, valid)
            kps.append(kp)
            valids.append(valid)
            betas.append(st['betas'].copy())
            prevs.append(np.zeros((55, 3)) if st['prev'] is None else st['prev'])
            has.append(st['prev'] is not None)
        t0 = time.perf_counter()
        ref = [fit.ik.solve(kp, v, b, p if h else None) for kp, v, b, p, h in zip(kps, valids, betas, prevs, has)]
        t1 = time.perf_counter()
        valid = np.stack(valids)
        go = valid[:, KP['left_hip']] & valid[:, KP['right_hip']]
        rv, pel, ok = np.zeros((len(items), 55, 3)), np.zeros((len(items), 3)), np.zeros(len(items), bool)
        if go.any():
            rv[go], pel[go], ok[go] = fit.bik.solve(np.stack(kps)[go], valid[go], np.stack(betas)[go],
                                                    np.stack(prevs)[go], np.array(has)[go])
        t2 = time.perf_counter()
        nv = np.zeros((len(items), 55, 3)), np.zeros((len(items), 3)), np.zeros(len(items), bool)
        if go.any():
            r_, p_, o_, _ = fit._solve_numba(np.stack(kps)[go], valid[go], np.stack(betas)[go], np.stack(prevs)[go],
                                             np.array(has)[go])
            nv[0][go], nv[1][go], nv[2][go] = r_, p_, o_
        t3 = time.perf_counter()
        t_ref += t1 - t0
        t_bat += t2 - t1
        t_nb += t3 - t2
        for i, (pid, _, _) in enumerate(items):
            if (ref[i] is None) != (not ok[i]):
                mismatch += 1
                continue
            if ref[i] is None:
                continue
            r_rot, r_pel = ref[i]
            # compare rotations as matrices (a rotvec near 180 degrees can flip sign)
            from scipy.spatial.transform import Rotation
            d = np.abs(Rotation.from_rotvec(r_rot).as_matrix() - Rotation.from_rotvec(rv[i]).as_matrix()).max()
            worst['rotvec'] = max(worst['rotvec'], float(d))
            if d > 1e-3:
                big.append(d)
            worst['pelvis'] = max(worst['pelvis'], float(np.abs(r_pel - pel[i]).max()))
            jr = fit.skeleton.forward(r_rot, betas[i], r_pel - fit.skeleton.rest_joints(betas[i])[0])[0]
            jb = fit.bik.forward(rv[i:i + 1], np.stack(betas)[i:i + 1], (pel[i] - fit.bik.rest_joints(
                np.stack(betas)[i:i + 1])[:, 0]))[0]
            worst['joints'] = max(worst['joints'], float(np.abs(jr - jb).max()))
            if nv[2][i]:
                dn = np.abs(Rotation.from_rotvec(r_rot).as_matrix() - Rotation.from_rotvec(nv[0][i]).as_matrix()).max()
                nworst['rotvec'] = max(nworst['rotvec'], float(dn))
                nworst['pelvis'] = max(nworst['pelvis'], float(np.abs(r_pel - nv[1][i]).max()))
                nbig += dn > 1e-3
            else:
                mismatch += 1
            fit.state[pid]['prev'] = r_rot          # both continue from the reference state
        people += len(items)
        steps += 1
        if args.steps and steps >= args.steps:
            break
    print('%d steps, %d people, %d None mismatches, %d people with a rotation off by > 1e-3' % (
        steps, people, mismatch, len(big)))
    print('max |diff|: rotation matrix %.2e, pelvis %.2e m, joints %.2e m' % (worst['rotvec'], worst['pelvis'],
                                                                              worst['joints']))
    print('numba: max |diff| rotation matrix %.2e, pelvis %.2e m, %d people off by > 1e-3' % (
        nworst['rotvec'], nworst['pelvis'], nbig))
    print('per-person solver %.2f ms/step (%.2f ms/person), batched %.2f ms/step, numba %.3f ms/step '
          '(%.3f ms/person, first call with compilation included)' % (
              1000 * t_ref / steps, 1000 * t_ref / people, 1000 * t_bat / steps, 1000 * t_nb / steps,
              1000 * t_nb / people))


if __name__ == '__main__':
    main()
