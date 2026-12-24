# Methods

One file per method, `<name>.py`, with this command line (all of them, so that run_all.sh can call them):

    <python of its environment> bench/paper/methods/<name>.py <scene> --net <net> --kind 2d|3d [--cameras all|k1+k2+...] [--max-ticks N]

It reads the snapshots through `common.Scene`, writes with `common.save_result` and prints one line with the time. The rules:

- parameters of the authors (their defaults, or those of their example for the closest dataset); nothing tuned on our data;
  every parameter that had to be chosen is listed in the header of the file with its reason;
- the ground truth is never read by a method;
- a new segment starts from scratch (no memory of the previous one);
- time: only the method (association, triangulation, filter), one process, no loading and no writing;
- output joints: `common.JOINTS`, NaN where the method gives none.
