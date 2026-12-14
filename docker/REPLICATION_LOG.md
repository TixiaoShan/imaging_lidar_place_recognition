---
venue: ICRA
year: 2021
repo: TixiaoShan__imaging_lidar_place_recognition
url: https://github.com/TixiaoShan/imaging_lidar_place_recognition
commit: bf8051b
paper: Robust Place Recognition using an Imaging Lidar
languages: C++
ros: ROS 1 Melodic
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/loop_eval.py, docker/fetch_indoor.sh
base_image: ros:melodic-perception-bionic
gpu_required: "no"
data: downloaded paper's Indoor dataset (authors' Google Drive, 3.3 GB 7z -> 10.8 GB bag)
demo: plays the full Indoor bag (Ouster OS1-128 + LIO-SAM path) through the unmodified node and scores every reported loop closure against the LIO-SAM path with the paper's 2 m radius
run_command: docker build -t osrr/tixiaoshan__imaging_lidar_place_recognition:demo . && docker/fetch_indoor.sh <data> && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -v <data>:/data:ro osrr/tixiaoshan__imaging_lidar_place_recognition:demo
result: partial
result_detail: "full Indoor dataset (258 s, 360 LIO-SAM poses), CPU only: 678 loop detections, 672 true positives (99.1%, < 2 m), 6 false positives at 2.1-3.3 m, identical at 1x and 3x play rate; paper Table I: 215 detections, 100% TP"
fixes: ROS Melodic/OpenCV 3.2 base (code uses <opencv/cv.h> and CV_* constants removed in OpenCV 4); DBoW3 built from source at a pinned commit with CMake 3.10 syntax; no apt step (base image ROS apt key expired, all deps already present); stdbuf for node log and readiness check on advertised topics; ROS_HOME under OUT_DIR so any uid works; evaluator added (upstream has no metric script)
image_size: 2.48 GB
build_minutes: 2
work_minutes: 80
date: "2026-12-14"
---

## Summary

The place-recognition node (ORB/BRIEF on the 128x1024 Ouster intensity image, DBoW3 query, PnP-RANSAC
validation) builds unmodified on ROS Melodic and runs headless on the paper's full Indoor dataset in Docker,
CPU only (`--cpus=3`). A small evaluator (`docker/loop_eval.py`) scores each detection published on
`/loop_detector/time` with the paper's criterion (matched positions on the LIO-SAM path < 2 m apart):
678 detections, 672 true positives (99.1 %), 6 near-miss false positives (2.1-3.3 m). The paper reports
215 detections with 100 % true positives for Indoor; the detection count differs (counting convention, see notes),
the precision matches closely.

## Repository

- Single catkin package (ROS 1), C++11, `src/loop_detection_node.cpp` + `keyframe.cpp` + `loop_detection.cpp`,
  DUtils/DVision from DBoW2, `config/orbvoc.dbow3` vocabulary (49 MB, bundled), `config/params.yaml`.
- Depends on ROS, PCL, OpenCV 3, DBoW3 (from source). No Dockerfile, no tests, no evaluation script.
- Data: three LIO-SAM-registered bags on the authors' Google Drive (Indoor 10.8 GB bag / 3.3 GB 7z, Handheld
  48 GB / 15 GB 7z, Jackal 5-part 7z).
- No neural networks.

## Steps

1. Read README, CMakeLists, sources and the bundled paper (`doc/paper.pdf`). The code includes `<opencv/cv.h>` and
   uses `CV_GRAY2RGB`, `CV_FONT_HERSHEY_SIMPLEX`, so OpenCV 3 / ROS Melodic (bionic) is needed rather than Noetic.
2. `ros:melodic-perception-bionic` (already on the host) contains cv_bridge, pcl_conversions, tf, nav_msgs,
   visualization_msgs, rosbag, OpenCV 3.2, PCL 1.8, git and CMake 3.10, so the Dockerfile has no apt step (the
   image's ROS apt key is expired). DBoW3 cloned at pinned commit `1cc587bb`, built with `make -j3`
   (CMake 3.10 has no `-S/-B`/`--install`, so plain `mkdir build && cmake ..`). `catkin_make -j3` compiled the
   package first try (warnings only). Build: ~64 s DBoW3 + ~22 s catkin.
3. Data: listed the Drive folder with gdown (in a throwaway python container). Smallest Indoor archive is 3.3 GB
   (> the 2 GB guideline). Tried a 2 GB HTTP-range prefix of the 10.8 GB bag + `rosbag reindex`: works, but only
   covers 47 s, i.e. part of the first of the three traversals, so no loop can occur (demo ran: 0 detections, FAIL,
   as expected). Downloaded the full 3.3 GB 7z instead (`docker/fetch_indoor.sh`), extracted with 7z on the host
   (56 s).
4. Demo script `docker/run_demo.sh`: roscore, node with a copy of the upstream params (`image_crop` 256 as README
   recommends for Indoor, `num_threads` 3), evaluator, `rosbag play -r $RATE` of `/points_raw` and
   `/lio_sam/mapping/path`, then SIGINT to the evaluator which writes `loops.csv`/`summary.txt`.
   Problems fixed while iterating:
   - `roscore` died with `Permission denied: '/home/demo/.ros'` when run with `-u <host uid>` -> `ROS_HOME` set
     under `OUT_DIR`, and the script now aborts if roscore dies.
   - Script hung waiting for the node's "Started" line: ROS_INFO stdout is block-buffered when redirected ->
     readiness check is now `rostopic list` showing `/loop_detector/time` (advertised after the vocabulary load);
     node run under `stdbuf -oL`.
5. First full run (1x, evaluator using the nearest path pose in time): 678 detections, 669 TP (98.7 %), 9 FP all
   between 2.0 and 3.3 m. Since LIO-SAM path poses are ~0.7 s apart, switched to linear interpolation along the
   path: 672 TP (99.1 %), 6 FP (2.11, 2.27, 2.11, 2.44, 2.75, 3.34 m). PASS threshold set to precision >= 0.95
   (paper reports 98-100 % across datasets), env `MIN_PRECISION`.
6. Default `RATE=3` as in the README (`rosbag play ... -r 3`). Runs at 3x (95 s wall) and 1x (261 s wall) give
   identical results: frame selection uses message stamps (`skip_time` 0.15 s) and 3 CPUs keep up at 3x.
7. Default image user is non-root `demo`; the 1x and 3x final runs were done without `-u` (as `demo`) with an
   output dir mounted.

All containers ran with `--cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e ROS_DOMAIN_ID=83`; builds with `make -j3` /
`catkin_make -j3`. No GPU used or needed.

## Result

```
[demo] node ready (vocabulary loaded); playing /data/indoor_registered.bag at 3.0x, results in /out
[INFO] [eval] loop #1: 1597936938.26 -> 1597936860.70 (dt 77.6 s)
...
Done.
[demo] bag finished after 91 s
[eval] path poses: 360
[eval] detected loops: 678
[eval] true positives (< 2.0 m): 672 (99.1%)
[eval] false positives: 6
[eval] distinct path-node pairs: 371 (365 with every detection true positive)
[eval] PASS needs >= 1 loop and precision >= 0.95 (paper: 98-100%)
[demo] RESULT: PASS
```

Same numbers with `RATE=1.0` (bag 258 s). Paper Table I (Indoor, 245 GT loops): ours 215 detected, 215 TP (100 %),
0 FP, 49.5 ms/query. First detection here is ~78 s after the start, i.e. at the beginning of the second traversal,
consistent with the paper's description (detections on the second and third passes, third pass upside down).
Mean distance between matched positions: 0.45 m.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/TixiaoShan__imaging_lidar_place_recognition.git
cd TixiaoShan__imaging_lidar_place_recognition
docker build -t osrr/tixiaoshan__imaging_lidar_place_recognition:demo .
docker/fetch_indoor.sh <data>          # curl + 7z on the host; 3.3 GB download, 10.8 GB bag
docker run --rm --cpus=3 -v <data>:/data:ro osrr/tixiaoshan__imaging_lidar_place_recognition:demo
# keep the per-detection CSV:  mkdir -m 777 <out> && add  -v <out>:/out -e OUT_DIR=/out
# real-time playback:          -e RATE=1.0
```

On hosts whose default Docker runtime is nvidia, add `-e NVIDIA_VISIBLE_DEVICES=void`. Other datasets:
`-e BAG=/data/<bag> -e TP_RADIUS=4.0` (and `-e IMAGE_CROP=0` for Jackal, as the README says).

## Limitations / notes

- Detection count 678 vs 215 in the paper: the node publishes one `/loop_detector/time` message per accepted
  keyframe (every 0.15 s of scan time), and the paper's counting (probably per LIO-SAM factor-graph node, plus a
  "245 ground-truth loops" reference whose definition is not given) is not reproducible from the repo. Grouping by
  nearest path node gives 371 distinct node pairs, still more than 215. The precision criterion (2 m) is the
  paper's; our localisation of the detection on the path is by timestamp interpolation, so a few of the 6 FPs
  (2.1-2.4 m) may be borderline artefacts. Recall and ROC/AUC were not computed (no GT loop list released).
- Per-query timing (paper 49.5 ms) not measured: the node prints no timings.
- Data exceeds the 2 GB sample guideline (3.3 GB download, 10.8 GB extracted); a 2 GB range-prefix of the bag
  works technically but contains no revisit. Handheld (15 GB) and Jackal datasets not run.
- RViz visualization (`launch/run.launch`) not used; the demo is headless. Upstream files untouched.

## Reviewer note (main session, 2026-12-14)
Downgraded success → partial. The upstream code ran unchanged on the full Indoor dataset, and precision is close to the paper (99.1 % vs 100 %). But the scoring is our own evaluator, since the repo has no metric script, and the detection count does not match Table I (678, or 371 grouped by path node, vs 215), because the paper's counting convention cannot be recovered. Recall/ROC and timing were not measured, and the Handheld and Jackal datasets were not run.
