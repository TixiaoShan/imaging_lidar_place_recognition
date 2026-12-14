# Imaging Lidar Place Recognition (Shan et al., ICRA 2021) - ROS 1 Melodic, CPU only.
#
# Build (CMake/catkin use at most 3 parallel jobs):
#   docker build -t osrr/tixiaoshan__imaging_lidar_place_recognition:demo .
#
# Data: the paper's Indoor dataset (Ouster OS1-128 + LIO-SAM path), 3.3 GB 7z -> 10.8 GB bag:
#   docker/fetch_indoor.sh <data_dir>
#
# Run the headless evaluation (plays the bag through the node, scores every reported loop
# closure against the LIO-SAM path with the paper's 2 m true-positive radius):
#   docker run --rm -v <data_dir>:/data:ro osrr/tixiaoshan__imaging_lidar_place_recognition:demo
#   docker run --rm -v <data_dir>:/data:ro -e BAG=/data/other.bag -e TP_RADIUS=4.0 -e IMAGE_CROP=0 \
#       osrr/tixiaoshan__imaging_lidar_place_recognition:demo
# Environment: BAG (default /data/indoor_registered.bag), RATE (rosbag play rate, default 3 as in
#   the README), TP_RADIUS (m, default 2.0), MIN_PRECISION (default 0.95), IMAGE_CROP (default 256),
#   NUM_THREADS (default 3), OUT_DIR (loops.csv, summary.txt, node.log; default a mktemp dir).
# Prints "[demo] RESULT: PASS" if loops were detected and >= MIN_PRECISION of them are within TP_RADIUS.
# Tested with --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void (no GPU needed).

FROM ros:melodic-perception-bionic

ARG DBOW3_COMMIT=1cc587bbfc08c0adb0ea2d00d81ad6cd4103ce39
ENV DEBIAN_FRONTEND=noninteractive

# The ROS apt key in the base image has expired; dependencies are already in the image,
# so no apt step is needed. DBoW3 (README dependency) from source, pinned.
RUN git clone https://github.com/rmsalinas/DBow3.git /opt/DBow3 \
    && git -C /opt/DBow3 checkout ${DBOW3_COMMIT} \
    && mkdir /opt/DBow3/build && cd /opt/DBow3/build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release -DUSE_CONTRIB=OFF -DBUILD_UTILS=OFF \
    && make -j3 && make install \
    && cd / \
    && ldconfig && rm -rf /opt/DBow3

COPY . /catkin_ws/src/imaging_lidar_place_recognition
RUN . /opt/ros/melodic/setup.sh \
    && cd /catkin_ws \
    && catkin_make -j3 -DCMAKE_BUILD_TYPE=Release \
    && rm -rf build \
    && chmod +x src/imaging_lidar_place_recognition/docker/*.sh src/imaging_lidar_place_recognition/docker/*.py

RUN useradd -m -u 1000 demo
USER demo
WORKDIR /home/demo
CMD ["/catkin_ws/src/imaging_lidar_place_recognition/docker/run_demo.sh"]
