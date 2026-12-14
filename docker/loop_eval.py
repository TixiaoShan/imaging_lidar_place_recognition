#!/usr/bin/env python
"""Score loop closures reported by imaging_lidar_place_recognition against the LIO-SAM path.

Subscribes to /loop_detector/time (Float64MultiArray [t_current, t_previous]) and to the
registered path in the bag. On shutdown (SIGINT) both stamps of every detection are located on
the final path (linear interpolation between poses); a detection is a true positive if the two
positions are closer than ~tp_radius metres (paper: 2 m Indoor, 4 m Handheld/Jackal).
Writes loops.csv and summary.txt to ~out_dir and prints a [demo] RESULT line.
"""
from __future__ import print_function

import bisect
import math
import os

import rospy
from nav_msgs.msg import Path
from std_msgs.msg import Float64MultiArray


class LoopEvaluator(object):
    def __init__(self):
        self.tp_radius = rospy.get_param("~tp_radius", 2.0)
        self.min_precision = rospy.get_param("~min_precision", 0.95)
        self.out_dir = rospy.get_param("~out_dir", os.environ.get("OUT_DIR", "."))
        self.loops = []
        self.path_stamps = []
        self.path_xyz = []
        rospy.Subscriber(rospy.get_param("~path_topic", "lio_sam/mapping/path"), Path,
                         self.on_path, queue_size=5)
        rospy.Subscriber("loop_detector/time", Float64MultiArray, self.on_loop, queue_size=100)
        rospy.on_shutdown(self.report)

    def on_path(self, msg):
        if len(msg.poses) >= len(self.path_stamps):
            self.path_stamps = [p.header.stamp.to_sec() for p in msg.poses]
            self.path_xyz = [(p.pose.position.x, p.pose.position.y, p.pose.position.z)
                             for p in msg.poses]

    def on_loop(self, msg):
        if len(msg.data) >= 2:
            self.loops.append((msg.data[0], msg.data[1]))
            rospy.loginfo("[eval] loop #%d: %.2f -> %.2f (dt %.1f s)", len(self.loops),
                          msg.data[0], msg.data[1], msg.data[0] - msg.data[1])

    def position_at(self, t):
        """Path position at time t (linear interpolation between the bracketing poses)
        and the time gap to the nearest pose."""
        st = self.path_stamps
        i = bisect.bisect_left(st, t)
        if i <= 0 or i >= len(st):
            j = min(max(i, 0), len(st) - 1)
            return self.path_xyz[j], abs(st[j] - t)
        span = st[i] - st[i - 1]
        w = (t - st[i - 1]) / span if span > 0 else 0.0
        a, b = self.path_xyz[i - 1], self.path_xyz[i]
        return tuple(x + w * (y - x) for x, y in zip(a, b)), min(t - st[i - 1], st[i] - t)

    def nearest_index(self, t):
        i = bisect.bisect_left(self.path_stamps, t)
        return min([j for j in (i - 1, i) if 0 <= j < len(self.path_stamps)],
                   key=lambda j: abs(self.path_stamps[j] - t))

    def report(self):
        rows = []
        tp = 0
        node_pairs = {}
        for t_cur, t_old in (self.loops if self.path_stamps else []):
            (p, dt_a), (q, dt_b) = self.position_at(t_cur), self.position_at(t_old)
            d = math.sqrt(sum((a - b) ** 2 for a, b in zip(p, q)))
            ok = d < self.tp_radius
            tp += int(ok)
            pair = (self.nearest_index(t_cur), self.nearest_index(t_old))
            node_pairs[pair] = node_pairs.get(pair, True) and ok
            rows.append("%.3f,%.3f,%.3f,%.2f,%d" % (t_cur, t_old, d, max(dt_a, dt_b), int(ok)))
        n = len(self.loops)
        fp = n - tp
        lines = [
            "path poses: %d" % len(self.path_stamps),
            "detected loops: %d" % n,
            "true positives (< %.1f m): %d (%.1f%%)" % (self.tp_radius, tp, 100.0 * tp / n if n else 0.0),
            "false positives: %d" % fp,
            "distinct path-node pairs: %d (%d with every detection true positive)" % (
                len(node_pairs), sum(1 for v in node_pairs.values() if v)),
            "PASS needs >= 1 loop and precision >= %.2f (paper: 98-100%%)" % self.min_precision,
        ]
        if not self.path_stamps:
            lines.append("no path received: cannot score")
        precision = float(tp) / n if n else 0.0
        result = "PASS" if n > 0 and precision >= self.min_precision and self.path_stamps else "FAIL"
        lines.append("[demo] RESULT: %s" % result)
        try:
            with open(os.path.join(self.out_dir, "loops.csv"), "w") as f:
                f.write("t_current,t_previous,distance_m,max_stamp_gap_s,true_positive\n")
                f.write("\n".join(rows) + "\n")
            with open(os.path.join(self.out_dir, "summary.txt"), "w") as f:
                f.write("\n".join(lines) + "\n")
        except IOError as err:
            print("[eval] cannot write results: %s" % err)
        for line in lines:
            print("[eval] " + line if not line.startswith("[demo]") else line)


if __name__ == "__main__":
    rospy.init_node("loop_eval", disable_signals=False)
    LoopEvaluator()
    rospy.spin()
