import carla
import time
import threading
import math
import random
import argparse

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32

import cv2
import numpy as np
import pygame
# from lane_dl.detector import DeepLaneDetector
# from lane_dl.geometry import compute_lane_geometry,draw_lanes,decode_ultrafast_output

# dl_detector = DeepLaneDetector(
#     model_path='lane_dl/weights/tusimple_18.pth'
# )
import os, sys
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_SRC = os.path.dirname(CURRENT_DIR)     # points to f150_lka_carla/src
YOLOP_PATH = os.path.join(PROJECT_SRC, "YOLOP")
YOLOP_LIB_PATH = os.path.join(PROJECT_SRC, "YOLOP", "lib")
sys.path.insert(0, YOLOP_LIB_PATH)
import importlib
import lane_dl.geometry
importlib.reload(lane_dl.geometry)
from lane_dl.detector import YOLOPLaneDetector
from lane_dl.geometry import compute_lane_geometry , draw_lanes


import torch
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = True
torch.backends.cudnn.deterministic = True
from std_msgs.msg import Float32MultiArray
from nav_msgs.msg import Odometry
import socket
yolop = YOLOPLaneDetector("YOLOP/weights/End-to-end.pth")


# ================= GLOBAL STATE =================
steering_ros = 0.0
clutch = 0.0
brake = 0.0
throttle = 0.0
lane_offset = 0.0
lane_offset_filt = 0.0
lane_curvature = 0.0
lane_steer = 0.0
# latest front-camera buffer and lock
latest_frame = None
latest_frame_lock = threading.Lock()
# third-person camera buffer
third_frame = None
third_frame_lock = threading.Lock()

ros_lock = threading.Lock()
lane_lock = threading.Lock()

# predicted-lane visualization buffer and toggle
predicted_frame = None
predicted_frame_lock = threading.Lock()
show_predicted = False

# ===== TUNABLES: BEV + SLIDING-WINDOW =====
BEV_SRC_FRAC = (0.15, 0.95, 0.45, 0.6, 0.55, 0.6, 0.95, 0.95)  # (x1,y1,x2,y2,x3,y3,x4,y4) as fractions of (w,h)
SWINDOW_NWINDOWS = 9
SWINDOW_MARGIN = 80
SWINDOW_MINPIX = 40
SWINDOW_MIN_PEAK = 60
SWINDOW_MIN_LANEPIX = 150

use_camera_view = True
is_fullscreen = False
reverse_mode = False
shutdown_requested = False
speed_kmh, offset_m, curvature_m=0.0,0.0,0.0
yaw_rate = 0.0
K_offset    = 12.0   # Nm/m
K_curvature = 4.0    # Nm/(1/m)
K_yaw       = 2.0    # Nm/(rad/s)
T_max       = 6.0    # Nm
ros_node = None   # global handle to SteeringSubscriber
# ===== Lane tracking memory =====
prev_left_fit = None
prev_right_fit = None
prev_left_base = None
prev_right_base = None

# ===== Kalman Filter =====
kf_initialized = False
kf = None

# ===== ISO states =====
LANE_OK = 0
LANE_DEGRADED = 1
LANE_FAIL = 2

# ===============================================

# list of spawned traffic actors for cleanup
spawned_traffic = []

lane_udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
MATLAB_IP = "192.168.137.1"   # <-- MATLAB PC IP
MATLAB_PORT = 5006              # <-- must match u_rx LocalPort

# ================= ROS SUBSCRIBER =================
class SteeringSubscriber(Node):
    def __init__(self):
        super().__init__('steering_subscriber')
        # subscribe to individual Float32 topics published by UDP receiver
        self.create_subscription(Float32, '/vnm/steering_angle', self._on_steer, 10)
        self.create_subscription(Float32, '/vnm/brake', self._on_brake, 10)
        self.create_subscription(Float32, '/vnm/throttle', self._on_throttle, 10)
        self.create_subscription(Float32, '/vnm/clutch', self._on_clutch, 10)
 
        # --- CARLA odometry for yaw-rate ---
        self.create_subscription(Odometry,
                                '/carla/ego_vehicle/odometry',
                                self._on_odom,
                                10)

        # Publish yaw-rate
        self.pub_yaw_rate = self.create_publisher(Float32,
                                                '/vehicle/yaw_rate',
                                                10)

        # Publish lane data (lane_offset, lane_curvature)
        self.pub_lane = self.create_publisher(Float32MultiArray,
                                            '/lane_data',
                                            10)

    def _on_steer(self, msg: Float32):
        global steering_ros
        with ros_lock:
            # steering is expected normalized [-1,1]
            steering_ros = float(np.clip(msg.data, -1.0, 1.0))

    def _on_brake(self, msg: Float32):
        global brake
        with ros_lock:
            # incoming range is [-1..1] where -1=off/idle, 1=max
            v = float(msg.data)
            mapped = (v + 1.0) / 2.0
            brake = float(np.clip(mapped, 0.0, 1.0))

    def _on_throttle(self, msg: Float32):
        global throttle
        with ros_lock:
            v = float(msg.data)
            mapped = (v + 1.0) / 2.0
            throttle = float(np.clip(mapped, 0.0, 1.0))

    def _on_clutch(self, msg: Float32):
        global clutch
        with ros_lock:
            v = float(msg.data)
            mapped = (v + 1.0) / 2.0
            clutch = float(np.clip(mapped, 0.0, 1.0))



    def _on_odom(self, msg: Odometry):
        global yaw_rate
        r = msg.twist.twist.angular.z   # rad/s

        with ros_lock:
            yaw_rate = r

        # Publish yaw rate
        m = Float32()
        m.data = float(r)
        self.pub_yaw_rate.publish(m)


# =================================================

# ================= LANE PERCEPTION Using Gaussian =================
def init_kf():
    global kf
    kf = cv2.KalmanFilter(2, 1)
    kf.transitionMatrix = np.array([[1, 1],
                                    [0, 1]], np.float32)
    kf.measurementMatrix = np.array([[1, 0]], np.float32)
    kf.processNoiseCov = np.eye(2, dtype=np.float32) * 0.001
    kf.measurementNoiseCov = np.array([[0.05]], np.float32)
    kf.errorCovPost = np.eye(2, dtype=np.float32)

def process_image(image):
    global lane_offset, lane_curvature, lane_steer, latest_frame
    global prev_left_fit, prev_right_fit
    global prev_left_base, prev_right_base
    global kf_initialized, kf

    # =====================================
    # 1. CARLA → OpenCV
    # =====================================
    img = np.frombuffer(image.raw_data, dtype=np.uint8)
    img = img.reshape((image.height, image.width, 4))[:, :, :3]
    vis = img.copy()
    h, w, _ = img.shape

    # =====================================
    # 2. HLS COLOR MASK (STABLE IN CARLA)
    # =====================================
    hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)

    white = cv2.inRange(hls, (0, 200, 0), (255, 255, 255))
    yellow = cv2.inRange(hls, (15, 30, 115), (35, 204, 255))
    color_mask = cv2.bitwise_or(white, yellow)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel)
    color_mask = cv2.dilate(color_mask, np.ones((3,3), np.uint8), 1)

    # =====================================
    # 3. EDGE REFINEMENT
    # =====================================
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blur, 60, 160)
    edges = cv2.bitwise_and(edges, color_mask)

    combined = cv2.bitwise_or(color_mask, edges)

    # =====================================
    # 4. BEV TRANSFORM + CLEANUP
    # =====================================
    M, Minv = get_bev_transform(img.shape)
    warped = cv2.warpPerspective(combined, M, (w, h))
    # binary 0/255
    bw = (warped > 0).astype(np.uint8) * 255
    # morphological close + median to reduce speckle and reconnect dotted paint
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k, iterations=1)
    bw = cv2.medianBlur(bw, 5)

    # =====================================
    # 5. SLIDING WINDOW (PRIMARY)
    # Try primary method; if fails, attempt a seeded/sloppy pass using previous bases
    # =====================================
    left_fitx, right_fitx, ploty, lfit, rfit = sliding_window_histogram(bw)

    # If sliding-window failed, try a relaxed local sliding-window using previous bases
    if lfit is None or rfit is None:
        try:
            # compute histogram and try to use previous base seeds
            hist = np.sum((bw > 0).astype(np.uint8)[bw.shape[0]//2:, :], axis=0)
            mid = hist.shape[0] // 2
            # use previous bases if available
            if prev_left_base is not None and prev_right_base is not None:
                left_seed = int(np.clip(prev_left_base, 0, w-1))
                right_seed = int(np.clip(prev_right_base, 0, w-1))
            else:
                left_seed = int(np.argmax(hist[:mid]))
                right_seed = int(np.argmax(hist[mid:]) + mid)

            # relaxed sliding window: larger margin, smaller minpix
            def local_sliding(bw_img, left_seed, right_seed):
                nonzero = bw_img.nonzero()
                nonzeroy = np.array(nonzero[0])
                nonzerox = np.array(nonzero[1])
                nwindows = max(6, SWINDOW_NWINDOWS - 2)
                window_height = int(bw_img.shape[0] // nwindows)
                leftx_current = left_seed
                rightx_current = right_seed
                margin = SWINDOW_MARGIN + 40
                minpix = max(20, SWINDOW_MINPIX - 10)
                left_inds = []
                right_inds = []
                for window in range(nwindows):
                    win_y_low = bw_img.shape[0] - (window + 1) * window_height
                    win_y_high = bw_img.shape[0] - window * window_height
                    good_left = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                                 (nonzerox >= leftx_current - margin) & (nonzerox < leftx_current + margin)).nonzero()[0]
                    good_right = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                                  (nonzerox >= rightx_current - margin) & (nonzerox < rightx_current + margin)).nonzero()[0]
                    left_inds.append(good_left)
                    right_inds.append(good_right)
                    if len(good_left) > minpix:
                        leftx_current = int(np.mean(nonzerox[good_left]))
                    if len(good_right) > minpix:
                        rightx_current = int(np.mean(nonzerox[good_right]))
                left_inds = np.concatenate(left_inds) if len(left_inds) > 0 else np.array([])
                right_inds = np.concatenate(right_inds) if len(right_inds) > 0 else np.array([])
                if left_inds.size < SWINDOW_MIN_LANEPIX or right_inds.size < SWINDOW_MIN_LANEPIX:
                    return None, None, None, None, None
                leftx = nonzerox[left_inds]
                lefty = nonzeroy[left_inds]
                rightx = nonzerox[right_inds]
                righty = nonzeroy[right_inds]
                try:
                    lf = np.polyfit(lefty, leftx, 2)
                    rf = np.polyfit(righty, rightx, 2)
                except Exception:
                    return None, None, None, None, None
                py = np.linspace(0, bw_img.shape[0]-1, bw_img.shape[0])
                lfx = lf[0]*py**2 + lf[1]*py + lf[2]
                rfx = rf[0]*py**2 + rf[1]*py + rf[2]
                return lfx, rfx, py, lf, rf

            left_fitx, right_fitx, ploty, lfit, rfit = local_sliding(bw, left_seed, right_seed)
        except Exception:
            left_fitx, right_fitx, ploty, lfit, rfit = None, None, None, None, None

    # =====================================
    # 6. GEOMETRY VALIDATION + TEMPORAL SMOOTHING
    # =====================================
    def valid_geometry(lf, rf):
        y = h - 1
        lx = lf[0]*y*y + lf[1]*y + lf[2]
        rx = rf[0]*y*y + rf[1]*y + rf[2]
        width = abs(rx - lx)
        if width < 50 or width > w * 0.9:
            return False
        slope_diff = abs((2*lf[0]*y + lf[1]) - (2*rf[0]*y + rf[1]))
        return slope_diff < 0.6

    detected = False

    def smooth(prev, curr, a=0.25):
        if prev is None:
            return curr
        return prev*(1-a) + curr*a

    if lfit is not None and rfit is not None and valid_geometry(lfit, rfit):
        lfit = smooth(prev_left_fit, lfit)
        rfit = smooth(prev_right_fit, rfit)
        prev_left_fit, prev_right_fit = lfit, rfit
        detected = True

    # keep identity memory
    if detected:
        y = h - 1
        lx = lfit[0]*y*y + lfit[1]*y + lfit[2]
        rx = rfit[0]*y*y + rfit[1]*y + rfit[2]
        if prev_left_base is not None and abs(lx - prev_left_base) > abs(rx - prev_left_base):
            lfit, rfit = rfit, lfit
            lx, rx = rx, lx
        prev_left_base, prev_right_base = lx, rx

    # =====================================
    # 7. OFFSET + CURVATURE + CONFIDENCE
    # =====================================
    confidence = 0.0
    if detected:
        lane_width = abs(rx - lx)
        xm_per_pix = 3.7 / (lane_width + 1e-6)
        lane_center = (lx + rx) / 2
        vehicle_center = w / 2
        lane_offset = (vehicle_center - lane_center) * xm_per_pix

        # curvature in meters (approx)
        try:
            left_curve = ((1 + (2*lfit[0]*y + lfit[1])**2)**1.5) / (abs(2*lfit[0]) + 1e-6)
            right_curve = ((1 + (2*rfit[0]*y + rfit[1])**2)**1.5) / (abs(2*rfit[0]) + 1e-6)
            lane_curvature = float((left_curve + right_curve) / 2)
        except Exception:
            lane_curvature = lane_curvature

        # Confidence: combine density of lane pixels in lower region and agreement of slopes
        lower_region = bw[int(bw.shape[0]*0.6):, :]
        density = (np.count_nonzero(lower_region) / (lower_region.size + 1e-6))
        slope_diff = abs((2*lfit[0]*y + lfit[1]) - (2*rfit[0]*y + rfit[1]))
        confidence = float(np.clip(density * np.exp(-slope_diff*2.0) * 6.0, 0.0, 1.0))

    # =====================================
    # 8. KALMAN FILTER (LANE CENTER)
    # =====================================
    if detected:
        if not kf_initialized:
            init_kf()
            kf.statePost = np.array([[lane_offset],[0]], np.float32)
            kf_initialized = True
        kf.predict()
        kf.correct(np.array([[lane_offset]], np.float32))
        lane_offset = float(kf.statePost[0])

    # =====================================
    # 9. ISO-26262 DECISION
    # =====================================
    if confidence > 0.7:
        lane_state = LANE_OK
        lane_steer = -lane_offset * 0.4
    elif confidence > 0.3:
        lane_state = LANE_DEGRADED
        lane_steer = -lane_offset * 0.2
    else:
        lane_state = LANE_FAIL
        lane_steer = 0.0

    lane_steer = float(np.clip(lane_steer, -1.0, 1.0))

    # =====================================
    # 10. DRAW
    # =====================================
    if detected:
        y_vals = np.linspace(int(h*0.6), h-1, 40)
        lx_vals = lfit[0]*y_vals**2 + lfit[1]*y_vals + lfit[2]
        rx_vals = rfit[0]*y_vals**2 + rfit[1]*y_vals + rfit[2]
        cx_vals = (lx_vals + rx_vals) / 2

        for i in range(len(y_vals)-1):
            cv2.line(vis,(int(lx_vals[i]),int(y_vals[i])),
                          (int(lx_vals[i+1]),int(y_vals[i+1])),(255,0,0),2)
            cv2.line(vis,(int(rx_vals[i]),int(y_vals[i])),
                          (int(rx_vals[i+1]),int(y_vals[i+1])),(0,0,255),2)
            cv2.line(vis,(int(cx_vals[i]),int(y_vals[i])),
                          (int(cx_vals[i+1]),int(y_vals[i+1])),(0,255,0),4)

    cv2.putText(vis, f"Conf: {confidence:.2f}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)
    cv2.putText(vis, f"State: {lane_state}", (20,70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,0), 2)

    # =====================================
    # 11. ROS2 OUTPUT
    # =====================================
    lane_msg = Float32MultiArray()
    lane_msg.data = [lane_offset, lane_curvature, confidence, lane_state]
    if ros_node is not None:
        ros_node.pub_lane.publish(lane_msg)

    with latest_frame_lock:
        latest_frame = vis.copy()

# ==================================================
def draw_predicted_lane(vis, ey, psi, curvature, color=(0, 255, 0)):
    """
    Draw predicted lane center based on lateral error, heading error, curvature
    OEM-style visualization (F-150 LKA)
    """
    h, w, _ = vis.shape

    y_vals = np.linspace(int(h * 0.6), h, num=20)
    x_center = w // 2

    pts = []
    for i, y in enumerate(y_vals):
        dy = h - y

        # simple kinematic prediction
        dx = (
            ey * (w / 3.7) +
            math.tan(psi) * dy +
            0.5 * curvature * dy * dy
        )

        x = int(x_center - dx)
        pts.append((x, int(y)))

    for i in range(len(pts) - 1):
        cv2.line(vis, pts[i], pts[i + 1], color, 3)


def draw_lane_boundaries(vis, left_fit, right_fit, color_left=(255, 0, 0), color_right=(0, 0, 255)):
    """
    Draw left and right lane boundaries from polynomial fits
    left_fit, right_fit: 2nd order polynomial coefficients [a, b, c] for x = a*y^2 + b*y + c
    Assumes image coordinates where y increases downward
    """
    if left_fit is None or right_fit is None:
        return
    
    h, w, _ = vis.shape
    
    # Generate y values from top to bottom of image
    y_vals = np.linspace(0, h - 1, num=h // 4)
    
    # Left lane
    left_pts = []
    for y in y_vals:
        x = int(left_fit[0] * y**2 + left_fit[1] * y + left_fit[2])
        x = max(0, min(w - 1, x))  # Clamp to image bounds
        left_pts.append((x, int(y)))
    
    # Right lane
    right_pts = []
    for y in y_vals:
        x = int(right_fit[0] * y**2 + right_fit[1] * y + right_fit[2])
        x = max(0, min(w - 1, x))  # Clamp to image bounds
        right_pts.append((x, int(y)))
    
    # Draw lines
    for i in range(len(left_pts) - 1):
        cv2.line(vis, left_pts[i], left_pts[i + 1], color_left, 3)
    
    for i in range(len(right_pts) - 1):
        cv2.line(vis, right_pts[i], right_pts[i + 1], color_right, 3)


def get_bev_transform(img_shape):
    """Return perspective transform matrices for bird-eye view.

    Uses a trapezoidal source ROI in the lower half of the image mapped
    to a full-rectangle bird-eye view.
    """
    h, w = img_shape[0], img_shape[1]
    # Use tunable fractions for source trapezoid
    x1, y1f, x2, y2f, x3, y3f, x4, y4f = BEV_SRC_FRAC
    src = np.float32([
        [w * x1, h * y1f],
        [w * x2, h * y2f],
        [w * x3, h * y3f],
        [w * x4, h * y4f]
    ])
    dst = np.float32([
        [0, h],
        [0, 0],
        [w, 0],
        [w, h]
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    Minv = cv2.getPerspectiveTransform(dst, src)
    return M, Minv


def sliding_window_histogram(binary_warped, nwindows=SWINDOW_NWINDOWS, margin=SWINDOW_MARGIN, minpix=SWINDOW_MINPIX):
    """Classic sliding-window histogram lane finder.

    Returns left_fitx, right_fitx, ploty, left_fit, right_fit or (None,...)
    """
    # Take a histogram of the bottom half of the image
    # work on binary image (0/255) -> convert to 0/1
    bw = (binary_warped > 0).astype(np.uint8)
    histogram = np.sum(bw[bw.shape[0]//2:, :], axis=0)
    midpoint = int(histogram.shape[0]//2)
    # Smooth histogram to reduce noise
    window = 51
    if window % 2 == 0:
        window += 1
    hist_smooth = np.convolve(histogram, np.ones(window)/window, mode='same')
    leftx_base = int(np.argmax(hist_smooth[:midpoint]))
    rightx_base = int(np.argmax(hist_smooth[midpoint:]) + midpoint)

    # Reject peaks that are too small
    if hist_smooth[leftx_base] < SWINDOW_MIN_PEAK or hist_smooth[rightx_base] < SWINDOW_MIN_PEAK:
        return None, None, None, None, None

    window_height = int(binary_warped.shape[0] // nwindows)
    nonzero = binary_warped.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])
    leftx_current = leftx_base
    rightx_current = rightx_base

    left_lane_inds = []
    right_lane_inds = []

    for window in range(nwindows):
        win_y_low = binary_warped.shape[0] - (window + 1) * window_height
        win_y_high = binary_warped.shape[0] - window * window_height
        win_xleft_low = leftx_current - margin
        win_xleft_high = leftx_current + margin
        win_xright_low = rightx_current - margin
        win_xright_high = rightx_current + margin

        good_left_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                          (nonzerox >= win_xleft_low) & (nonzerox < win_xleft_high)).nonzero()[0]
        good_right_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                           (nonzerox >= win_xright_low) & (nonzerox < win_xright_high)).nonzero()[0]

        left_lane_inds.append(good_left_inds)
        right_lane_inds.append(good_right_inds)

        if len(good_left_inds) > minpix:
            leftx_current = int(np.mean(nonzerox[good_left_inds]))
        if len(good_right_inds) > minpix:
            rightx_current = int(np.mean(nonzerox[good_right_inds]))

    left_lane_inds = np.concatenate(left_lane_inds) if len(left_lane_inds) > 0 else np.array([])
    right_lane_inds = np.concatenate(right_lane_inds) if len(right_lane_inds) > 0 else np.array([])

    if left_lane_inds.size < SWINDOW_MIN_LANEPIX or right_lane_inds.size < SWINDOW_MIN_LANEPIX:
        return None, None, None, None, None

    leftx = nonzerox[left_lane_inds]
    lefty = nonzeroy[left_lane_inds]
    rightx = nonzerox[right_lane_inds]
    righty = nonzeroy[right_lane_inds]

    # fit to second order
    try:
        left_fit = np.polyfit(lefty, leftx, 2)
        right_fit = np.polyfit(righty, rightx, 2)
    except Exception:
        return None, None, None, None, None

    ploty = np.linspace(0, binary_warped.shape[0]-1, binary_warped.shape[0])
    left_fitx = left_fit[0]*ploty**2 + left_fit[1]*ploty + left_fit[2]
    right_fitx = right_fit[0]*ploty**2 + right_fit[1]*ploty + right_fit[2]

    return left_fitx, right_fitx, ploty, left_fit, right_fit


def build_predicted_frame(binary_warped, left_fitx, right_fitx, ploty):
    h, w = binary_warped.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    if left_fitx is None or right_fitx is None:
        return out
    # draw lane polygon
    pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
    pts_right = np.array([np.flipud(np.transpose(np.vstack([right_fitx, ploty])))])
    pts = np.hstack((pts_left, pts_right))
    cv2.fillPoly(out, np.int32([pts]), (50, 200, 50))
    # draw center line
    center = ((left_fitx + right_fitx) / 2.0).astype(np.int32)
    for i in range(0, len(center)-1, 6):
        cv2.line(out, (int(center[i]), int(ploty[i])), (int(center[i+1]), int(ploty[i+1])), (0, 255, 255), 2)
    return out


def process_image_dl(image):
    global lane_offset, lane_curvature, lane_steer, latest_frame

    img = np.frombuffer(image.raw_data, dtype=np.uint8)
    img = img.reshape((image.height, image.width, 4))[:, :, :3].copy()
    vis = img.copy()
    lane_detected_ok = False

    try:
        lane_mask = yolop.infer(img)

        # --- Confidence gate ---
        if np.count_nonzero(lane_mask) < 800:
            raise Exception("Low lane confidence")
        
        # --- Geometry ---
        # (left_fitx, right_fitx), plot_y, lane_offset, lane_curvature, left_fit, right_fit = \
        #     compute_lane_geometry(lane_mask, img.shape[1])

        # # --- Draw only clean lanes ---
        # draw_lane_boundaries(vis, left_fit, right_fit)
        # psi = math.atan(lane_offset / 10.0)   # simple heading approximation
        # draw_predicted_lane(vis, lane_offset, psi, lane_curvature)


        # lane_steer = float(np.clip(-0.4 * lane_offset, -1.0, 1.0))
        # lane_detected_ok = True
        fit_x, plot_y, lane_offset, lane_curvature, left_fit, right_fit = compute_lane_geometry(lane_mask, img.shape[1])

        draw_lanes(vis, fit_x, plot_y)
        
        draw_lane_boundaries(vis, left_fit, right_fit)

    except Exception as e:
        print("[YOLOP] Lane detection skipped:", e)

    # --- Update frame ---
    with latest_frame_lock:
        latest_frame = vis if lane_detected_ok else img

def process_third_image(image):
    """Callback for third-person camera: store BGR frame into `third_frame`."""
    global third_frame
    try:
        img = np.frombuffer(image.raw_data, dtype=np.uint8)
        img = img.reshape((image.height, image.width, 4))[:, :, :3]
        with third_frame_lock:
            third_frame = img.copy()
    except Exception:
        return


# ================= SPECTATOR FOLLOW =================
def follow_vehicle(world, vehicle):
    spectator = world.get_spectator()
    t = vehicle.get_transform()
    spectator.set_transform(
        carla.Transform(
            t.location + carla.Location(x=-6, z=3),
            carla.Rotation(pitch=-15, yaw=t.rotation.yaw)
        )
    )
# ===================================================


def is_actor_alive(actor):
    """Safe check whether an actor is alive without raising if already destroyed."""
    try:
        return actor is not None and actor.is_alive
    except Exception:
        return False


def safe_apply_control(actor, control):
    """Apply control defensively, catching CARLA runtime errors.

    Returns True on success, False on failure.
    """
    try:
        if not is_actor_alive(actor):
            print("[SAFE] Actor not alive; skipping apply_control")
            return False
        actor.apply_control(control)
        return True
    except Exception as e:
        print(f"[SAFE] Exception applying control: {e}")
        return False


def draw_follower_view(screen, last_frame=None):
    """Draw a simple follower-spectator UI with inset of last front-camera frame.

    Optional metrics may be provided via `last_frame` (kept for compatibility).
    """
    global speed_kmh, offset_m, curvature_m
    global lane_offset, lane_curvature
    offset_m=lane_offset
    curvature_m=lane_curvature
    w, h = screen.get_size()
    # background
    screen.fill((30, 30, 30))
    # draw a horizon line
    pygame.draw.line(screen, (200, 200, 200), (0, int(h * 0.6)), (w, int(h * 0.6)), 2)
    # inset frame
    if last_frame is not None:
        try:
            disp = cv2.cvtColor(last_frame, cv2.COLOR_BGR2RGB)
            surf = pygame.surfarray.make_surface(disp.swapaxes(0, 1))
            # inset size
            iw = int(w * 0.35)
            ih = int(h * 0.25)
            surf = pygame.transform.smoothscale(surf, (iw, ih))
            screen.blit(surf, (w - iw - 16, 16))
        except Exception:
            pass
    # simple text
    font = pygame.font.SysFont('Arial', 20)
    txt = font.render('Follower view (TAB: switch)', True, (230, 230, 230))
    screen.blit(txt, (16, 16))
    # metrics placeholder: draw if attributes are attached to screen (we pass metrics separately below)
    # If caller sets `screen._metrics` as a (speed_kmh, offset, curvature) tuple, render it.
 
    try:
        font = pygame.font.SysFont('Arial', 20)
        t1 = font.render(f'Speed: {speed_kmh:5.1f} km/h', True, (255, 255, 255))
        t2 = font.render(f'Offset: {offset_m:+.2f} m', True, (255, 220, 120))
        t3 = font.render(f'Curv: {curvature_m:6.1f} m', True, (180, 230, 180))
        screen.blit(t1, (10, 10))
        screen.blit(t2, (10, 36))
        screen.blit(t3, (10, 62))
    except Exception:
        pass
    pygame.display.flip()


def safe_vehicle_blueprints(bp_library):
    blacklist = ['motorcycle', 'ambulance', 'firetruck', 'police', 'bicycle']
    out = []
    for bp in bp_library.filter('vehicle.*'):
        tid = bp.id.lower()
        if any(x in tid for x in blacklist):
            continue
        out.append(bp)
    return out


def spawn_traffic(world, client, num=10, tm_port=8000, safe=True):
    """Spawn `num` traffic vehicles and enable autopilot.

    Returns list of spawned actor objects.
    """
    global spawned_traffic
    spawned = []
    try:
        blueprint_library = world.get_blueprint_library()
        blueprints = blueprint_library.filter('vehicle.*')
        if safe:
            blueprints = safe_vehicle_blueprints(blueprints)

        spawn_points = world.get_map().get_spawn_points()
        if not spawn_points:
            print('No spawn points available; skipping traffic spawn')
            return spawned

        random.shuffle(spawn_points)

        try:
            tm = client.get_trafficmanager(tm_port)
            tm.set_global_distance_to_leading_vehicle(2.0)
        except Exception:
            tm = None

        idx = 0
        attempts = 0
        while len(spawned) < num and attempts < num * 6:
            spawn_point = spawn_points[idx % len(spawn_points)]
            idx += 1
            attempts += 1
            bp = random.choice(blueprints)
            try:
                vehicle = world.try_spawn_actor(bp, spawn_point)
            except Exception:
                vehicle = None
            if vehicle is None:
                continue
            try:
                if tm is not None:
                    vehicle.set_autopilot(True, tm.get_port())
                else:
                    vehicle.set_autopilot(True)
            except Exception:
                try:
                    vehicle.set_autopilot(True)
                except Exception:
                    pass
            spawned.append(vehicle)
            print(f'Spawned traffic vehicle id={vehicle.id} {vehicle.type_id}')
            time.sleep(0.02)
    except Exception as e:
        print('Exception while spawning traffic:', e)

    spawned_traffic = spawned
    return spawned



def ros_spin(node):
    rclpy.spin(node)


# ============================ MAIN ============================
def main():
    global use_camera_view, latest_frame, is_fullscreen, reverse_mode, show_predicted, predicted_frame
    global speed_kmh, offset_m, curvature_m
    # ---- ROS INIT ----
    rclpy.init()
    node = SteeringSubscriber()
    global ros_node
    ros_node = node

    threading.Thread(target=ros_spin, args=(node,), daemon=True).start()
    
    # ---- CARLA INIT ----
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    #world = client.get_world()
    world = client.load_world('Town04')

    bp_lib = world.get_blueprint_library()
    vehicle_bp = bp_lib.filter('vehicle.tesla.model3')[0]

    spawn = world.get_map().get_spawn_points()[0]
    vehicle = world.spawn_actor(vehicle_bp, spawn)
    vehicle.set_autopilot(False)

    # ---- SPAWN TRAFFIC ----
    traffic_actors = spawn_traffic(
        world=world,
        client=client,
        num=10,
        tm_port=8000,
        safe=True
    )


    # ---- CAMERA ----
    cam_bp = bp_lib.find('sensor.camera.rgb')
    cam_bp.set_attribute('image_size_x', '640')
    cam_bp.set_attribute('image_size_y', '360')
    # cam_bp.set_attribute('image_size_x', '640')
    # cam_bp.set_attribute('image_size_y', '360')
    cam_bp.set_attribute('fov', '90')


    cam_tf = carla.Transform(carla.Location(x=1.5, z=1.6))
    camera = world.spawn_actor(cam_bp, cam_tf, attach_to=vehicle)
    camera.listen(process_image)
    # ---- THIRD-PERSON CAMERA: chase view attached behind ego
    third_cam = None
    try:
        tp_bp = bp_lib.find('sensor.camera.rgb')
        tp_bp.set_attribute('image_size_x', '1440')
        tp_bp.set_attribute('image_size_y', '1080')
        tp_bp.set_attribute('fov', '90')
        tp_tf = carla.Transform(carla.Location(x=-6.0, z=2.4), carla.Rotation(pitch=-8.0))
        third_cam = world.spawn_actor(tp_bp, tp_tf, attach_to=vehicle)
        third_cam.listen(process_third_image)
    except Exception:
        third_cam = None

    # ---- PYGAME ----
    pygame.init()
    pygame.display.set_caption("F-150 Lane Keep Assist View")
    if is_fullscreen:
        info = pygame.display.Info()
        screen = pygame.display.set_mode((info.current_w, info.current_h), pygame.FULLSCREEN)
    else:
        screen = pygame.display.set_mode((1440, 1080))

    print("✔ F-150 LKA started (TAB to switch view)")

    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_TAB:
                        use_camera_view = not use_camera_view
                    # toggle fullscreen with 'f'
                    if event.key == pygame.K_f:
                        is_fullscreen = not is_fullscreen
                        if is_fullscreen:
                            info = pygame.display.Info()
                            screen = pygame.display.set_mode((info.current_w, info.current_h), pygame.FULLSCREEN)
                        else:
                            screen = pygame.display.set_mode((1440, 1080))
                        print(f"[UI] Fullscreen = {is_fullscreen}")
                    # toggle reverse gear with 'r'
                    if event.key == pygame.K_r:
                        reverse_mode = not reverse_mode
                        print(f"[Control] Reverse mode = {reverse_mode}")
                    # toggle predicted-lane black visualization with 'p'
                    if event.key == pygame.K_p:
                        show_predicted = not show_predicted
                        print(f"[UI] Predicted-lane view = {show_predicted}")

            # spectator follow is handled as part of follower rendering below

 
            with ros_lock:
                steer_manual = steering_ros
                e_lane = lane_offset
                kappa = lane_curvature
                r = yaw_rate

            # --- Lane feedforward torque ---
            torque_lane = K_offset * e_lane + K_curvature * kappa

            # --- Yaw-rate damping torque ---
            torque_yaw = -K_yaw * r

            # --- Total assist torque ---
            torque_cmd = torque_lane + torque_yaw
            torque_cmd = max(min(torque_cmd, T_max), -T_max)

            # --- Convert torque → normalized steering assist ---
            steer_assist = torque_cmd / T_max   # range [-1 .. 1]

            # --- Final blended steering ---
            steer_final = steer_manual + steer_assist
            steer_final = max(min(steer_final, 1.0), -1.0)

            control = carla.VehicleControl()
            control.steer =steer_manual #steer_final
            control.throttle = throttle
            control.brake = brake

 
            try:
                control.reverse = bool(reverse_mode)
            except Exception:
                # older CARLA versions may use gear/hand_brake; ignore if not available
                pass
            ok = safe_apply_control(vehicle, control)
            print(f"[F150 LKA] Applied control: steer={control.steer:+.2f} "
                f"throttle={control.throttle:.2f} brake={control.brake:.2f} ok={ok}")
            # compute vehicle speed (m/s -> km/h) and prepare metrics
            try:
                v = vehicle.get_velocity()
                speed_ms = math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
                speed_kmh = speed_ms * 3.6
            except Exception:
                speed_kmh = 0.0
            if use_camera_view and 'latest_frame' in globals() and latest_frame is not None:
                with latest_frame_lock:
                    disp = None if latest_frame is None else latest_frame.copy()
                try:
                    frame = pygame.surfarray.make_surface(disp.swapaxes(0, 1))
                    if screen.get_size() != frame.get_size():
                        frame = pygame.transform.smoothscale(frame, screen.get_size())
                    # if user requested predicted-only view, show predicted frame instead
                    if show_predicted:
                        with predicted_frame_lock:
                            pf = None if predicted_frame is None else predicted_frame.copy()
                        if pf is not None:
                            pf_rgb = cv2.cvtColor(pf, cv2.COLOR_BGR2RGB)
                            surf = pygame.surfarray.make_surface(pf_rgb.swapaxes(0, 1))
                            if screen.get_size() != surf.get_size():
                                surf = pygame.transform.smoothscale(surf, screen.get_size())
                            screen.blit(surf, (0, 0))
                        else:
                            screen.blit(frame, (0, 0))
                    else:
                        # blit camera frame and draw metrics overlay
                        screen.blit(frame, (0, 0))
                    try:
                        font = pygame.font.SysFont('Arial', 20)
                        t1 = font.render(f'Speed: {speed_kmh:5.1f} km/h', True, (255, 255, 255))
                        t2 = font.render(f'Offset: {lane_offset:+.2f} m', True, (255, 220, 120))
                        t3 = font.render(f'Curv: {lane_curvature:6.1f} m', True, (180, 230, 180))
                        screen.blit(t1, (10, 10))
                        screen.blit(t2, (10, 36))
                        screen.blit(t3, (10, 62))
                    except Exception:
                        pass
                    pygame.display.flip()
                except Exception:
                    pass
            else:
                # follower view: move spectator and show third-person camera if available
                try:
                    follow_vehicle(world, vehicle)
                except Exception:
                    pass

                with third_frame_lock:
                    tp = None if third_frame is None else third_frame.copy()
                if tp is not None:
                    try:
                        disp_rgb = cv2.cvtColor(tp, cv2.COLOR_BGR2RGB)
                        surf = pygame.surfarray.make_surface(disp_rgb.swapaxes(0, 1))
                        if screen.get_size() != surf.get_size():
                            surf = pygame.transform.smoothscale(surf, screen.get_size())
                        screen.blit(surf, (0, 0))
                        # # attach metrics to screen for follower view rendering
                        # try:
                        #     screen._metrics = (speed_kmh, lane_offset, lane_curvature)
                        # except Exception:
                        #     pass
                        pygame.display.flip()
                    except Exception:
                        with latest_frame_lock:
                            disp = None if latest_frame is None else latest_frame.copy()
                        draw_follower_view(screen, last_frame=disp)
                else:
                    with latest_frame_lock:
                        disp = None if latest_frame is None else latest_frame.copy()
                    # try:
                    #     screen._metrics = (speed_kmh, lane_offset, lane_curvature)
                    # except Exception:
                    #     pass
                    draw_follower_view(screen, last_frame=disp)

            time.sleep(0.05)

    except KeyboardInterrupt:
        pass

    finally:
        try:
            camera.stop()
            camera.destroy()
        except RuntimeError:
            pass

        # destroy third-person camera if present
        try:
            try:
                tc = third_cam
            except NameError:
                tc = None
            if tc is not None:
                try:
                    tc.stop()
                except Exception:
                    pass
                try:
                    tc.destroy()
                except Exception:
                    pass
        except Exception:
            pass

        try:
            vehicle.destroy()
        except RuntimeError:
            pass

        # ---- CLEAN UP TRAFFIC ----
        for v in spawned_traffic:
            try:
                v.destroy()
            except RuntimeError:
                pass

        node.destroy_node()
        rclpy.shutdown()
        pygame.quit()
        print("✔ Shutdown complete")



if __name__ == "__main__":
    main()
 