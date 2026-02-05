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
# import os, sys
# CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# PROJECT_SRC = os.path.dirname(CURRENT_DIR)     # points to f150_lka_carla/src
# YOLOP_PATH = os.path.join(PROJECT_SRC, "YOLOP")
# YOLOP_LIB_PATH = os.path.join(PROJECT_SRC, "YOLOP", "lib")
# sys.path.insert(0, YOLOP_LIB_PATH)
# from lane_dl.detector import YOLOPLaneDetector
# from lane_dl.geometry import compute_lane_geometry  # draw_lanes

# yolop = YOLOPLaneDetector("YOLOP/weights/End-to-end.pth")
import sys
import os

YOLOP_PATH = "/home/rahul/f150_lka_carla/src/YOLOP"
sys.path.insert(0, YOLOP_PATH)

from lib.models.YOLOP import get_net
from lib.config import cfg
from lib.utils.utils import select_device
import torch


device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = get_net(cfg)
checkpoint = torch.load('YOLOP/weights/End-to-end.pth', map_location=device)
model.load_state_dict(checkpoint['state_dict'])
model.to(device).eval()

import torchvision.transforms as transforms

yolop_transform = transforms.Compose([
    transforms.ToTensor(),
])


# ================= GLOBAL STATE =================
steering_ros = 0.0
clutch = 0.0
brake = 0.0
throttle = 0.0
lane_offset = 0.0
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

use_camera_view = True
is_fullscreen = False
reverse_mode = False
shutdown_requested = False

# ===============================================

# list of spawned traffic actors for cleanup
spawned_traffic = []


# ================= ROS SUBSCRIBER =================
class SteeringSubscriber(Node):
    def __init__(self):
        super().__init__('steering_subscriber')
        # subscribe to individual Float32 topics published by UDP receiver
        self.create_subscription(Float32, '/vnm/steering_angle', self._on_steer, 10)
        self.create_subscription(Float32, '/vnm/brake', self._on_brake, 10)
        self.create_subscription(Float32, '/vnm/throttle', self._on_throttle, 10)
        self.create_subscription(Float32, '/vnm/clutch', self._on_clutch, 10)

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
# =================================================
def yolop_lane_mask(frame_bgr):
    h, w, _ = frame_bgr.shape

    # --- Preprocess exactly as YOLOP expects ---
    img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (640, 640))

    img = img.astype(np.float32) / 255.0
    img -= np.array([0.485, 0.456, 0.406])
    img /= np.array([0.229, 0.224, 0.225])

    img = torch.from_numpy(img).permute(2,0,1).unsqueeze(0).to(device)

    # --- Forward ---
    with torch.no_grad():
        det_out, da_seg_out, ll_seg_out = model(img)

    # --- Correct lane probability extraction ---
    lane_prob = torch.sigmoid(ll_seg_out[0][1]).cpu().numpy()

    # Resize back to camera size
    lane_prob = cv2.resize(lane_prob, (w, h))

    # Threshold
    lane_mask = (lane_prob > 0.35).astype(np.uint8) * 255

    return lane_mask


def process_image(image):
    global lane_offset, lane_curvature, lane_steer, latest_frame

    # Convert CARLA image to OpenCV
    img = np.frombuffer(image.raw_data, dtype=np.uint8)
    img = img.reshape((image.height, image.width, 4))[:, :, :3]
    vis = img.copy()
 
    h, w, _ = img.shape
    # =================================================
    # ========== COLOR MASK (WHITE + YELLOW) ==========
    # =================================================
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # CARLA-tuned white
    lower_white = np.array([0, 0, 180])
    upper_white = np.array([180, 60, 255])
    white_mask = cv2.inRange(hsv, lower_white, upper_white)

    # CARLA-tuned yellow
    lower_yellow = np.array([10, 80, 80])
    upper_yellow = np.array([40, 255, 255])
    yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

    color_mask = cv2.bitwise_or(white_mask, yellow_mask)

    # =================================================
    # ======= RECONNECT DOTTED LANE SEGMENTS =========
    # =================================================
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel_close)

    # Slight dilation to strengthen thin dotted paint
    color_mask = cv2.dilate(color_mask, np.ones((3,3), np.uint8), iterations=1)
        # === Preprocessing ===
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 160)
    edges = cv2.bitwise_and(edges, color_mask)
    # === Region of Interest ===
    roi = edges[int(h * 0.55):h, :]
    #=== Hough Line Detection ===
    lines = cv2.HoughLinesP(
        roi,
        rho=1,
        theta=np.pi / 180,
        threshold=50,
        minLineLength=50,
        maxLineGap=20
    )

    left_points = []
    right_points = []

    roi_offset = int(h * 0.55)

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]

            # Convert ROI coordinates to full image coordinates
            y1 += roi_offset
            y2 += roi_offset

            # Reject nearly horizontal segments (arrows, crosswalks)
            if abs(y2 - y1) < 20:
                continue

            slope = (y2 - y1) / (x2 - x1 + 1e-6)

            # Left lane: negative slope & left image region
            if slope < -0.5 and x1 < w * 0.45 and x2 < w * 0.45:
                left_points.append((x1, y1))
                left_points.append((x2, y2))

            # Right lane: positive slope & right image region
            elif slope > 0.5 and x1 > w * 0.55 and x2 > w * 0.55:
                right_points.append((x1, y1))
                right_points.append((x2, y2))

    # === Fit one line per lane ===
    def fit_lane(points):
        if len(points) < 6:
            return None
        xs = np.array([p[0] for p in points])
        ys = np.array([p[1] for p in points])
        fit = np.polyfit(ys, xs, 1)  # x = m*y + b
        return fit

    left_fit = fit_lane(left_points)
    right_fit = fit_lane(right_points)

    y_bottom = h
    y_top = int(h * 0.6)

    # === Draw lanes ===
    if left_fit is not None:
        x_bottom = int(left_fit[0] * y_bottom + left_fit[1])
        x_top = int(left_fit[0] * y_top + left_fit[1])
        cv2.line(vis, (x_bottom, y_bottom), (x_top, y_top), (0, 255, 0), 4)

    if right_fit is not None:
        x_bottom = int(right_fit[0] * y_bottom + right_fit[1])
        x_top = int(right_fit[0] * y_top + right_fit[1])
        cv2.line(vis, (x_bottom, y_bottom), (x_top, y_top), (0, 255, 0), 4)

    # === Compute lane center, offset, curvature, steering ===
    if left_fit is not None and right_fit is not None:
        left_x = left_fit[0] * y_bottom + left_fit[1]
        right_x = right_fit[0] * y_bottom + right_fit[1]

        lane_center = int((left_x + right_x) / 2)
        vehicle_center = w // 2

        cv2.line(vis, (lane_center, h), (lane_center, y_top), (255, 0, 0), 3)

        # Pixel to meter conversion
        xm_per_pix = 3.7 / (right_x - left_x + 1e-6)

        lane_offset = (vehicle_center - lane_center) * xm_per_pix

        # Simple curvature estimate
        lane_curvature = max(50.0, (right_x - left_x) ** 2 * 0.02)

        # Steering command
        lane_steer = np.clip(-lane_offset * 0.4, -1.0, 1.0)

        if abs(lane_offset) > 0.15:
            print(
                f"[F150 LKA] Offset: {lane_offset:+.2f} m | "
                f"Curvature: {lane_curvature:.1f} m"
            )

    # === Store final frame for display ===
    with latest_frame_lock:
        latest_frame = vis.copy()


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
        m = getattr(screen, '_metrics', None)
        if m is not None:
            speed_kmh, offset_m, curvature_m = m
            s1 = font.render(f'Speed: {speed_kmh:5.1f} km/h', True, (230, 230, 230))
            s2 = font.render(f'Offset: {offset_m:+.2f} m', True, (200, 200, 120))
            s3 = font.render(f'Curv: {curvature_m:6.1f} m', True, (180, 220, 180))
            screen.blit(s1, (16, 44))
            screen.blit(s2, (16, 68))
            screen.blit(s3, (16, 92))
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
    global use_camera_view, latest_frame, is_fullscreen, reverse_mode

    # ---- ROS INIT ----
    rclpy.init()
    node = SteeringSubscriber()
    threading.Thread(target=ros_spin, args=(node,), daemon=True).start()

    # ---- CARLA INIT ----
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    #world = client.get_world()
    world = client.load_world('Town05')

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
    cam_bp.set_attribute('image_size_y', '480')
    cam_bp.set_attribute('fov','70')
   # cam_bp.set_attribute('enable_postprocess_effects','False')

    cam_tf = carla.Transform(carla.Location(x=1.5, z=1.6))
    camera = world.spawn_actor(cam_bp, cam_tf, attach_to=vehicle)
    camera.listen(process_image)

    # ---- THIRD-PERSON CAMERA: chase view attached behind ego
    third_cam = None
    try:
        tp_bp = bp_lib.find('sensor.camera.rgb')
        tp_bp.set_attribute('image_size_x', '640')
        tp_bp.set_attribute('image_size_y', '480')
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
        screen = pygame.display.set_mode((1280, 720))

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
                            screen = pygame.display.set_mode((1280, 720))
                        print(f"[UI] Fullscreen = {is_fullscreen}")
                    # toggle reverse gear with 'r'
                    if event.key == pygame.K_r:
                        reverse_mode = not reverse_mode
                        print(f"[Control] Reverse mode = {reverse_mode}")

            # spectator follow is handled as part of follower rendering below

            with ros_lock:
                driver_steer = steering_ros
                #print(f"[F150 LKA] Driver steer: {driver_steer:+.2f}")

            final_steer = np.clip(
                driver_steer + 0.5 * lane_steer,
                -1.0, 1.0
            )
            #final_steer = driver_steer + 0.5 * lane_steer

            control = carla.VehicleControl()
            control.steer =driver_steer #driver_steer  # final_steer
            control.throttle = throttle
            control.brake = brake
            # set reverse flag according to toggle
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
                        # attach metrics to screen for follower view rendering
                        try:
                            screen._metrics = (speed_kmh, lane_offset, lane_curvature)
                        except Exception:
                            pass
                        pygame.display.flip()
                    except Exception:
                        with latest_frame_lock:
                            disp = None if latest_frame is None else latest_frame.copy()
                        draw_follower_view(screen, last_frame=disp)
                else:
                    with latest_frame_lock:
                        disp = None if latest_frame is None else latest_frame.copy()
                    try:
                        screen._metrics = (speed_kmh, lane_offset, lane_curvature)
                    except Exception:
                        pass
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
 