
# import sys
# import os
# import torch
# import cv2
# import numpy as np

# # --- Add YOLOP lib path ---
# import os, sys
# CURRENT_FILE = os.path.abspath(__file__)
# SRC_DIR = os.path.dirname(os.path.dirname(CURRENT_FILE))   # f150_lka_carla/src
# YOLOP_ROOT = os.path.join(SRC_DIR, "YOLOP")
# sys.path.insert(0, YOLOP_ROOT)

# from lib.models.YOLOP import get_net
# from lib.utils.augmentations import letterbox


# class YOLOPLaneDetector:
#     def __init__(self, model_path):
#         # --- Torch GPU safety config ---
#         torch.backends.cudnn.benchmark = False
#         torch.backends.cudnn.deterministic = True
#         torch.cuda.set_per_process_memory_fraction(0.6, 0)

#         self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

#         # --- Load YOLOP network ---
#         self.model = get_net(False)
#         checkpoint = torch.load(model_path, map_location=self.device)
#         self.model.load_state_dict(checkpoint['state_dict'], strict=False)

#         # --- Move to GPU in FP16 ---
#         self.model.to(self.device).half()
#         self.model.eval()

#         print("[YOLOP] Model loaded in FP16 mode")

#     def preprocess(self, img_bgr):
#         h, w = img_bgr.shape[:2]

#         # --- 1. Crop sky (top 35%)
#         img = img_bgr[int(h*0.35):h, :]

#         # --- 2. Resize to model input
#         img = cv2.resize(img, (640, 384))

#         # --- 3. Convert to LAB for contrast normalization
#         lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
#         l, a, b = cv2.split(lab)
#         l = cv2.equalizeHist(l)        # contrast enhancement
#         lab = cv2.merge((l,a,b))
#         img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

#         # --- 4. Slight Gaussian blur (removes asphalt texture noise)
#         img = cv2.GaussianBlur(img, (5,5), 0)

#         return img

#     @torch.no_grad()
#     def infer(self, img_bgr):

#         # --- Direct resize (must be divisible by 32) ---
#         img_resized = self.preprocess(img_bgr)

#         # --- Preprocess ---
#         img = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
#         img = img.astype(np.float32) / 255.0
#         img = torch.from_numpy(img).permute(2,0,1).unsqueeze(0)
#         img = img.to(self.device).half()
#         roi_mask = np.zeros_like(img[:,:,0])
#         cv2.fillPoly(roi_mask, [np.array([[0,384],[640,384],[480,200],[160,200]])], 255)
#         img[roi_mask==0] = 0

#         # --- Forward ---
#         outputs = self.model(img)

#         # --- Unwrap nested outputs safely ---
#         while isinstance(outputs, (list, tuple)) and len(outputs) == 1:
#             outputs = outputs[0]

#         ll_seg_out = outputs[-1]

#         if isinstance(ll_seg_out, (list, tuple)):
#             ll_seg_out = ll_seg_out[0]

#         # --- Convert to lane mask ---
#         lane_mask = torch.argmax(ll_seg_out, dim=1)
#         lane_mask = lane_mask.squeeze().detach().cpu().numpy().astype(np.uint8)

#         # --- Resize mask back to CARLA resolution ---
#         lane_mask = cv2.resize(
#             lane_mask,
#             (img_bgr.shape[1], img_bgr.shape[0]),
#             interpolation=cv2.INTER_NEAREST
#         )

#         return lane_mask
import sys, os
import torch
import cv2
import numpy as np

# --- Add YOLOP path ---
CURRENT_FILE = os.path.abspath(__file__)
SRC_DIR = os.path.dirname(os.path.dirname(CURRENT_FILE))
YOLOP_ROOT = os.path.join(SRC_DIR, "YOLOP")
sys.path.insert(0, YOLOP_ROOT)

from lib.models.YOLOP import get_net


class YOLOPLaneDetector:
    def __init__(self, model_path):

        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # --- Load model ---
        self.model = get_net(False)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['state_dict'], strict=False)

        self.model.to(self.device).half()
        self.model.eval()

        print("[YOLOP] Model loaded successfully")

    # # ---------------------------
    # # Image preprocessing
    # # ---------------------------
    # def preprocess(self, img_bgr):
    #     h, w = img_bgr.shape[:2]

    #     # Crop sky & car hood (top 35%)
    #     img = img_bgr[int(h*0.35):h, :]

    #     # Resize to YOLOP expected ratio
    #     img = cv2.resize(img, (640, 384))

    #     # Normalize lighting
    #     yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
    #     yuv[:,:,0] = cv2.equalizeHist(yuv[:,:,0])
    #     img = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)

    #     # Slight blur removes asphalt noise
    #     img = cv2.GaussianBlur(img, (5,5), 0)

    #     return img

    # # ---------------------------
    # # Inference
    # # ---------------------------
    # @torch.no_grad()
    # def infer(self, img_bgr):

    #     img_resized, crop_offset = self.preprocess(img_bgr)

    #     # --- Convert to tensor ---
    #     img = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    #     img = img.astype(np.float32) / 255.0
    #     img = torch.from_numpy(img).permute(2,0,1).unsqueeze(0)
    #     img = img.to(self.device).half()

    #     # --- Forward ---
    #     outputs = self.model(img)

    #     # --- Flatten YOLOP outputs safely ---
    #     if isinstance(outputs, (list, tuple)):
    #         # YOLOP returns (det, da, ll)
    #         ll_seg_out = outputs[-1]
    #     else:
    #         ll_seg_out = outputs

    #     # unwrap nested list
    #     if isinstance(ll_seg_out, (list, tuple)):
    #         ll_seg_out = ll_seg_out[0]

    #     # --- Convert segmentation to mask ---
    #     lane_mask = torch.argmax(ll_seg_out, dim=1)
    #     lane_mask = lane_mask.squeeze().cpu().numpy().astype(np.uint8)

    #     # --- Resize mask back to CARLA frame ---
    #     lane_mask = cv2.resize(
    #         lane_mask,
    #         (img_bgr.shape[1], img_bgr.shape[0] - crop_offset),
    #         interpolation=cv2.INTER_NEAREST
    #     )

    #     # --- Put mask back into full image height ---
    #     full_mask = np.zeros((img_bgr.shape[0], img_bgr.shape[1]), dtype=np.uint8)
    #     full_mask[crop_offset:img_bgr.shape[0], :] = lane_mask

    #     return full_mask
import sys
import os
import torch
import cv2
import numpy as np

# Add YOLOP root
CURRENT_FILE = os.path.abspath(__file__)
SRC_DIR = os.path.dirname(os.path.dirname(CURRENT_FILE))
YOLOP_ROOT = os.path.join(SRC_DIR, "YOLOP")
sys.path.insert(0, YOLOP_ROOT)

from lib.models.YOLOP import get_net


class YOLOPLaneDetector:
    def __init__(self, model_path):

        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # Load YOLOP
        self.model = get_net(False)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['state_dict'], strict=False)

        self.model.to(self.device).half()
        self.model.eval()

        print("[YOLOP] Model loaded successfully")

    def preprocess(self, img_bgr):
        # Only resize + mild blur (no crop!)
        img = cv2.resize(img_bgr, (640, 384))
        img = cv2.GaussianBlur(img, (3,3), 0)
        return img

    @torch.no_grad()
    def infer(self, img_bgr):

        img_resized = self.preprocess(img_bgr)

        img = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img = img_resized.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2,0,1).unsqueeze(0)
        img = img.to(self.device).half()

        # Forward
        outputs = self.model(img)

        # YOLOP returns (det, da, ll)
        ll_seg_out = outputs[2]

        # Convert segmentation → binary lane mask
        lane_mask = torch.argmax(ll_seg_out, dim=1)
        lane_mask = lane_mask.squeeze().detach().cpu().numpy().astype(np.uint8)

        # Resize mask back to CARLA image resolution
        lane_mask = cv2.resize(
            lane_mask,
            (img_bgr.shape[1], img_bgr.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

        return lane_mask
