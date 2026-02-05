# # import numpy as np
# # import cv2

# # def compute_lane_geometry(lane_mask, img_width):
# #     ys, xs = np.where(lane_mask > 0)

# #     # if no lane pixels found → return zeros instead of throwing
# #     if len(xs) < 50:   # threshold
# #         return None, None, 0.0, 1000.0

# #     # split left/right by image center
# #     center = img_width // 2
# #     left_x = xs[xs < center]
# #     right_x = xs[xs >= center]

# #     if len(left_x) < 20 or len(right_x) < 20:
# #         return None, None, 0.0, 1000.0

# #     left_mean = np.mean(left_x)
# #     right_mean = np.mean(right_x)

# #     lane_center = (left_mean + right_mean) / 2
# #     vehicle_center = center

# #     xm_per_pix = 3.7 / (right_mean - left_mean + 1e-6)
# #     lane_offset = (vehicle_center - lane_center) * xm_per_pix

# #     curvature = max(50.0, (right_mean - left_mean) ** 2 * 0.02)

# #     # generate simple straight lines for drawing
# #     plot_y = np.linspace(0, lane_mask.shape[0]-1, num=20)
# #     left_fitx = np.full_like(plot_y, left_mean)
# #     right_fitx = np.full_like(plot_y, right_mean)

# #     return (left_fitx, right_fitx), plot_y, lane_offset, curvature



# # def draw_lanes(img, fit_x, plot_y):
# #     if fit_x is None:
# #         return
# #     left_fitx, right_fitx = fit_x
# #     for i in range(len(plot_y)-1):
# #         cv2.line(img,
# #                  (int(left_fitx[i]), int(plot_y[i])),
# #                  (int(left_fitx[i+1]), int(plot_y[i+1])),
# #                  (0,255,0), 3)
# #         cv2.line(img,
# #                  (int(right_fitx[i]), int(plot_y[i])),
# #                  (int(right_fitx[i+1]), int(plot_y[i+1])),
# #                  (0,255,0), 3)


# import numpy as np
# import cv2


# # -------------------------------------------------
# def compute_lane_geometry(lane_mask, img_width):

#     # Clean mask
#     kernel = np.ones((5,5), np.uint8)
#     lane_mask = cv2.morphologyEx(lane_mask, cv2.MORPH_OPEN, kernel)
#     lane_mask = cv2.morphologyEx(lane_mask, cv2.MORPH_DILATE, kernel)

#     # Apply ROI
#     h, w = lane_mask.shape
#     roi = np.zeros_like(lane_mask)
#     pts = np.array([[0,h], [w,h], [int(0.65*w), int(0.55*h)], [int(0.35*w), int(0.55*h)]])
#     cv2.fillPoly(roi,[pts],255)
#     lane_mask = cv2.bitwise_and(lane_mask, roi)

#     # Collect lane pixels
#     ys, xs = np.where(lane_mask > 0)

#     if len(xs) < 800:
#         raise Exception("Not enough lane points detected")

#     # Split left/right by image center
#     midpoint = img_width // 2
#     left_x = xs[xs < midpoint]
#     left_y = ys[xs < midpoint]

#     right_x = xs[xs >= midpoint]
#     right_y = ys[xs >= midpoint]

#     if len(left_x) < 200 or len(right_x) < 200:
#         raise Exception("Lane split weak")

#     # Fit polynomial
#     left_fit = np.polyfit(left_y, left_x, 2)
#     right_fit = np.polyfit(right_y, right_x, 2)

#     plot_y = np.linspace(0, h-1, h)

#     left_fitx = left_fit[0]*plot_y**2 + left_fit[1]*plot_y + left_fit[2]
#     right_fitx = right_fit[0]*plot_y**2 + right_fit[1]*plot_y + right_fit[2]

#     # Offset
#     lane_center = (left_fitx[-1] + right_fitx[-1]) / 2
#     vehicle_center = img_width / 2
#     xm_per_pix = 3.7 / (right_fitx[-1] - left_fitx[-1])
#     lane_offset = (vehicle_center - lane_center) * xm_per_pix

#     # Curvature
#     y_eval = np.max(plot_y)
#     left_curverad = ((1 + (2*left_fit[0]*y_eval + left_fit[1])**2)**1.5) / abs(2*left_fit[0])
#     right_curverad = ((1 + (2*right_fit[0]*y_eval + right_fit[1])**2)**1.5) / abs(2*right_fit[0])
#     lane_curvature = (left_curverad + right_curverad) / 2

#     return (left_fitx, right_fitx), plot_y, lane_offset, lane_curvature, left_fit, right_fit



# # -------------------------------------------------
# def draw_lanes(img, fit_x, plot_y):

#     if fit_x is None:
#         return

#     left_fitx, right_fitx = fit_x

#     # Reject vertical glitches
#     if abs(left_fitx[-1] - left_fitx[0]) < 50:
#         return
#     if abs(right_fitx[-1] - right_fitx[0]) < 50:
#         return

#     left_pts = np.array([np.transpose(np.vstack([left_fitx, plot_y]))], np.int32)
#     right_pts = np.array([np.transpose(np.vstack([right_fitx, plot_y]))], np.int32)

#     cv2.polylines(img, left_pts, False, (0,255,255), 4)
#     cv2.polylines(img, right_pts, False, (0,255,255), 4)
# import math
# import cv2
# import numpy as np


# def draw_predicted_lane(vis, ey, psi, curvature, color=(0, 255, 0)):
#     """
#     Draw predicted lane center based on lateral error, heading error, curvature
#     OEM-style visualization (F-150 LKA)
#     """
#     h, w, _ = vis.shape

#     y_vals = np.linspace(int(h * 0.6), h, num=25)
#     x_center = w // 2

#     pts = []
#     for y in y_vals:
#         dy = h - y

#         # Kinematic lane prediction model
#         dx = (
#             ey * (w / 3.7) +          # lateral offset scaling
#             math.tan(psi) * dy +      # heading error term
#             0.5 * curvature * dy * dy # curvature term
#         )

#         x = int(x_center - dx)
#         pts.append((x, int(y)))

#     for i in range(len(pts)-1):
#         cv2.line(vis, pts[i], pts[i+1], color, 3)



# def draw_lane_boundaries(vis, left_fit, right_fit,
#                           color_left=(255, 0, 0),
#                           color_right=(0, 0, 255)):
#     """
#     Draw left/right polynomial lane boundaries
#     left_fit, right_fit = [a,b,c] for x = a*y^2 + b*y + c
#     """

#     if left_fit is None or right_fit is None:
#         return

#     h, w, _ = vis.shape
#     y_vals = np.linspace(0, h-1, num=h//3)

#     left_pts = []
#     right_pts = []

#     for y in y_vals:
#         lx = int(left_fit[0]*y*y + left_fit[1]*y + left_fit[2])
#         rx = int(right_fit[0]*y*y + right_fit[1]*y + right_fit[2])

#         lx = max(0, min(w-1, lx))
#         rx = max(0, min(w-1, rx))

#         left_pts.append((lx, int(y)))
#         right_pts.append((rx, int(y)))

#     for i in range(len(left_pts)-1):
#         cv2.line(vis, left_pts[i], left_pts[i+1], color_left, 3)

#     for i in range(len(right_pts)-1):
#         cv2.line(vis, right_pts[i], right_pts[i+1], color_right, 3)
import numpy as np
import cv2
import math


def compute_lane_geometry(lane_mask, img_width):

    h, w = lane_mask.shape

    roi_top = int(h * 0.55)
    roi = lane_mask[roi_top:h, :]

    ys, xs = np.where(roi > 0)

    if len(xs) < 80:
        raise Exception("Not enough lane points")

    ys = ys + roi_top

    midpoint = w // 2
    left_x = xs[xs < midpoint]
    left_y = ys[xs < midpoint]
    right_x = xs[xs >= midpoint]
    right_y = ys[xs >= midpoint]

    if len(left_x) < 40 or len(right_x) < 40:
        raise Exception("Weak lane split")

    left_fit = np.polyfit(left_y, left_x, 2)
    right_fit = np.polyfit(right_y, right_x, 2)

    plot_y = np.linspace(roi_top, h-1, 50)

    left_fit_x = left_fit[0]*plot_y**2 + left_fit[1]*plot_y + left_fit[2]
    right_fit_x = right_fit[0]*plot_y**2 + right_fit[1]*plot_y + right_fit[2]

    fit_x = (left_fit_x + right_fit_x) / 2

    lane_center = fit_x[-1]
    vehicle_center = img_width / 2

    xm_per_pix = 3.7 / (right_fit_x[-1] - left_fit_x[-1])
    lane_offset = (vehicle_center - lane_center) * xm_per_pix

    y_eval = np.max(plot_y)
    curvature = ((1 + (2*left_fit[0]*y_eval + left_fit[1])**2)**1.5) / abs(2*left_fit[0])

    return fit_x, plot_y, lane_offset, curvature, left_fit, right_fit


def draw_lanes(vis, fit_x, plot_y, color=(0,255,0)):

    pts = []
    for x,y in zip(fit_x, plot_y):
        pts.append((int(x), int(y)))

    for i in range(len(pts)-1):
        cv2.line(vis, pts[i], pts[i+1], color, 4)


def draw_lane_boundaries(vis, left_fit, right_fit,
                          color_left=(255,0,0),
                          color_right=(0,0,255)):

    if left_fit is None or right_fit is None:
        return

    h, w, _ = vis.shape
    plot_y = np.linspace(int(h*0.45), h-1, num=50)

    left_x = left_fit[0]*plot_y**2 + left_fit[1]*plot_y + left_fit[2]
    right_x = right_fit[0]*plot_y**2 + right_fit[1]*plot_y + right_fit[2]

    for i in range(len(plot_y)-1):
        cv2.line(vis,
                 (int(left_x[i]), int(plot_y[i])),
                 (int(left_x[i+1]), int(plot_y[i+1])),
                 color_left, 3)

        cv2.line(vis,
                 (int(right_x[i]), int(plot_y[i])),
                 (int(right_x[i+1]), int(plot_y[i+1])),
                 color_right, 3)
