import cv2
import cv2.aruco as aruco
import argparse
import numpy as np
import os

class Detection:

    def plant_health(self, rotated, detected_ids):
        points = [
            (170,600), (170,659), (170,733),
            (305,596), (305,659), (305,733),
            (590,599), (590,669), (590,733),
            (730,599), (730,669), (730,733)
        ]

        block1_unhealthy = []
        block2_unhealthy = []

        for idx, (x, y) in enumerate(points, start=1):
            x1, y1 = max(0, x - 5), max(0, y - 5)
            x2, y2 = min(rotated.shape[1], x + 5), min(rotated.shape[0], y + 5)

            roi = rotated[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            avg_color = roi.mean(axis=(0, 1)).astype(int)
            b, g, r = avg_color

            hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            avg_hsv = hsv_roi.mean(axis=(0, 1)).astype(int)
            h, s, v = avg_hsv

            if 35 <= h <= 85 and s > 50:  # green
                color = "Green"
            elif r > 80 and g < 100:  # brownish
                color = "Brown"
            else:
                color = "Unknown"

            if color == "Brown":
                if idx <= 6:  # block 1
                    plant_letter = chr(ord("A") + (idx - 1))
                    block1_unhealthy.append(f"P1{plant_letter}")
                else:  # block 2
                    plant_letter = chr(ord("A") + (idx - 7))
                    block2_unhealthy.append(f"P2{plant_letter}")

        report_lines = []
        report_lines.append(f"Detected marker IDs: {detected_ids.tolist()}")
        report_lines.append(f"Infected plant in Block 1: {' '.join(block1_unhealthy) if block1_unhealthy else 'None'}")
        report_lines.append(f"Infected plant in Block 2: {' '.join(block2_unhealthy) if block2_unhealthy else 'None'}")

        out_path = os.path.join(os.path.dirname(__file__), "plant_report.txt")
        with open(out_path, "w") as f:
            f.write("\n".join(report_lines))


    def aruco_align(self, img, corners, ids):
        ids = ids.flatten()
        marker_points = {ids[i]: corners[i][0] for i in range(len(ids))}

        if 80 not in marker_points or 90 not in marker_points:
            return None

        def center(pts): return pts.mean(axis=0)

        src_points = []
        src_points.append(center(marker_points[80]))

        if 85 in marker_points:
            src_points.append(center(marker_points[85]))
        else:
            src_points.append([marker_points[90][:,0].max(), marker_points[80][:,1].min()])

        src_points.append(center(marker_points[90]))

        if 95 in marker_points:
            src_points.append(center(marker_points[95]))
        else:
            src_points.append([marker_points[80][:,0].min(), marker_points[90][:,1].max()])

        src_points = np.array(src_points, dtype="float32")
        
        dst_points = np.array([
            [0, 0],
            [900 - 1, 0],
            [900 - 1, 900 - 1],
            [0, 900 - 1]
        ], dtype="float32")

        M = cv2.getPerspectiveTransform(src_points, dst_points)
        warped = cv2.warpPerspective(img, M, (900, 900))

        self.plant_health(warped, ids)


    def aruco_detection(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_100)
        params = aruco.DetectorParameters()
        detector = aruco.ArucoDetector(aruco_dict, params)

        corners, ids, _ = detector.detectMarkers(gray)

        if ids is not None:
            self.aruco_align(img, corners, ids)

        return corners, ids


    def img_parser(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--image", required=True, help="Image path")
        args = parser.parse_args()

        self.image = cv2.imread(args.image)
        if self.image is not None:
            self.aruco_detection(self.image)
    
if __name__ == "__main__":
    d = Detection()
    d.img_parser()
