import cv2
import cv2.aruco as aruco
import argparse
import numpy as np

class Detection:

    def plant_health(self, rotated, detected_ids):
        print("Finding plant health")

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

            if 35 <= h <= 85 and s > 50:  # green range in HSV
                color = "Green"
            elif r > 80 and g < 100:  # brownish
                color = "Brown"
            else:
                color = "Unknown"

            # map to block + plant letter
            if color == "Brown":
                if idx <= 6:  # block 1
                    plant_letter = chr(ord("A") + (idx - 1))
                    block1_unhealthy.append(f"P1{plant_letter}")
                else:  # block 2
                    plant_letter = chr(ord("A") + (idx - 7))
                    block2_unhealthy.append(f"P2{plant_letter}")

        # report
        report_lines = []
        report_lines.append(f"Detected marker IDs: {detected_ids.tolist()}")
        report_lines.append(f"Infected plant in Block 1: {' '.join(block1_unhealthy) if block1_unhealthy else 'None'}")
        report_lines.append(f"Infected plant in Block 2: {' '.join(block2_unhealthy) if block2_unhealthy else 'None'}")

        with open("plant_report.txt", "w") as f:
            f.write("\n".join(report_lines))

        print("Report written to plant_report.txt")


    def aruco_align(self, img, corners, ids):
        print("aruco align called")

        ids = ids.flatten()
        marker_points = {ids[i]: corners[i][0] for i in range(len(ids))}

        if 80 not in marker_points or 90 not in marker_points:
            print("Missing required markers 80 or 90")
            return None

        def center(pts): return pts.mean(axis=0)

        src_points = []

        src_points.append(center(marker_points[80]))

        # If you also have marker 85 (top-right), use it, else approximate
        if 85 in marker_points:
            src_points.append(center(marker_points[85]))
        else:
            print("No 85 marker, estimating top-right from 80/90")
            src_points.append([marker_points[90][:,0].max(), marker_points[80][:,1].min()])

        # Bottom-right (90)
        src_points.append(center(marker_points[90]))

        # If you also have marker 95 (bottom-left), use it, else approximate
        if 95 in marker_points:
            src_points.append(center(marker_points[95]))
        else:
            print("No 95 marker, estimating bottom-left from 80/90")
            src_points.append([marker_points[80][:,0].min(), marker_points[90][:,1].max()])

        src_points = np.array(src_points, dtype="float32")
        
        dst_points = np.array([
            [0, 0],
            [900 - 1, 0],
            [900 - 1, 900 - 1],
            [0, 900 - 1]
        ], dtype="float32")

        # persp transform
        M = cv2.getPerspectiveTransform(src_points, dst_points)
        warped = cv2.warpPerspective(img, M, (900, 900))

        print("Perspective warp done → 900x900 square")

        # return warped

        self.plant_health(warped, ids)
        # return rotated
        
        # cv2.imshow("Aligned image", warped)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()


    def aruco_detection(self, img):
        print("Converting to grayscale")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_100)
        params = aruco.DetectorParameters()
        detector = aruco.ArucoDetector(aruco_dict, params)

        corners, ids, rejected = detector.detectMarkers(gray)

        if ids is not None:
            ids_list = [int(marker_id[0]) for marker_id in ids]
            print("Detected IDs:", ids_list)

            # Draw markers + IDs
            aruco.drawDetectedMarkers(img, corners, ids)
            for i, corner in enumerate(corners):
                top_left = tuple(corner[0][0].astype(int))
                cv2.putText(img, str(ids[i][0]),
                            (top_left[0], top_left[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 255, 0), 2, cv2.LINE_AA)

            # ✅ Call align ONCE after loop
            aligned = self.aruco_align(img, corners, ids)
            if aligned is not None:
                cv2.imshow("Aligned image", aligned)
                cv2.waitKey(0)
                cv2.destroyAllWindows()

        return corners, ids

    def img_parser(self):

        parser = argparse.ArgumentParser()
        parser.add_argument("--image", required=True, help="Image path")
        args = parser.parse_args()

        
        self.image = cv2.imread(args.image)
        if self.image is None:
            print("Image not found")
        else:
            print("Image loaded")
            self.aruco_detection(self.image)
    
if __name__ == "__main__":
    d = Detection()
    d.img_parser()