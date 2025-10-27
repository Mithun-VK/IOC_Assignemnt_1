import cv2
import numpy as np
import argparse
from collections import defaultdict, deque
import time


class HumanObjectTracker:
    def __init__(self, max_disappeared=50, max_distance=80,
                 conf_threshold=0.5, nms_threshold=0.3, reid_timeout=3.0):
        self.objects = dict()
        self.disappeared = dict()
        self.trajectories = defaultdict(lambda: deque(maxlen=64))
        self.next_object_id = 0
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.reid_timeout = reid_timeout  # seconds to keep deregistered object for reconnection

        self.net = cv2.dnn.readNetFromCaffe(
            "src/deploy.prototxt.txt",
            "src/res10_300x300_ssd_iter_140000.caffemodel"
        )

        self.colors = [
            (0, 255, 0), (0, 0, 255), (255, 0, 0), (0, 255, 255),
            (255, 0, 255), (255, 255, 0), (128, 0, 128), (255, 165, 0)
        ]

        # Store info for deregistered objects to enable re-identification
        self.deregistered = dict()  # object_id -> (last_centroid, dereg_time)

    def detect_humans(self, frame):
        (h, w) = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0)
        )
        self.net.setInput(blob)
        detections = self.net.forward()

        boxes = []
        confidences = []

        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > self.conf_threshold:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                width = endX - startX
                height = endY - startY
                if width > 30 and height > 60:
                    boxes.append([startX, startY, endX, endY])
                    confidences.append(float(confidence))

        indices = cv2.dnn.NMSBoxes(boxes, confidences, self.conf_threshold, self.nms_threshold)
        filtered_boxes = []
        if len(indices) > 0:
            for i in np.array(indices).flatten():
                filtered_boxes.append(boxes[i])
        return filtered_boxes

    def register(self, centroid):
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.trajectories[self.next_object_id] = deque(maxlen=64)
        self.trajectories[self.next_object_id].append(centroid)
        self.next_object_id += 1

    def deregister(self, object_id):
        if object_id in self.objects:
            last_centroid = self.objects[object_id]
            self.deregistered[object_id] = (last_centroid, time.time())

        self.objects.pop(object_id, None)
        self.disappeared.pop(object_id, None)
        self.trajectories.pop(object_id, None)

    def try_reidentification(self, new_centroid):
        # Try to match new centroid to any recently deregistered object within reid_timeout and max_distance
        now = time.time()
        for obj_id, (last_centroid, dereg_time) in list(self.deregistered.items()):
            if (now - dereg_time) > self.reid_timeout:
                # Remove old deregistered info
                self.deregistered.pop(obj_id)
                continue
            dist = np.linalg.norm(np.array(new_centroid) - np.array(last_centroid))
            if dist < self.max_distance:
                # Re-identify this object ID
                self.objects[obj_id] = new_centroid
                self.disappeared[obj_id] = 0
                self.trajectories[obj_id] = deque(maxlen=64)
                self.trajectories[obj_id].append(new_centroid)
                self.deregistered.pop(obj_id)
                return obj_id
        return None

    def update(self, boxes):
        input_centroids = np.array([
            (int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)) for b in boxes
        ])

        if len(input_centroids) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        if len(self.objects) == 0:
            for centroid in input_centroids:
                # Try re-identification first
                obj_id = self.try_reidentification(centroid)
                if obj_id is None:
                    self.register(centroid)
        else:
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())

            D = np.linalg.norm(np.array(object_centroids)[:, None] - input_centroids[None, :], axis=2)

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows, used_cols = set(), set()

            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row, col] > self.max_distance:
                    continue
                object_id = object_ids[row]
                self.objects[object_id] = tuple(input_centroids[col])
                self.disappeared[object_id] = 0
                self.trajectories[object_id].append(tuple(input_centroids[col]))

                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(D.shape[0])) - used_rows
            unused_cols = set(range(D.shape[1])) - used_cols

            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            for col in unused_cols:
                centroid = tuple(input_centroids[col])
                obj_id = self.try_reidentification(centroid)
                if obj_id is None:
                    self.register(centroid)
                else:
                    self.objects[obj_id] = centroid
                    self.disappeared[obj_id] = 0
                    self.trajectories[obj_id].append(centroid)

        return self.objects

    def estimate_speed(self, object_id, current_position):
        # Optional: speed calc can be implemented if needed
        return 0

    def draw_label(self, img, text, pos, bg_color):
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.6
        thickness = 1
        text_size, baseline = cv2.getTextSize(text, font, scale, thickness)
        x, y = pos
        overlay = img.copy()
        cv2.rectangle(overlay, (x, y - text_size[1] - baseline), (x + text_size[0], y + baseline), bg_color, -1)
        cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
        cv2.putText(img, text, (x, y), font, scale, (255, 255, 255), thickness)

    def draw_trajectories(self, frame):
        overlay = frame.copy()
        for object_id, pts in self.trajectories.items():
            color = self.colors[object_id % len(self.colors)]
            for i in range(1, len(pts)):
                thickness = int(np.sqrt(64 / float(i + 1)) * 2.5)
                cv2.line(overlay, pts[i - 1], pts[i], color, thickness)
        cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
        return frame

    def draw(self, frame, boxes):
        for object_id, centroid in self.objects.items():
            color = self.colors[object_id % len(self.colors)]
            bbox = boxes[object_id] if object_id < len(boxes) else None
            if bbox:
                (startX, startY, endX, endY) = bbox
                cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)
                label = f"ID {object_id}"
                self.draw_label(frame, label, (startX, startY - 10), color)
            cv2.circle(frame, centroid, 5, color, -1)


def main():
    parser = argparse.ArgumentParser(description="Human Object Tracker with Re-ID")
    parser.add_argument("--src", type=int, default=0, help="Camera source index")
    parser.add_argument("--width", type=int, default=800, help="Camera frame width")
    parser.add_argument("--height", type=int, default=600, help="Camera frame height")
    parser.add_argument("--max_disappeared", type=int, default=50, help="Max frames object can disappear")
    parser.add_argument("--max_distance", type=int, default=80, help="Max distance for matching")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.src)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        print(f"Could not open camera source {args.src}")
        return

    tracker = HumanObjectTracker(max_disappeared=args.max_disappeared,
                                max_distance=args.max_distance)

    print("Human Object Tracker with Re-ID started.")
    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        boxes = tracker.detect_humans(frame)
        tracker.update(boxes)
        tracker.draw(frame, boxes)
        tracker.draw_trajectories(frame)

        cv2.imshow("Human Object Tracker", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
