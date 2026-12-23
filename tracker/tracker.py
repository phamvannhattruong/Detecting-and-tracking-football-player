from types import SimpleNamespace
import cv2
import numpy as np
from utils.bbox_utils import get_bbox_width, get_center_of_bbox
from ultralytics import YOLO
from ultralytics.trackers.bot_sort import BOTSORT
import supervision as sv
import pickle
import os


class _DetectionsAdapter:
    """Adapter converting supervision.Detections to the interface expected by Ultralytics BOTSORT."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xyxy = xyxy.astype(np.float32) if len(xyxy) else np.empty((0, 4), dtype=np.float32)
        self.conf = conf.astype(np.float32) if len(conf) else np.empty((0,), dtype=np.float32)
        self.cls = cls.astype(np.float32) if len(cls) else np.empty((0,), dtype=np.float32)
        if len(self.xyxy):
            w = self.xyxy[:, 2] - self.xyxy[:, 0]
            h = self.xyxy[:, 3] - self.xyxy[:, 1]
            cx = self.xyxy[:, 0] + w * 0.5
            cy = self.xyxy[:, 1] + h * 0.5
            self.xywh = np.stack([cx, cy, w, h], axis=1).astype(np.float32)
        else:
            self.xywh = np.empty((0, 4), dtype=np.float32)

    @classmethod
    def from_supervision(cls, detections: sv.Detections) -> "_DetectionsAdapter":
        if len(detections) == 0:
            return cls(
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )
        conf = detections.confidence if detections.confidence is not None else np.ones(len(detections), dtype=np.float32)
        class_id = detections.class_id if detections.class_id is not None else np.zeros(len(detections), dtype=np.float32)
        return cls(detections.xyxy, conf, class_id)

    def __len__(self) -> int:
        return len(self.xyxy)

    def __getitem__(self, idx) -> "_DetectionsAdapter":
        return _DetectionsAdapter(self.xyxy[idx], self.conf[idx], self.cls[idx])


class Tracker:
    def __init__(self, model_path: str, frame_rate: int = 25):
        self.model = YOLO(model_path)
        self.frame_rate = frame_rate
        self._botsort_args = SimpleNamespace(
            tracker_type="botsort",
            track_high_thresh=0.4,
            track_low_thresh=0.1,
            new_track_thresh=0.45,
            track_buffer=90,
            match_thresh=0.85,
            fuse_score=True,
            gmc_method="sparseOptFlow",
            proximity_thresh=0.5,
            appearance_thresh=0.8,
            with_reid=False,
            model="auto",
        )
        self.player_tracker = BOTSORT(args=self._botsort_args, frame_rate=frame_rate)
        self.referee_tracker = BOTSORT(args=self._botsort_args, frame_rate=frame_rate)

    def reset_trackers(self, frame_rate: int | None = None):
        if frame_rate is not None and frame_rate > 0:
            self.frame_rate = int(round(frame_rate))
        self.player_tracker = BOTSORT(args=self._botsort_args, frame_rate=self.frame_rate)
        self.referee_tracker = BOTSORT(args=self._botsort_args, frame_rate=self.frame_rate)
        self.player_tracker.reset()
        self.referee_tracker.reset()

    def process_frame(self, frame, conf: float = 0.15):
        """Detect, track (BoT-SORT), and annotate a single frame for real-time streaming."""
        detection = self.model.predict(frame, conf=conf, verbose=False)[0]
        cls_name = detection.names
        cls_name_inv = {v: k for k, v in cls_name.items()}

        detection_supervision = sv.Detections.from_ultralytics(detection)

        if "goalkeeper" in cls_name_inv:
            goalkeeper_mask = detection_supervision.class_id == cls_name_inv["goalkeeper"]
            detection_supervision.class_id[goalkeeper_mask] = cls_name_inv["player"]

        frame_tracks = {"player": {}, "referee": {}, "ball": {}}

        player_detections = detection_supervision[
            detection_supervision.class_id == cls_name_inv["player"]
        ].with_nms(threshold=0.5, class_agnostic=True)

        referee_detections = detection_supervision[
            detection_supervision.class_id == cls_name_inv["referee"]
        ].with_nms(threshold=0.5, class_agnostic=True)

        tracked_players = self.player_tracker.update(
            _DetectionsAdapter.from_supervision(player_detections),
            img=frame,
        )
        tracked_referees = self.referee_tracker.update(
            _DetectionsAdapter.from_supervision(referee_detections),
            img=frame,
        )

        annotated = frame.copy()

        for track in tracked_players:
            bbox = track[:4].tolist()
            track_id = int(track[4])
            frame_tracks["player"][track_id] = {"bbox": bbox}
            annotated = self.draw_ellipse(annotated, bbox, (0, 0, 255), track_id)

        for track in tracked_referees:
            bbox = track[:4].tolist()
            track_id = int(track[4])
            frame_tracks["referee"][track_id] = {"bbox": bbox}
            annotated = self.draw_ellipse(annotated, bbox, (0, 255, 255))

        ball_detections = detection_supervision[
            detection_supervision.class_id == cls_name_inv["ball"]
        ]
        if len(ball_detections) > 0:
            best_ball_idx = int(np.argmax(ball_detections.confidence))
            ball_bbox = ball_detections.xyxy[best_ball_idx].tolist()
            frame_tracks["ball"][1] = {"bbox": ball_bbox}
            annotated = self.draw_traingle(annotated, ball_bbox, (0, 255, 0))

        return annotated, frame_tracks

    def detect_frames(self, frames):
        batch_size = 20
        detection = []
        for i in range(0, len(frames), batch_size):
            detection_batch = self.model.predict(frames[i:i+batch_size], conf=0.15)
            detection += detection_batch
        return detection

    def draw_ellipse(self, frame, bbox, color, track_id = None):
        y2 = int(bbox[3])
        x_center, _ = get_center_of_bbox(bbox)
        width = get_bbox_width(bbox)

        cv2.ellipse(
            frame,
            center=(x_center, y2),
            axes=(int(width), int(0.35 * width)),
            angle=0.0,
            startAngle=-45,
            endAngle=235,
            color=color,
            thickness=2,
            lineType=cv2.LINE_4
        )

        rectangle_width = 40
        rectangle_height = 20
        x1_rect = x_center - rectangle_width//2
        x2_rect = x_center + rectangle_width//2
        y1_rect = (y2 - rectangle_height//2)
        y2_rect = (y2 + rectangle_height//2)
        if track_id is not None:
            cv2.rectangle(frame, (int(x1_rect), int(y1_rect)), (int(x2_rect), int(y2_rect)) , color, cv2.FILLED)
            x1_text = x1_rect + 12
            if track_id > 99:
                x1_text -= 10
            cv2.putText(
                frame,
                f"{track_id}",
                (int(x1_text), int(y1_rect + 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )

        return frame

    def draw_traingle(self, frame, bbox, color):
        y = int(bbox[1])
        x, _ = get_center_of_bbox(bbox)

        triangle_point = np.array([
            [x, y],
            [x - 10, y - 20],
            [x + 10, y - 20],
        ])

        cv2.drawContours(frame, [triangle_point], 0, color, cv2.FILLED)
        cv2.drawContours(frame, [triangle_point], 0, (0, 0, 0), 2)

        return frame
    def get_object_tracks(self, frames, read_from_stub = False, stub_path = None):

        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path, 'rb') as f:
                tracks = pickle.load(f)
            return tracks

        detections = self.detect_frames(frames)

        tracks = {
            "player": [],
            "ball": [],
            "referee": []
        }

        self.player_tracker.reset()
        self.referee_tracker.reset()

        for frame_nums, detection in enumerate(detections):
            cls_name = detection.names
            cls_name_inv = {v: k for k, v in cls_name.items()}

            detection_supervision = sv.Detections.from_ultralytics(detection)

            # Gộp goalkeeper vào class player
            if "goalkeeper" in cls_name_inv:
                goalkeeper_mask = detection_supervision.class_id == cls_name_inv["goalkeeper"]
                detection_supervision.class_id[goalkeeper_mask] = cls_name_inv["player"]

            tracks["player"].append({})
            tracks["referee"].append({})
            tracks["ball"].append({})

            # Tách riêng player, referee và ball để không tranh/nhảy ID giữa các class
            player_detections = detection_supervision[
                detection_supervision.class_id == cls_name_inv["player"]
            ].with_nms(threshold=0.5, class_agnostic=True)

            referee_detections = detection_supervision[
                detection_supervision.class_id == cls_name_inv["referee"]
            ].with_nms(threshold=0.5, class_agnostic=True)

            tracked_players = self.player_tracker.update(
                _DetectionsAdapter.from_supervision(player_detections),
                img=frames[frame_nums],
            )
            tracked_referees = self.referee_tracker.update(
                _DetectionsAdapter.from_supervision(referee_detections),
                img=frames[frame_nums],
            )

            for track in tracked_players:
                bbox = track[:4].tolist()
                track_id = int(track[4])
                tracks["player"][frame_nums][track_id] = {"bbox": bbox}

            for track in tracked_referees:
                bbox = track[:4].tolist()
                track_id = int(track[4])
                tracks["referee"][frame_nums][track_id] = {"bbox": bbox}

            # Ball không đưa vào ByteTrack (chọn detection có confidence cao nhất mỗi frame)
            ball_detections = detection_supervision[
                detection_supervision.class_id == cls_name_inv["ball"]
            ]
            if len(ball_detections) > 0:
                best_ball_idx = int(np.argmax(ball_detections.confidence))
                tracks["ball"][frame_nums][1] = {
                    "bbox": ball_detections.xyxy[best_ball_idx].tolist()
                }

        if stub_path is not None:
            with open(stub_path, 'wb') as f:
                pickle.dump(tracks, f)
        return tracks

    def draw_annotation(self, video_frame, tracks):
        output_video_frames = []

        for frame_nums, frame in enumerate(video_frame):
            frame = frame.copy()

            player_dict = tracks["player"][frame_nums]
            ball_dict = tracks["ball"][frame_nums]
            referee_dict = tracks["referee"][frame_nums]

            for track_id, player in player_dict.items():
                frame = self.draw_ellipse(frame, player["bbox"], (0, 0, 255), track_id)

            for _, referee in referee_dict.items():
                frame = self.draw_ellipse(frame, referee["bbox"], (0, 255, 255))

            for track_id, ball in ball_dict.items():
                frame = self.draw_traingle(frame, ball["bbox"], (0, 255, 0))

            output_video_frames.append(frame)
        return output_video_frames