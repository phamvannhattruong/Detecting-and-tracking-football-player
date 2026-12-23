import math
import cv2
import numpy as np


class PlayerStatsCalculator:
    """
    Calculates real-time per-player distance covered (meters) with camera motion
    compensation and ball touch counts.
    """

    def __init__(
        self,
        fps: float = 25.0,
        avg_player_height_m: float = 1.78,
        max_sprint_speed_mps: float = 11.5,
        min_step_m: float = 0.03,
        same_player_touch_cooldown_frames: int = 12,
        min_confirm_frames: int = 2,
    ):
        self.fps = max(float(fps), 1.0)
        self.dt = 1.0 / self.fps
        self.avg_player_height_m = avg_player_height_m
        self.max_step_m = max_sprint_speed_mps * self.dt
        self.min_step_m = min_step_m
        self.same_player_touch_cooldown_frames = same_player_touch_cooldown_frames
        self.min_confirm_frames = min_confirm_frames

        self.reset(fps=fps)

    def reset(self, fps: float | None = None):
        if fps is not None and fps > 0:
            self.fps = float(fps)
            self.dt = 1.0 / self.fps
            self.max_step_m = 11.5 * self.dt

        self.frame_idx = 0
        self.prev_gray: np.ndarray | None = None
        self.scale = 0.25  # Downscale for fast optical flow (~1-2ms/frame)

        # Per-player tracking state
        self.prev_foot: dict[int, tuple[float, float]] = {}
        self.prev_seen_frame: dict[int, int] = {}
        self.smooth_height: dict[int, float] = {}
        self.distance_m: dict[int, float] = {}
        self.touches: dict[int, int] = {}

        # Ball touch state machine
        self.active_touch_player: int | None = None
        self.last_touch_frame: dict[int, int] = {}
        self.candidate_player: int | None = None
        self.candidate_streak: int = 0
        self.frames_without_ball_contact: int = 0

    def _estimate_camera_warp(self, frame: np.ndarray, player_bboxes: list[list[float]]) -> np.ndarray:
        """Estimate 2x3 affine warp from previous frame to current frame (in full-res coords)."""
        small_w = max(1, int(frame.shape[1] * self.scale))
        small_h = max(1, int(frame.shape[0] * self.scale))
        gray = cv2.cvtColor(cv2.resize(frame, (small_w, small_h)), cv2.COLOR_BGR2GRAY)

        identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            self.prev_gray = gray
            return identity

        # Mask out player boxes so optical flow tracks pitch/background motion
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        for bbox in player_bboxes:
            x1 = max(0, int(bbox[0] * self.scale) - 2)
            y1 = max(0, int(bbox[1] * self.scale) - 2)
            x2 = min(small_w, int(bbox[2] * self.scale) + 2)
            y2 = min(small_h, int(bbox[3] * self.scale) + 2)
            mask[y1:y2, x1:x2] = 0

        pts_prev = cv2.goodFeaturesToTrack(
            self.prev_gray,
            maxCorners=150,
            qualityLevel=0.01,
            minDistance=12,
            mask=mask,
        )
        warp = identity
        if pts_prev is not None and len(pts_prev) >= 8:
            pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, pts_prev, None)
            if pts_curr is not None and status is not None:
                valid = status.ravel() == 1
                good_prev = pts_prev[valid]
                good_curr = pts_curr[valid]
                if len(good_prev) >= 6:
                    m, _ = cv2.estimateAffinePartial2D(
                        good_prev, good_curr, method=cv2.RANSAC, ransacReprojThreshold=3.0
                    )
                    if m is not None:
                        warp = m.astype(np.float32)
                        # Scale translation back to full resolution
                        warp[0, 2] /= self.scale
                        warp[1, 2] /= self.scale

        self.prev_gray = gray
        return warp

    @staticmethod
    def _foot_point(bbox: list[float]) -> tuple[float, float]:
        return (bbox[0] + bbox[2]) * 0.5, float(bbox[3])

    @staticmethod
    def _min_foot_ball_dist(player_bbox: list[float], ball_center: tuple[float, float]) -> float:
        bx, by = ball_center
        x1, _, x2, y2 = player_bbox
        cx = (x1 + x2) * 0.5
        d_left = math.hypot(x1 - bx, y2 - by)
        d_right = math.hypot(x2 - bx, y2 - by)
        d_center = math.hypot(cx - bx, y2 - by)
        return min(d_left, d_right, d_center)

    def update(self, frame: np.ndarray, frame_tracks: dict) -> dict:
        """
        Update distance and ball touch stats for one frame.

        Returns a JSON-serializable summary dict.
        """
        self.frame_idx += 1
        players = frame_tracks.get("player", {})
        balls = frame_tracks.get("ball", {})

        player_bboxes = [p["bbox"] for p in players.values()]
        warp = self._estimate_camera_warp(frame, player_bboxes)

        # 1. Update distance covered for each tracked player
        for pid, pdata in players.items():
            bbox = pdata["bbox"]
            foot_x, foot_y = self._foot_point(bbox)
            bbox_h = max(float(bbox[3] - bbox[1]), 10.0)

            if pid not in self.distance_m:
                self.distance_m[pid] = 0.0
                self.touches[pid] = 0
                self.smooth_height[pid] = bbox_h
            else:
                # Exponential smoothing of bbox height for stable px->m scale
                self.smooth_height[pid] = 0.85 * self.smooth_height[pid] + 0.15 * bbox_h

            if pid in self.prev_foot and (self.frame_idx - self.prev_seen_frame[pid]) <= 3:
                px, py = self.prev_foot[pid]
                # Warp previous foot into current frame coordinates to cancel camera pan
                wx = warp[0, 0] * px + warp[0, 1] * py + warp[0, 2]
                wy = warp[1, 0] * px + warp[1, 1] * py + warp[1, 2]

                delta_px = math.hypot(foot_x - wx, foot_y - wy)
                meters_per_px = self.avg_player_height_m / self.smooth_height[pid]
                frame_gap = max(1, self.frame_idx - self.prev_seen_frame[pid])
                step_m = delta_px * meters_per_px

                if self.min_step_m <= step_m <= self.max_step_m * frame_gap:
                    self.distance_m[pid] += step_m

            self.prev_foot[pid] = (foot_x, foot_y)
            self.prev_seen_frame[pid] = self.frame_idx

        # 2. Update ball touch count
        ball_holder: int | None = None
        if balls and players:
            ball_bbox = next(iter(balls.values()))["bbox"]
            ball_center = ((ball_bbox[0] + ball_bbox[2]) * 0.5, (ball_bbox[1] + ball_bbox[3]) * 0.5)

            closest_pid = None
            closest_dist = float("inf")
            for pid, pdata in players.items():
                bbox = pdata["bbox"]
                bbox_h = max(float(bbox[3] - bbox[1]), 20.0)
                touch_radius = max(35.0, 0.75 * bbox_h)
                dist = self._min_foot_ball_dist(bbox, ball_center)
                if dist <= touch_radius and dist < closest_dist:
                    closest_dist = dist
                    closest_pid = pid

            if closest_pid is not None:
                self.frames_without_ball_contact = 0
                if closest_pid == self.candidate_player:
                    self.candidate_streak += 1
                else:
                    self.candidate_player = closest_pid
                    self.candidate_streak = 1

                if self.candidate_streak >= self.min_confirm_frames:
                    ball_holder = closest_pid
                    last_f = self.last_touch_frame.get(closest_pid, -9999)
                    if self.active_touch_player != closest_pid:
                        # Different player touched the ball (or first touch after ball was free)
                        if (self.frame_idx - last_f) >= self.same_player_touch_cooldown_frames or self.active_touch_player is not None:
                            self.touches[closest_pid] = self.touches.get(closest_pid, 0) + 1
                            self.last_touch_frame[closest_pid] = self.frame_idx
                        self.active_touch_player = closest_pid
                    else:
                        # Same player continuously near ball — keep updating last contact frame
                        self.last_touch_frame[closest_pid] = self.frame_idx
            else:
                self.candidate_player = None
                self.candidate_streak = 0
                self.frames_without_ball_contact += 1
                if self.frames_without_ball_contact >= self.same_player_touch_cooldown_frames:
                    self.active_touch_player = None
        else:
            self.candidate_player = None
            self.candidate_streak = 0
            self.frames_without_ball_contact += 1
            if self.frames_without_ball_contact >= self.same_player_touch_cooldown_frames:
                self.active_touch_player = None

        return self.get_summary(active_holder=ball_holder)

    def get_summary(self, active_holder: int | None = None) -> dict:
        player_rows = []
        for pid in self.distance_m:
            player_rows.append({
                "id": int(pid),
                "distance_m": round(self.distance_m[pid], 1),
                "touches": int(self.touches.get(pid, 0)),
                "has_ball": (pid == active_holder),
            })
        player_rows.sort(key=lambda r: (-r["touches"], -r["distance_m"], r["id"]))

        return {
            "total_touches": sum(self.touches.values()),
            "total_distance_m": round(sum(self.distance_m.values()), 1),
            "ball_holder": int(active_holder) if active_holder is not None else None,
            "player_stats": player_rows,
        }
