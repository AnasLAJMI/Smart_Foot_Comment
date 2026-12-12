
import cv2
from pathlib import Path


class VideoLoader:

    def __init__(self, video_path):
        self.video_path = Path(video_path)
        self.cap = None

    # فتح الفيديو
    def open(self):

        if not self.video_path.is_file():
            raise FileNotFoundError(
                f"Video not found: {self.video_path}"
            )

        self.cap = cv2.VideoCapture(str(self.video_path))

        if not self.cap.isOpened():
            self.release()
            raise ValueError("Cannot open this video")

        return True

    # معلومات الفيديو
    def get_info(self):

        if self.cap is None or not self.cap.isOpened():
            raise RuntimeError("Video is not opened")

        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

        duration = frame_count / fps if fps > 0 else 0

        return {
            "filename": self.video_path.name,
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
            "duration_seconds": round(duration, 2)
        }

    # قراءة إطار واحد
    def read_frame(self):

        if self.cap is None or not self.cap.isOpened():
            raise RuntimeError("Video is not opened")

        success, frame = self.cap.read()

        if not success:
            return None

        return frame

    # قراءة جميع الإطارات بالتتابع
    def iter_frames(self):

        frame_index = 0
        fps = self.cap.get(cv2.CAP_PROP_FPS)

        while True:

            frame = self.read_frame()

            if frame is None:
                break

            timestamp = frame_index / fps if fps > 0 else 0

            yield frame_index, timestamp, frame

            frame_index += 1

    # تحرير الموارد
    def release(self):

        if self.cap is not None:
            self.cap.release()
            self.cap = None

    # إغلاق آمن عند الخروج من with
    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()
