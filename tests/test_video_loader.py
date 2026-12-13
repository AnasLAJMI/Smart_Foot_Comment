
from ai_engine.video_processing.video_loader import VideoLoader

video_path = "test.mp4"

try:
    with VideoLoader(video_path) as video:

        print("Video Information:")
        print(video.get_info())

        for index, timestamp, frame in video.iter_frames():

            if index % 100 == 0:
                print(
                    f"Frame: {index} | "
                    f"Time: {timestamp:.2f}s"
                )

except Exception as e:
    print("Error:", e)
