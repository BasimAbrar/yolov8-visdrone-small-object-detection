import cv2, time
from ultralytics import YOLO

SOURCE = 0            # 0 = laptop webcam. Or use a file path like "aerial.mp4"
model = YOLO("best.pt")
cap = cv2.VideoCapture(SOURCE, cv2.CAP_DSHOW) if isinstance(SOURCE, int) else cv2.VideoCapture(SOURCE)
if not cap.isOpened():
    raise SystemExit("Could not open the camera/video. Close other apps using the camera and try again.")

frames, t0, prev, fps = [], time.time(), time.time(), 0.0
while time.time() - t0 < 20:                     # records 20 s of live detection
    ok, frame = cap.read()
    if not ok: break
    r = model(frame, imgsz=640, conf=0.3, verbose=False)[0]
    vis = r.plot(line_width=2)                   # boxes + class labels + confidence
    now = time.time(); inst = 1 / (now - prev); prev = now
    fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
    cv2.putText(vis, f"FPS: {fps:.1f}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    frames.append(vis)
    cv2.imshow("YOLOv8n fine-tuned - VisDrone", vis)
    if cv2.waitKey(1) & 0xFF == ord("q"): break
cap.release(); cv2.destroyAllWindows()

h, w = frames[0].shape[:2]
real_fps = len(frames) / (time.time() - t0)      # so playback speed matches real time
out = cv2.VideoWriter("demo_video.mp4", cv2.VideoWriter_fourcc(*"mp4v"), real_fps, (w, h))
for f in frames: out.write(f)
out.release(); print("saved demo_video.mp4", len(frames), "frames", round(real_fps, 1), "fps")