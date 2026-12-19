AI 375 Computer Vision - Assignment 2
Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned Model
Author: Basim Abrar (BSAI, UMT Lahore)
Repository: https://github.com/BasimAbrar/yolov8-visdrone-small-object-detection

1. DATASET
- VisDrone2019-DET (aerial images; 10 classes: pedestrian, people, bicycle, car, van,
  truck, tricycle, awning-tricycle, bus, motor).
- Source: downloaded and converted automatically by Ultralytics (VisDrone.yaml), which
  fetches the official VisDrone2019-DET zips.
- Splits used (no overlap, full splits, no subsampling for training/evaluation):
    train     : 6,471 images  -> fine-tuning only
    val       :   548 images  -> monitoring training / selecting best.pt
    test-dev  : 1,610 images  -> final evaluation of BOTH models (75,102 objects)
- The test split was never used for training or model selection.
- The 500-image subset used for the detailed analysis (false positives, crowded scenes,
  object size) and the speed benchmark (200 images after 20 warm-up) is a random sample of the test
  split drawn with random.seed(42).

2. PREPROCESSING
- Annotations converted from VisDrone format to YOLO format (class, cx, cy, w, h,
  normalised) by the Ultralytics converter; ignored regions are removed.
- Images resized (letterboxed) to 640x640 at train and test time, identical for both
  models.
- Training augmentation: Ultralytics defaults (mosaic, HSV, flip, scale 0.5, translate
  0.1; mosaic switched off for the last 10 epochs).

3. MODELS
- Baseline: pretrained YOLOv8n (COCO, 80 classes), NOT fine-tuned.
  Because COCO and VisDrone classes differ, the final classification layer was rebuilt
  with 10 outputs copied from the matching COCO outputs:
    pedestrian<-person, bicycle<-bicycle, car<-car, truck<-truck, bus<-bus,
    motor<-motorcycle.
  people, van, tricycle and awning-tricycle have no COCO equivalent and are never predicted
  (AP = 0 by construction). No weights were trained or changed.
- Fine-tuned: YOLOv8n initialised from yolov8n.pt and trained on VisDrone train split.
- Same architecture and same image size (640) for both.

4. TRAINING CONFIGURATION (full list in config/args.yaml)
- epochs 30 (all completed, ~1.03 h on a Tesla T4), batch 16, imgsz 640
- optimizer AdamW, lr0 0.001, lrf 0.01, momentum 0.937, weight decay 0.0005, warmup 3 epochs
- seed 42, deterministic True, AMP on, workers 2, cache RAM, patience 10, close_mosaic 10
- best.pt selected by validation fitness on the val split.

5. EVALUATION
- Metrics: Precision, Recall, mAP@0.5, mAP@0.5:0.95 (Ultralytics val on test split,
  conf 0.001, NMS IoU 0.7, max_det 461, imgsz 640, batch 16), inference time and FPS.
- Timing: single-image predict on 200 test images (20 warm-up), conf 0.25, GPU (T4);
  reported as model-only time and end-to-end (preprocess + inference + postprocess,
  image decoding excluded).
- Detailed analysis (500 test images, conf 0.25, IoU 0.5 class-aware greedy matching):
  precision/recall, false positives per image, crowded vs sparse scenes (top 25% most
  crowded images = crowded), recall by object size.

6. ENVIRONMENT
- Google Colab, Tesla T4 (15 GB), 2 CPUs, 12.7 GB RAM
- Python 3.13.18, PyTorch 2.14.1+cu130, Ultralytics 8.4.248
- Other libraries: numpy, pandas, matplotlib, opencv-python, torchvision
- Demo video: run on a laptop with ultralytics + opencv-python.

7. HOW TO REPRODUCE
1) Open notebook.ipynb in Google Colab, Runtime -> T4 GPU, mount Google Drive.
2) pip install ultralytics
3) Run cells in order: dataset download and baseline evaluation -> training (seed 42) ->
   fine-tuned evaluation, speed benchmark and analysis -> figures and sample images.
   The dataset downloads automatically on first use of data="VisDrone.yaml".
4) Demo: pip install ultralytics opencv-python; place weights/best.pt next to demo.py;
   python demo.py   (SOURCE=0 for webcam, or a video file path; press q to stop).
Note: GPU training is only approximately reproducible; small metric differences may occur.

8. FILES
- notebook.ipynb         full code with all outputs
- demo.py                real-time webcam/video demo script
- weights/best.pt        fine-tuned YOLOv8n weights
- config/args.yaml       training configuration
- results/               comparison_table.csv, detailed_analysis.csv,
                         confidence_comparison.csv, baseline/fine-tuned metrics JSON,
                         figures/ (bar chart, per-class chart, loss curves,
                         sample comparison, confidence histogram), samples/
- demo/demo_video.mp4    15-20 s real-time detection demo
- report.pdf             technical report

9. HEADLINE RESULTS (test-dev, 1,610 images)
                      Baseline (mapped)   Fine-tuned
  Precision                0.117             0.383
  Recall                   0.051             0.279
  mAP@0.5                  0.035             0.253
  mAP@0.5:0.95             0.019             0.141
  FPS (end-to-end, T4)     ~88               ~93 (same architecture, difference is noise)
