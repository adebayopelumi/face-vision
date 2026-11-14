FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib \
    FV_DEVICE=cpu \
    FV_OBJECT_WEIGHTS=/opt/weights/yolov8n.pt

# OpenCV needs these system libraries
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# CPU-only PyTorch: a much smaller image than the default CUDA build
RUN pip install --index-url https://download.pytorch.org/whl/cpu $(grep -E '^(torch|torchvision)==' requirements.txt) \
 && pip install -r requirements.txt

# Bake the pre-trained COCO object detector into the image
RUN mkdir -p /opt/weights && python -c "from ultralytics import YOLO; YOLO('/opt/weights/yolov8n.pt')"

COPY . .

EXPOSE 8000
# One worker: the models, live feed and background retraining live in one process.
# Threads: each open live stream keeps one busy, so leave room for uploads and the page's polling.
# Long timeout: analysing a video upload can take minutes on a CPU.
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "8", "--timeout", "1800", "app:create_app()"]
