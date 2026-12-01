# Face Vision

**Real-time object detection and face recognition, on a laptop.**

It finds people, cars and 80 kinds of everyday objects with their distance and direction, names the faces it knows, and learns a new person in about a minute. I trained the face models on my own labelled photos, and everything runs on-device.

<p align="center">
  <img src="docs/images/objects-group.jpg" width="45%" alt="Seven people detected in a group photo, each with distance and direction">
  &nbsp;
  <img src="docs/images/objects-street.jpg" width="45%" alt="Two cars and two pedestrians detected on a street">
</p>
<p align="center"><sub>7 people at 4.4–5.2 m &nbsp;·&nbsp; 2 cars and 2 people, up to 24 m away</sub></p>

**Object detection** · **Face recognition** · YOLOv8 · PyTorch · OpenCV · Flask API · Docker · Web app (PWA)

## At a glance

| **80** | **10 fps** | **0.994** | **100%** | **~1 min** |
|:-:|:-:|:-:|:-:|:-:|
| object types it can find, people and cars included | live at 1920×1080 on a MacBook Air (M2) | face detection mAP@50 on held-out photos | face recognition accuracy on 238 held-out photos | to register a new person |

| What it does | |
|---|---|
| **Sees people, cars and more** | 80 everyday object types from a YOLOv8 model, each with a confidence score. Anything under 70% sure is hidden, so false alarms stay off screen. |
| **Finds and names faces** | A face detector I fine-tuned on 1,031 hand-labelled photos, and a CNN I built from scratch that names the people it knows. Strangers show as *Unknown*. |
| **Distance and direction** | Metres from the camera and left / centre / right for every object and face, from one ordinary webcam or photo. |
| **Adds people live** | One click takes 120 photos in about a minute. The model retrains in the background and the name appears without a restart. |

<p align="center"><img src="docs/images/objects-cars.jpg" width="80%" alt="Five parked cars detected, each with distance and direction"></p>
<p align="center"><sub>5 parked cars, 3.7 m to 16 m away</sub></p>

## Object detection

People, cars and everyday objects, with distance and direction.

<p align="center">
  <img src="docs/images/objects-people.jpg" width="40%" alt="Two people detected at 1.1 m and 1.4 m">
  &nbsp;
  <img src="docs/images/objects-motorcycles.jpg" width="40%" alt="Two motorcycles detected at 1.9 m and 5.2 m">
</p>
<p align="center"><sub>Two people, 1.1 m and 1.4 m from the camera &nbsp;·&nbsp; Motorcycles 1.9 m and 5.2 m away, one left, one centre</sub></p>

* **80 object types** from the COCO dataset (people, cars, motorcycles, bags, phones, chairs and more), each with a confidence score.
* **Fewer false alarms:** anything under 70% sure is hidden, so a desk fan is never labelled a tennis racket.
* **Distance in metres** from one camera, using the pinhole-camera model: typical real size × focal length ÷ size in pixels. Someone only partly in view is measured by shoulder width.
* **Direction** for every box: left, centre or right.
* **Live, photos and video:** video reports list each object with when it was first and last seen and how close it came.
* **Fast:** a 12-megapixel phone photo is analysed in under half a second on a MacBook Air.

## Face recognition: register a new person in about a minute, with no restart

<p align="center">
  <img src="docs/images/register-capturing.jpg" width="49%" alt="Taking photos of a new person on the live feed">
  <img src="docs/images/register-name.jpg" width="49%" alt="Naming the new person after 120 photos">
</p>
<p align="center"><sub>Taking photos: the face being registered is outlined in amber, with a progress bar &nbsp;·&nbsp; All 120 photos are shown for a quick check before they are named and saved</sub></p>

1. **Click "Register new person?"** Nothing is photographed before this click.
2. **120 photos in about a minute.** One every half second. Blurry or tiny faces are skipped, and every photo is checked against the others so a passer-by can't slip in.
3. **Type the name.** A new name, or an existing one to add more photos to that person.
4. **Retrains in the background.** Warm-starts from the current model (about 3½ minutes on the Apple GPU), then swaps in live.

## How it works

One model for objects, two in a row for faces. The green steps are models I trained.

```mermaid
flowchart LR
    F["Frame<br/>webcam, photo or video"] --> OD["Object detector<br/>YOLOv8n, pre-trained on COCO"]
    OD --> CF["Confidence filter<br/>under 70% dropped"]
    CF --> DD["Distance and direction<br/>pinhole camera, left / centre / right"]
    F --> FD["Face detector<br/>YOLOv8n, fine-tuned by me"]
    FD --> FC["Face crops<br/>112×112"]
    FC --> RC["Recognizer CNN<br/>from scratch, 128-number embedding"]
    RC --> CM["Cosine match<br/>+ learned threshold, else Unknown"]
    CM --> TR["Tracker<br/>majority-vote name"]
    DD --> OUT["Live web app · REST API · reports · desktop window"]
    TR --> OUT
    classDef mine stroke:#00d992,stroke-width:3px
    class FD,RC mine
```

The camera thread, web requests and background training share the models safely behind a lock.

## The models

Trained on my own data, measured on photos they never saw.

### Face detector

YOLOv8n fine-tuned from COCO weights on 1,031 photos I labelled by hand (825 for training, 206 held out), 50 epochs on the Apple GPU.

| Precision | Recall | mAP@50 | mAP@50-95 |
|:-:|:-:|:-:|:-:|
| 0.995 | 0.994 | **0.994** | 0.869 |

<img src="docs/images/chart-detector.png" width="720" alt="Face detector mAP rising over 50 epochs">

### Face recognizer, my own CNN

1.2 million weights, starting from random numbers. Four conv blocks, then a 128-number embedding and a cosine classifier with a CosFace margin, so strangers land far from everyone and read as *Unknown*.

| Validation accuracy, from random weights | Epochs to reach 100% | Parameters |
|:-:|:-:|:-:|
| 22% → **100%** | 31 | 1.2 M |

<img src="docs/images/chart-recognizer.png" width="720" alt="Face recognizer accuracy over 69 epochs">

Training accuracy stays lower on purpose: training photos are randomly cropped, flipped, rotated and recoloured.

## Upload and REST API

Drop in a photo or video, or call the REST API. The Upload page and Postman use the same endpoint. You get the file back with boxes drawn on it, a plain-text report and a CSV.

<p align="center"><img src="docs/images/upload-street.jpg" width="85%" alt="Upload result for a street photo: 4 objects with distance and direction, and the text report"></p>

```bash
# a photo → JSON
curl -F file=@photo.jpg http://localhost:8000/api/detect

# a video → annotated video
curl -F file=@clip.mp4 -o result.mp4 "http://localhost:8000/api/detect?return=video"
```

Returns `json`, `image`, `video`, `report` (.txt) or `csv`.

* Reads **JPG, PNG, HEIC** (iPhone photos), **MP4 and MOV**.
* Video reports list each person and object with **first and last seen** time and closest distance.
* Endpoints to **add, rename, merge and delete** people and to trigger retraining.

## Engineering

Built like a product, not a notebook.

| | |
|---|---|
| **Installable web app** | A sidebar app with Live and Upload pages that installs to the Dock (PWA), with an offline page when the server is off. |
| **Retrains while it runs** | A background trainer warm-starts from the current model, then swaps the new one in. The camera never stops. |
| **Private by design** | Runs fully on-device. Face photos and trained models are kept out of git and out of the Docker image. |
| **Dockerised** | One command, `docker compose up`: a CPU PyTorch image for the upload API, with data mounted as volumes. |
| **60 automated tests** | pytest coverage for the API, the live feed, registration, recognition, distances and the drawing code. |
| **Runs on any hardware** | Picks the Apple GPU (MPS), an NVIDIA GPU (CUDA) or the CPU automatically. |
| **Careful photo capture** | Skips blurry and tiny faces, and compares face embeddings so every photo is the same person. |
| **Tuned for real use** | Confidence cut-offs, face tracking and a learned similarity threshold, all adjustable with settings. |

## Work with me

Need computer vision in your product? I build models, APIs and apps like this one end to end: data, training, testing and deployment.

1. Object detection models trained on your own images
2. Face recognition and people counting on live cameras
3. REST APIs that turn photos and video into data, reports and CSVs
4. Web apps and dashboards around your models
5. Dockerised, tested and ready to deploy

---

# Run it yourself

The rest of this README is the hands-on guide: set it up, collect and label your own photos, train both face models, then run it.

**Quick start** (once the models are trained): double-click `Face Vision.command`, or run `python app.py` and open http://127.0.0.1:8000, then click **Start camera**. The sidebar switches between the **Live feed** and **Upload** pages.

## What is trained by you, and what is pre-trained

| Part | Model | Trained by you? |
|---|---|---|
| Face **detection** (where is a face?) | YOLOv8n, `models/face_detector.pt` | **Yes.** It learns from the boxes you draw with `label_faces.py`. By default it starts from **random weights** (from scratch). `--pretrained` fine-tunes from COCO weights instead (see Step 3). |
| Face **recognition** (who is it?) | Custom CNN written layer by layer in [vision/recognizer_model.py](vision/recognizer_model.py), `models/face_recognizer.pt` | **Yes, fully from scratch.** It has about 1.2 million weights, trained with epochs, loss and accuracy on your face crops. |
| Everyday **objects** (car, cup, chair...) | YOLOv8n COCO, `models/yolov8n.pt` | No. It is pre-trained by Ultralytics, the same as in the internship project. |
| Distance, direction | Pinhole-camera maths | Not machine learning. |

### The recognizer CNN

```
face crop 3x112x112
 ConvBlock   3 -> 32    (Conv3x3-BN-ReLU, Conv3x3-BN-ReLU, MaxPool)   112 -> 56
 ConvBlock  32 -> 64                                                  56 -> 28
 ConvBlock  64 -> 128   + Dropout                                     28 -> 14
 ConvBlock 128 -> 256   + Dropout                                     14 -> 7
 Global average pool -> Dropout -> Linear 256->128 -> BatchNorm   = 128-number face embedding
 Cosine classifier with margin (CosFace-style)                     = one score per person
```

Training uses data augmentation (random crop, flip, colour jitter, rotation, grayscale, random erasing), AdamW, a cosine learning-rate schedule, label smoothing, class weighting and early stopping.

After training, each person's **centroid** is computed. This is the average embedding of their training photos. A face is given a name only if:

1. the classifier's probability is at least 0.75, **and**
2. its embedding is close enough to that person's centroid.

The "close enough" threshold is learned from the validation photos. Anything else is **Unknown**.

## Project layout

```
capture_faces.py      Step 1  take photos with the webcam            -> data/raw/<name>/
label_faces.py        Step 2  draw face boxes (your labelling tool)  -> datasets/faces/ + data/known_faces/<name>/
train_detector.py     Step 3  train the YOLO face detector           -> models/face_detector.pt
train_recognizer.py   Step 4  train the recognition CNN              -> models/face_recognizer.pt
app.py                Step 5  the web app (http://127.0.0.1:8000): Live feed page + Upload page, and the API
Face Vision.command   Step 5  double-click: starts app.py and opens the installed app
run_live.py           Step 5  the same live feed in a desktop window (N = register new person); --api adds the web app
manage_people.py      rename / delete people, enrol unknown groups, retrain
calibrate_camera.py   optional: measure your webcam for better distances
config.py             every setting (each can be overridden with FV_<NAME> environment variables)
vision/               the code: models, training, detectors, enrolment, pipeline, drawing
static/, templates/   the web app's page, icons, offline page and service worker
tests/                pytest tests
```

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

On a Mac, the first time a script opens the webcam, allow camera access for your Terminal app in **System Settings > Privacy & Security > Camera**.

## Step 1: collect photos

```bash
python capture_faces.py --name Pelumi
```

Press **A** to take photos automatically, about 2 per second. Turn your head, move closer and further away, and change the lighting. Variety matters more than quantity. 150 to 300 photos per person is a good start.

To use photos you already have, import them instead:

```bash
python capture_faces.py --name Pelumi --from-folder ~/Pictures/me
```

You need **at least 2 people** for the recognizer, because it has to learn what makes faces different. If you only have yourself, put photos of other people in `data/other_faces/`. They are trained as an "other" class that always counts as Unknown. That also makes it better at rejecting strangers.

## Step 2: label the faces

```bash
python label_faces.py
```

Drag a box around each face, then press **ENTER** to save and move on.

* **U** undoes the last box.
* **B** marks a photo with no face (a "background" example).
* **Q** quits. Your progress is saved, and running the tool again continues where you stopped.

Each saved photo produces:

* the photo plus a YOLO label file in `datasets/faces/`. Every 5th photo goes to validation.
* a crop of the **first** box in `data/known_faces/<name>/`. These crops are the recognizer's training data, so if a photo has several people, box the named person first.

Once a first detector exists, `python label_faces.py --assist` draws boxes for you, and you only fix them.

## Step 3: train the face detector

```bash
python train_detector.py --epochs 100            # from scratch, random weights
python train_detector.py --epochs 50 --pretrained  # fine-tune from COCO weights
```

* **From scratch** is fully your model, but it needs more photos (300+) and more epochs (100 to 300).
* **`--pretrained`** reuses general visual features, so it works with far fewer photos. It is still trained on your labels.

Either way, Ultralytics saves the training curves, the precision-recall curves and a confusion matrix in `runs/face_detector/<date>/`.

## Step 4: train the face recognizer

```bash
python train_recognizer.py --epochs 40
```

It prints the loss and accuracy for every epoch. It saves `models/face_recognizer.pt`, plus `curves.png`, `confusion_matrix.png` and `history.json` in `runs/face_recognizer/<date>/`.

Later retrains start from the previous model's weights (a "warm start"), so they are quick. Use `--fresh` to start from random weights.

## Step 5: run it live (the main mode)

Double-click **`Face Vision.command`** in the project folder. It starts the server in a Terminal window and opens the app. (Or run `python app.py` and open **http://127.0.0.1:8000**.) Keep the Terminal window open while you use the app; close it to stop.

The **sidebar** switches between two pages (on a phone it becomes two tabs at the top):

**01 Live feed**: click **Start camera**.

* the webcam with boxes drawn on every frame:
  * objects: blue box, label, confidence, distance and direction;
  * faces: a green box and the name for known people, a red box and "Unknown" for strangers, with distance and direction. A face nobody recognises is only shown when the detector is at least 60% sure it is a face (`FV_UNKNOWN_FACE_CONF`), so posters, mannequins and blurry shapes don't pop up as "Unknown";
* next to it, what's **in view** right now (faces and objects), frames per second, the known people, and retraining progress;
* **Faces / Objects** switches to turn either detection off;
* a **camera** picker (0 is usually the Mac's built-in camera; an iPhone used as a Continuity Camera is often 1).

**Register new person?** Nothing is photographed until you click this button. Then:

1. the biggest unknown face in view gets an amber box, and a photo is taken every half second: 120 photos in about a minute. They should slowly turn their head left, right, up and down, and move a little closer and further away. Blurry or too-small shots are skipped, so it can take a bit longer;
2. only the same person is photographed: if they leave and someone else steps in, capture waits for them to come back;
3. a window shows the 120 photos and asks **"What's the name of the new person?"**;
4. **Save and train**: the photos go to `data/known_faces/<name>/` and the recognizer retrains in the background (about 1 to 3 minutes; the live feed keeps running);
5. when it finishes, the new model is loaded and the name appears on the live feed. No restart.

Typing the name of someone already known (for example `Pelumi`) **adds** the photos to that person. Use it when the model doesn't recognise someone in new lighting or a new place. **Retake** starts over, **Discard** throws the photos away.

**02 Upload**: upload a photo or video, see it annotated with a report, and download the annotated file, the `.txt` report and the CSV. See Step 6.

The camera keeps running while you're on the Upload page (the video just isn't sent to the browser). If someone's photos are taken while you're there, a message tells you to go back to Live feed to name them.

### Install it as an app

The web app can be installed so it opens in its own window, with an icon in the Dock and Launchpad, like any other app:

* **Chrome:** open http://127.0.0.1:8000, then click **Install app** at the bottom of the sidebar (or the install icon at the right of the address bar).
* **Safari** (macOS 14 Sonoma or newer): open http://127.0.0.1:8000, then **File > Add to Dock**.

After that, `Face Vision.command` opens the installed app instead of a browser tab. The app is a window onto the server on your computer, so the server must be running: if you open the app without it, a page tells you how to start it and reloads by itself as soon as the server is up.

### The desktop window instead

```bash
python run_live.py
```

The same live feed in an OpenCV window. Click the window, then: **N** registers a new person (type the name in the Terminal when the photos are taken), **R** retrains now, **P** pauses, **Q** quits.

`python run_live.py --api` shows the window **and** serves the web page, sharing one camera and the same models. Don't also run `python app.py`: only one program can use the camera.

More options:

```bash
python run_live.py --camera 1                 # another camera (0 is usually the built-in one)
python run_live.py --every 2                  # analyse every 2nd frame if it feels slow
python run_live.py --save outputs/session.mp4 --report outputs/session.txt   # record the session + text report and CSV
python run_live.py --source video.mp4         # a video file instead of the webcam
```

Distances assume a camera field of view of 60°. For accurate face distances on your webcam, run `python calibrate_camera.py --distance 1.0` once.

### Managing people

* **Rename someone:** `python manage_people.py rename Person_1 Ada`. The model is updated too, with no retraining.
* **Merge a duplicate:** `python manage_people.py merge Person_2 Ada`, if the same person was saved under two names.
* **Delete someone:** `python manage_people.py delete Ada`, then retrain.

The **detector does not need retraining** for new people. It finds faces in general, and only the recognizer learns *who* they are.

**Automatic capture (off by default).** The older behaviour, where every unknown face is saved and becomes `Person_N` after 120 photos (`FV_ENROLL_MIN_IMAGES`), still exists for uploads: send `auto_enroll=true` to `/api/detect`, or set `FV_AUTO_ENROLL=true`. Those faces wait in `data/unknown/` (`python manage_people.py list`).

## Step 6: the API

Start the server on its own:

```bash
python app.py
```

Then open **http://127.0.0.1:8000** and click **Upload** in the sidebar: drop a photo or video, click **Run detection**, and see the annotated result, the report and the detection table, with download buttons.

* By default only this computer can reach it. `FV_HOST=0.0.0.0 python app.py` lets your phone or other devices on the same Wi-Fi use it. `FV_PORT=9000` changes the port. The default is 8000, not 5000, because on Macs the AirPlay Receiver already uses port 5000.
* On a Mac, use `python app.py`, not gunicorn. Gunicorn creates its workers with `fork()`, and Apple's GPU (Metal) crashes in forked processes. Docker runs Linux, so gunicorn is fine there.

### Using Postman

1. Start the server: `python app.py`, `python run_live.py --api`, or `docker compose up`.
2. In Postman, click **New > HTTP**. Set the method to **POST** and the URL to `http://127.0.0.1:8000/api/detect`.
3. Go to **Body > form-data**. In the key column type `file`, change its type from Text to **File** (the dropdown in the key cell), then click **Select Files** and choose a photo or video. Press **Send**.
4. The JSON lists every object and face. It also has links you can click to open the results:
   * `annotated_image_url` or `annotated_video_url`
   * `report_url` (the text report)
   * `csv_url`
5. To get the file itself instead of JSON, add `?return=image` (photos), `?return=video` (videos) or `?return=report` to the URL. For a video, choose **Send and Download** to save it.

Save the request (Ctrl/Cmd+S) so next time you only pick a new file and press Send.

### Using curl

Photo, JSON result:

```bash
curl -F file=@photo.jpg http://localhost:8000/api/detect
```

Photo, annotated image back:

```bash
curl -F file=@photo.jpg "http://localhost:8000/api/detect?return=image" -o result.jpg
```

Video, annotated video back:

```bash
curl -F file=@clip.mp4 "http://localhost:8000/api/detect?return=video" -o result.mp4
```

Video, text report back:

```bash
curl -F file=@clip.mp4 "http://localhost:8000/api/detect?return=report"
```

### What a video report looks like

```
FACE VISION - DETECTION REPORT
================================================================
Source:   street.mp4
Video:    1280 x 720, 25.0 fps, 12.4 s (310 frames, 310 analysed)

OBJECTS (by type)
  car            in  120 frames   00:00.0-00:09.8   up to 3 at once   closest 4.2 m
  person         in   95 frames   00:01.2-00:12.0   up to 2 at once   closest 2.1 m

FACES
  Pelumi         in   88 frames   00:02.0-00:11.5   closest 0.8 m

TIMELINE (one line per second)
  00:00.0  objects: car (17.0 m, center), person (6.5 m, center) | faces: Pelumi (0.8 m, right)
  ...
```

The CSV has one row per detection per analysed frame, with these columns: frame, time, object/face, label, confidence, distance, direction, box.

### All endpoints

| Method & path | What it does |
|---|---|
| `POST /api/detect` | Form-data field `file` (or `image` / `video`) holding a **photo or a video**. Optional fields:<br>• `faces`, `objects` (true/false); `auto_enroll` (default false: save unknown faces)<br>• for videos: `every` (analyse every Nth frame) and `max_seconds`<br>• `return`: `json` (default), `image`, `video`, `report` or `csv`<br>The JSON includes links to the annotated file, the text report and the CSV. |
| `GET /api/status` | Which models are loaded, known people, unknown groups, retraining progress. |
| `POST /api/live/start` | Starts the live feed. JSON `{"camera": 0}`, or `{"source": "clip.mp4"}` for a video file or stream URL. |
| `POST /api/live/stop` | Stops the live feed and releases the camera. |
| `GET /live/stream` | The annotated live feed as an MJPEG stream (use it as `<img src>`). |
| `GET /api/live` | What's in view right now, FPS, registration state, retraining progress, known people. |
| `POST /api/live/options` | JSON `{"faces": true, "objects": false}`. |
| `POST /api/live/register` | Starts photographing the unknown face in view. |
| `GET /api/live/register/preview/<n>` | Photo number `n` of the current registration. |
| `POST /api/live/register/name` | JSON `{"name": "Ada"}`: saves the photos and retrains in the background. |
| `POST /api/live/register/cancel` | Throws the photos away. |
| `GET /api/people` | Known people and their photo counts. |
| `POST /api/people` | Enrol someone from photos: fields `name` and `images` (several files). Add `cropped=true` if the images are already face crops. |
| `POST /api/people/<name>/rename` | JSON `{"new_name": "Ada"}`. |
| `POST /api/people/<name>/merge` | JSON `{"into": "Ada"}`: the same person was enrolled twice. Moves the photos and retrains. |
| `DELETE /api/people/<name>` | Deletes the person and retrains. |
| `GET /api/unknown` | Pending unknown-face groups. |
| `GET /api/unknown/<id>/image` | A sample photo from a group. |
| `POST /api/unknown/<id>/enroll` | JSON `{"name": "Ada"}` (optional name). |
| `DELETE /api/unknown/<id>` | Discards a group. |
| `POST /api/retrain` | Retrains now (optional JSON `{"epochs": 40}`). |
| `POST /api/reload` | Reloads the models from disk, for example after `train_detector.py`. |
| `GET /health` | Health check. |
| `GET /manifest.webmanifest`, `GET /sw.js` | What makes the web app installable (app name, icons, offline page). |

Example `faces` item:

```json
{"name": "Pelumi", "known": true, "probability": 0.998, "similarity": 0.982,
 "box": [412, 120, 590, 318], "distance_m": 0.71, "direction": "center", "detector_confidence": 0.91}
```

## Docker

Start it (the first build downloads PyTorch and takes a few minutes; later starts take seconds):

```bash
docker compose up --build -d
```

Then open http://localhost:8000. Stop `python app.py` first if it is running, because both use port 8000.

| Command | What it does |
|---|---|
| `docker compose logs -f` | follow the server's output (Ctrl+C stops following, not the server) |
| `docker compose down` | stop it |
| `docker compose up -d` | start it again (no rebuild) |
| `docker compose up --build -d` | rebuild after you change the code |

`data/`, `models/`, `outputs/` and `runs/` are shared with the container, so trained models and registered people are kept when the container stops. Your photos are never copied into the image.

You can train inside the container too:

```bash
docker compose run --rm api python train_recognizer.py
```

Docker is for **uploads** (the Upload page, Postman, curl). Docker on a Mac can't reach the webcam, so **Start camera** says so there: run `python app.py` on the Mac itself for the live feed. The other webcam scripts (`capture_faces.py`, `label_faces.py`) also run on your computer, not in Docker.

## Settings

Every value in [config.py](config.py) can be set with an environment variable, for example:

| Variable | Default | Meaning |
|---|---|---|
| `FV_DEVICE` | `auto` | `cpu`, `mps` (Apple GPU) or `cuda` |
| `FV_ENROLL_MIN_IMAGES` | `120` | Photos taken when you register a new person (about a minute) |
| `FV_UNKNOWN_SAVE_INTERVAL` | `0.5` | Seconds between those photos |
| `FV_REGISTER_SAME_PERSON_SIM` / `FV_REGISTER_SAME_TRACK_SIM` | `0.75` / `0.3` | Registering: how alike a face must be to the photos taken so far, after the face was lost / while it is being followed |
| `FV_AUTO_ENROLL` | `false` | Uploads: save unknown faces on their own (the live feed only registers people when you click the button) |
| `FV_MIN_PROB` | `0.75` | Minimum classifier probability for a name |
| `FV_MIN_SIM` | `0` | Fixed similarity threshold (0 means use the one learned in training) |
| `FV_FACE_CONF` / `FV_OBJECT_CONF` | `0.5` / `0.7` | Detection confidence thresholds: boxes below them are not shown |
| `FV_UNKNOWN_FACE_CONF` | `0.6` | An **Unknown** face is only shown when the face detector is at least this sure it's a face (recognised people still show from `FV_FACE_CONF`) |
| `FV_MIRROR_CAMERA` | `true` | Show the webcam like a mirror: move left and you move left on screen (`false` = as the camera sees it; `run_live.py --no-mirror` does the same) |
| `FV_CAMERA_HFOV_DEG` | `60` | Webcam field of view, used for distances |
| `FV_AUTO_RETRAIN_EPOCHS` | `30` | Epochs for automatic retraining |
| `FV_HOST` / `FV_PORT` | `127.0.0.1` / `8000` | Where `python app.py` listens |
| `FV_MAX_UPLOAD_MB` | `300` | Largest photo or video you can upload |
| `FV_MAX_VIDEO_SECONDS` | `300` | Analyse at most this much of each video (0 = all of it) |

## Tips and honest limitations

* **Variety beats quantity.** 60 photos taken in one minute are almost identical. The model then knows you only in that exact light and pose, and calls you Unknown elsewhere. Capture several sessions: different days, rooms, lighting, angles and distances.
* **More people means better "Unknown" detection.** With only 2 people, the CNN mostly learns "A vs B". Adding people, or adding `data/other_faces/`, teaches it what makes faces differ in general.
* **Distance is an estimate.** It assumes typical real-world sizes (a face is about 15 cm wide, a person about 1.7 m tall). When only part of a person is in view (head and shoulders, or waist up), their shoulder width (about 50 cm) is used instead of their height, so a close-up person isn't reported metres away. For better face distances, run `python calibrate_camera.py --distance 1.0` once.
* **Check the photos before you name someone.** The registration window shows every photo. Capture only continues with a face that looks like the photos taken so far, but with only 2 known people the model's idea of "looks like" is rough, so a stranger who steps into the exact same spot could still slip in. If any photo shows the wrong person, click **Retake**.
* **Not recognised in new lighting?** Register yourself again under your own name: the new photos are added to you and the model learns your face in those conditions.
  * After every training run, people whose average embeddings are very alike are flagged as possible duplicates (in `manage_people.py list` and `/api/status`). Fix one with `python manage_people.py merge Person_3 Pelumi`, then retrain.
* **Face photos are personal data.** `.gitignore` keeps `data/`, `datasets/` and model weights out of git, and `.dockerignore` keeps them out of the Docker image.

## Tests

```bash
pytest
```

The tests use temporary folders, the CPU and synthetic images, so they never touch your data.
