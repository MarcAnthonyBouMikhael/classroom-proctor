# Classroom Proctor

Classroom Proctor is a locally run computer vision prototype built for **EECE 490** at the American University of Beirut. It tracks head turns, gaze shifts, arm reaches, and sideways leans in classroom video. The app associates observations with numbered seats and saves timestamped replay clips so a reviewer can inspect flagged movements in context.

## Run locally

Download or clone the repository and open the [Classroom_Proctor](Classroom_Proctor/) folder. Keep the model files, Python code, and web interface together.

### Windows

1. Install 64-bit Python 3.12.
2. Double-click [START_WINDOWS.bat](Classroom_Proctor/START_WINDOWS.bat). The first run creates a virtual environment and installs the dependencies.
3. Open [http://127.0.0.1:8765](http://127.0.0.1:8765) in Chrome or Edge if it does not open automatically. Keep the terminal open while using the app.

### Linux and macOS

With Python 3.12 available as `python3.12`, run the following from the application folder on Linux x86-64 or Apple Silicon running macOS 14 or later.

```sh
sh start.sh
```

## Try it

1. Select **Find cameras** to choose a live camera, or **Open recording** to load a local MP4 or WebM. The camera picker also supports browser-visible virtual cameras such as DroidCam.
2. Select **Scan faces** to number the visible seats. Capture a forward gaze reference to enable calibrated head and gaze cues.
3. Select **Start monitoring**. Open a flag in the review panel to see the seat, timestamp, observed movement, and available replay. You can record a review decision and export the flag list as CSV.

## How it works

[YuNet and the bundled landmark models](Classroom_Proctor/models/) detect faces and estimate facial and body landmarks. The [tracking and analysis code](Classroom_Proctor/proctor/) links observations across frames so that a moving face can stay associated with its original seat. Movement rules use those tracks to generate flags. A FastAPI backend serves the [browser interface](Classroom_Proctor/web/) and stores reviews and replay clips locally.

Tracking quality depends on camera placement, lighting, and whether faces and arms stay visible. Flags describe observed movements for human review.
