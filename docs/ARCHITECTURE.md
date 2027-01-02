# Architecture

How Sepia's parts fit together, how each frame is processed, and the decisions behind the design.

## Overview

sepiad is a background program that reads the webcam, blurs the background and writes the result to a virtual camera, "Sepia Cam", which apps list like any other webcam. It opens the webcam only while something is watching. A tile in GNOME's Quick Settings and the `sepiactl` command change its settings while it runs.

```mermaid
flowchart LR
    cam[Webcam] --> sepiad
    sepiad --> vcam["Sepia Cam<br>/dev/video10"] --> app[Meet, WhatsApp Web, ...]
    vcam -. an app started or stopped reading .-> sepiad
    clients[Quick Settings tile,<br>sepiactl] <-- settings, state, preview --> sock([sepia.sock]) <--> sepiad
    clients -- on, off --> systemd -- starts, restarts --> sepiad
    sepiad <--> file[(settings.json)]
```

| Part | What it does |
| --- | --- |
| sepiad | Runs the frame loop in its main thread and answers the control socket in others |
| `sepia.sock` | A Unix domain socket in `$XDG_RUNTIME_DIR`, a folder only the user can open. It carries settings, state and preview frames |
| sepiactl | Sends one request to the socket for each command. `on` and `off` go to systemd instead |
| Quick Settings tile | The GNOME extension `sepia@rirzoo`. It uses the same socket as sepiactl, and systemd for on and off |
| systemd user service | Starts sepiad at login if it was last left on, and restarts it after a crash |
| v4l2loopback | The kernel module behind Sepia Cam. It tells sepiad when an app starts or stops reading |

## The frame pipeline

```mermaid
flowchart LR
    a[Capture<br>720p MJPG] --> b[Decode<br>CPU] --> c[Resize<br>CPU] --> d[Model<br>NPU] --> e[Smooth and<br>shape the mask<br>CPU] --> f[Blur and blend<br>CPU] --> g[Sepia Cam]
    b --> f
```

Inference runs on the NPU and the rest on the CPU. Both were chosen by measurement ([Inference on the NPU](#inference-on-the-npu), [Blur and blend on the CPU](#blur-and-blend-on-the-cpu)). `--infer` and `--post` select other devices for benchmarking, or for a machine without a working NPU.

### Per-frame loop (30 times a second)

1. **Capture** a 1280×720 MJPG frame with OpenCV. sepiad asks for the raw JPEG and decodes it to BGR itself with `cv2.imdecode`, so decode time shows up separately from the wait for the next frame.
2. **Preprocess:** resize to the model's input size on the CPU, 256×256 (256×144 for PP-HumanSeg). The colour conversion and scaling run on the inference device ([Pre- and post-processing inside the model](#pre--and-post-processing-inside-the-model)).
3. **Infer.** The device sends back one person mask. Inference runs while the CPU blends and sends, and each frame gets the previous frame's mask ([Staying inside the time budget](#staying-inside-the-time-budget)).
4. **Post-process the mask:** smooth it over time (`--smooth`, default `steady`). Each pixel takes in a share of the new mask in proportion to how much it changed, so the outline holds still while the person does and follows them when they move. Then shape the edge at the chosen level (`--edges`, default `crisp`):
   - `low` feathers the model's mask.
   - `medium` makes its edge twice as steep and feathers it less.
   - `crisp` enlarges the mask to 640×360 first and then makes its edge four times as steep, so the outline stays sharp at full size.
   - `high` moves the edge onto edges in the picture with a fast guided filter. The coefficients come from a 320×180 grey copy of the frame, over 5×5 windows, and are applied to a 640×360 one.
5. **Blur and blend.** The blur is a Gaussian on a 320×180 copy, 21×21 for `standard` and 5×5 for the lighter `portrait` (`--blur`), scaled back up to 720p. Each pixel goes into the blur weighted by 1 − m, so only the background is blurred and the person doesn't bleed into a halo around them, as in Meet. With blur `off`, steps 2 to 5 are skipped and the frame passes through.
6. **Output:** send BGR straight to the virtual camera with `pyvirtualcam` (`fmt=PixelFormat.BGR`, no extra conversion).

The blend is one line of maths per pixel, where m is the mask value: 1 for the person, 0 for the background.

```latex
\text{output} = m \cdot \text{frame} + (1 - m) \cdot \text{blurred}
```

### Staying inside the time budget

At 30 fps each frame has about 33 ms. sepiad times every step under `--bench`. These choices keep it inside that budget:

- **Cheap blur:** blur a 320×180 copy, then upscale it. A small kernel on the small copy looks like a large kernel at full size.
- **Blend without float copies:** `cv2.blendLinear` blends in one call, without a float copy of the frame.
- **One OpenCV thread:** sepiad calls `cv2.setNumThreads(1)`. Splitting each 720p call across all 18 CPU threads cost more than it saved: on battery, one thread used 1.02 W less package power and 54% CPU instead of 129%, with blur and blend at 8.4 ms ([BENCHMARK.md](BENCHMARK.md#async-inference-and-opencv-threads-oct-22-2026)).
- **Mask from the previous frame** (shown in the diagram): the NPU segments frame N while the CPU blends frame N with the mask of frame N−1 and sends it. No frame waits for inference; the mask trails the picture by one frame, on top of the temporal smoothing. On Oct 22, 2026 this cut latency from 66.7 to 51.1 ms mean and from 86.2 to 60.9 ms at the 95th percentile, for 0.2 to 0.4 W more package power ([BENCHMARK.md](BENCHMARK.md#mask-from-the-previous-frame-plugged-in-oct-22-2026)). An earlier trial held each frame back until its own mask arrived, which added about a frame of latency.

```mermaid
sequenceDiagram
    participant Cam as Webcam
    participant CPU
    participant NPU
    participant App as Sepia Cam
    Cam->>CPU: frame N
    NPU-->>CPU: mask of frame N−1, finished in the meantime
    CPU->>NPU: start on frame N
    par
        Note over NPU: segments frame N
    and
        Note over CPU: smooths the mask, blurs and blends frame N
        CPU->>App: frame N
    end
    Cam->>CPU: frame N+1
    NPU-->>CPU: mask of frame N
```

### The webcam

sepiad uses the first webcam that offers MJPG and asks it for 1280×720 at 30 fps. It looks again each time it opens the camera (`find_camera`), so a webcam plugged in later is found too. Infrared cameras offer only greyscale, so they are skipped. The search goes through `/dev/v4l/by-path/` and not `/dev/v4l/by-id/`, because on this laptop the RGB and infrared cameras share one by-id name and the link points at the infrared one.

It also turns off `exposure_dynamic_framerate` each time the camera opens. Otherwise the camera lengthens exposure in low light and drops to about 10 fps. The setting doesn't survive a reboot, and other apps can turn it back on.

## OpenVINO

OpenVINO compiles the segmentation model for the NPU, the iGPU or the CPU from the same code. `build_model` in `sepiad.py` reads the model and adds Sepia's own processing to it; `core.compile_model` then builds it for the device.

### Models

| `--model` | Model | Input | Loaded from | Output |
| --- | --- | --- | --- | --- |
| `multiclass` (default) | MediaPipe Selfie Multiclass, 16 MB | 256×256 RGB, NHWC | `.tflite`, which OpenVINO reads directly | Raw scores (logits) for six classes: background, hair, body skin, face skin, clothes, other |
| `humanseg` (fallback) | PaddleSeg's PP-HumanSeg v2 Lite portrait model, 937,025 weights | 256×144 RGB, NCHW | OpenVINO IR, converted once from Paddle ([SETUP.md](SETUP.md), step 8) | Softmax scores for background and person |

The NPU needs fixed input shapes, which both models have. MediaPipe's 250 KB selfie models contain an operation OpenVINO doesn't know, `Convolution2DTransposeBias`. `scripts/preview_models.py` gets them to load by rebuilding it as a standard transposed convolution plus a bias (a 2×2 kernel, stride 2, no padding). sepiad doesn't use those models ([below](#the-multiclass-model-with-pp-humanseg-as-the-fallback)).

### Pre- and post-processing inside the model

OpenVINO's `PrePostProcessor` adds these steps to the model, so they run on the inference device:

- **Before the model:** convert 8-bit BGR to RGB floats and scale them from 0–255 to −1 to 1. For PP-HumanSeg it also reorders the input to NCHW.
- **After the model:** reduce the output to one person mask. For the multiclass model this is a softmax and then 1 − P(background). For PP-HumanSeg it is the person channel.

The device sends back one channel instead of six. On battery, doing this work on the CPU took about 10 ms per frame and held the NPU pipeline at 22 fps; inside the model, it reached 29 fps ([BENCHMARK.md](BENCHMARK.md#blur-pipeline-power-matrix-oct-22-2026)). `tests/test_sepiad.py` checks the result against the same maths done by hand.

The −1 to 1 scaling was picked in a side-by-side preview on Oct 21, 2026 (`scripts/preview_scaling.py`). Both scalings outlined the person equally well in good light, but in a dark room −1 to 1 did much better than 0 to 1.

### Compiling, caching and switching

The first NPU compile of a model takes seconds. sepiad sets `CACHE_DIR` to `~/.cache/sepia`, which makes later ones near-instant.

To switch models while running, a socket thread compiles the new one while the frame loop keeps using the old. The loop picks up the new model between two frames and restarts the mask smoothing. If the new model won't load, the old one stays and the client gets the error.

```mermaid
sequenceDiagram
    participant UI as Tile or sepiactl
    participant Sock as Socket thread
    participant Frames as Frame loop
    UI->>Sock: set model to humanseg
    Note over Frames: keeps sending frames<br>with the old model
    Sock->>Sock: compile for the NPU, or load from the cache
    alt it loads
        Sock->>Frames: new model, used from the next frame
        Sock-->>UI: the new state
    else it fails
        Sock-->>UI: the error, nothing changed
    end
```

### Overlapping inference with the CPU work

sepiad uses one infer request. Each frame, the loop waits for the previous request to finish, copies its mask, and calls `start_async` with the new frame. The NPU then works while the CPU blends, sends and decodes. With the overlap, the wait for the NPU fell from 14.1 to 0.6 ms ([BENCHMARK.md](BENCHMARK.md#mask-from-the-previous-frame-plugged-in-oct-22-2026)).

### Checking that the NPU does the work

`/sys/class/accel/accel0/device/npu_busy_time_us` counts the time the NPU is busy. `sepiad --bench` reports its share of the run, which shows that inference really ran there. The NPU driver is pinned to the version that matches Fedora's OpenVINO; a newer one fails every compile ([SETUP.md](SETUP.md), step 2).

## Running in the background

### On-demand camera

Browsers list Sepia Cam only while something is writing to it (a result of `exclusive_caps=1`). So sepiad always writes to it, but keeps the webcam closed until someone is watching:

```mermaid
stateDiagram-v2
    direction LR
    [*] --> Idle
    Idle --> Running: an app reads, or the preview opens
    Idle --> Retrying: the webcam can't be read
    Running --> Lingering: the last one leaves
    Lingering --> Running: one comes back
    Lingering --> Idle: after 3 s
    Running --> Retrying: no frames for 2 s
    Retrying --> Running: the webcam works again
    Retrying --> Idle: nobody is watching
```

| State | Webcam | What Sepia Cam shows |
| --- | --- | --- |
| Idle | Closed, light off | A still placeholder, sent about 5 times a second |
| An app reads Sepia Cam, or a client asks for the preview | Open | The processed picture |
| The webcam is busy or unplugged | Retried every 2 s | A message saying that it can't be read |

- **Noticing readers:** v4l2loopback queues an event (`V4L2_EVENT_PRI_CLIENT_USAGE`) when an app starts or stops streaming, also when the app crashes. sepiad waits on that event, so it doesn't have to look through other processes' open files.
- **Linger:** the webcam stays open for 3 s after the last reader leaves, so an app that reopens the camera doesn't have to wait.
- **One app at a time:** v4l2loopback 0.15.4 gives a second reader "Device or resource busy". Two apps can't use Sepia Cam at once, and for the same reason the preview comes from sepiad's socket.

With `--bench` the camera stays open and there is no socket, so runs stay comparable.

### Control socket

A client sends one JSON object per line and gets one back.

| Request | Reply |
| --- | --- |
| `{"get": true}` | The state: `blur`, `edges`, `model`, `camera` (webcam open), `app` (an app is reading), `loading` (the model being compiled) and `error` |
| `{"set": {"blur": "portrait"}}` | The new state, or `{"error": "..."}` with nothing changed |
| `{"preview": true}` | Raw 480×270 RGB frames, mirrored, about 15 a second, until the client hangs up |

Each client gets its own thread, and preview frames are resized and sent there, so a slow client can't hold up a call. One that stops reading for 3 s is dropped, so it can't keep the webcam on.

Settings are saved to `~/.config/sepia/settings.json` and used at the next start. Flags win over saved settings, `--bench` ignores them, and invalid or damaged ones fall back to the defaults.

### Commands

`sepiactl` has `on`, `off`, `status`, `blur off|standard|portrait`, `edges low|medium|crisp|high` and `model multiclass|humanseg`. `on` and `off` run `systemctl --user enable --now sepiad` and `disable --now`, so sepiad comes back after a login only if it was left on. To drop the blur during a call, use `sepiactl blur off`: `sepiactl off` takes the camera away from the app.

`sepiad` takes `--model`, `--blur` and `--edges` with the same values, plus `--smooth steady|fixed`, `--infer NPU|GPU|CPU|none` (`none` passes frames through unchanged, as the no-effects baseline), `--post cpu|gpu` and `--bench SECONDS` ([BENCHMARK.md](BENCHMARK.md#harness)).

### Quick Settings tile

Clicking the tile turns sepiad on or off, with the same systemd commands as `sepiactl on` and `off`. Its arrow opens a menu with the live preview and buttons for blur, edges and model.

- **It keeps no settings.** It shows what sepiad reports, so changes made with sepiactl appear too. The state refreshes when Quick Settings opens, every 2 s while the tile's menu is open, and when sepiad's socket appears or goes away.
- **The preview runs only while the tile's own menu is open.** It turns the webcam on, so opening Quick Settings to change the volume doesn't start it. Closing the menu ends the connection, and sepiad closes the webcam 3 s later unless an app is using it. GNOME unloads the extension when the screen locks, which ends the preview too.
- **It doesn't block the desktop.** Every socket call is asynchronous, and sepiad does the resizing and mirroring. The tile only hands the finished frame to `St.ImageContent`.

## Code

| File | What it holds |
| --- | --- |
| `sepiacam/sepiad.py` | The daemon. `build_model` adds the processing to the chosen model, `smooth` and `edge_mask` shape the mask, and `blur_background` does the blend, on NumPy arrays or on `cv2.UMat` for the iGPU. `Readers` listens for the v4l2loopback event, and `run` is the frame loop with its idle state. Also `--bench` timing, power and the bench.csv row |
| `sepiacam/control.py` | Settings, the state shared with the frame loop, the socket server, and `request`, the client side |
| `sepiacam/sepiactl.py` | The `sepiactl` command |
| `extension/sepia@rirzoo/` | The Quick Settings tile, in JavaScript: `extension.js` is the tile and its menu, `client.js` the socket and preview client |
| `systemd/sepiad.service` | The systemd user service |
| `tests/test_sepiad.py` | Checks the processing built into both models, the blend maths, the blur modes and edge levels, and that the CPU and iGPU paths give the same image |
| `tests/test_control.py` | Checks settings and their file, requests over a real socket, model switching, and the preview. Needs no camera |
| `install.sh` | Installs or updates everything on Fedora or Ubuntu 26.04; each step does nothing if it is already done |
| `pyproject.toml` | The `sepiacam` package and its two commands; only pyvirtualcam comes from pip |
| `scripts/bench_*.py` | `bench_infer_power.py` measures the model alone. `bench_matrix.py` runs `sepiad --bench` over the configurations, with idle phases in between. `bench_meet.py` measures the laptop during a Meet call |
| `scripts/preview_*.py` | Live previews for choices made by eye: `preview_scaling.py` for the input scaling, `preview_models.py` for the smaller models |
| `scripts/av_*` | The A/V sync test: `av_sync.html` records a camera and the mic in Chrome, `av_sync_video.sh` makes the flash-and-beep video, and `av_offsets.py` times both in a recording |

Run the tests with the venv's Python.

## Design decisions

### Inference on the NPU

Decided Oct 22, 2026. At 30 inferences per second the NPU adds 1.95 W of package power and the iGPU 5.64 W. The NPU is slightly slower per frame (8.7 against 7.2 ms), but both fit in 33 ms. The CPU manages only 13.8 inferences per second ([BENCHMARK.md](BENCHMARK.md#model-only-power-oct-22-2026)). The full blur pipeline on battery confirmed the choice, at 6.19 W with the NPU and 10.12 W with the iGPU ([BENCHMARK.md](BENCHMARK.md#blur-pipeline-power-matrix-oct-22-2026)).

### Blur and blend on the CPU

Decided Jan 2, 2027, after three comparisons that gave the iGPU no clear gain:

- **On battery, default OpenCV threads:** a near tie. The iGPU cut sepiad's CPU use from 128% to 51% but added 0.36 W ([BENCHMARK.md](BENCHMARK.md#blur-pipeline-power-matrix-oct-22-2026)).
- **One OpenCV thread, short runs:** the iGPU was worse, with 59.4 against 50.7 ms mean latency and 1.16 W more package power ([BENCHMARK.md](BENCHMARK.md#mask-from-the-previous-frame-plugged-in-oct-22-2026)).
- **In a Meet call:** the CPU used 0.19 W less and the iGPU had a 6.5 ms lower p95, both about one standard deviation ([BENCHMARK.md](BENCHMARK.md#meet-comparison-and-meet-style-blur-plugged-in-oct-23-2026)).

`--post gpu` stays available for benchmarking.

### Edge levels and blur modes

None of the edge levels changed package power measurably, so they trade edge quality for latency only. Portrait blurs the same small copy as Standard with a smaller kernel and costs the same ([BENCHMARK.md](BENCHMARK.md#blur-modes-and-edge-levels-plugged-in-oct-22-and-23-2026)).

- **Crisp is the default** (Oct 23, 2026). In a live preview with the multiclass model it showed no jitter and looked better than medium: a sharp outline in about the right place beat a soft one that tries to follow every hair. It costs 0.4 ms more than medium ([BENCHMARK.md](BENCHMARK.md#smaller-models-and-crisp-edges-plugged-in-oct-23-2026)).
- **High is opt-in.** It follows hair most closely, adds about 4 ms of mean latency, and its 95th percentile went over 66 ms in two of three runs ([BENCHMARK.md](BENCHMARK.md#meet-comparison-and-meet-style-blur-plugged-in-oct-23-2026)).
- **Only the background is blurred** (Oct 23, 2026), as in Meet, so the person has no halo. Standard's 21×21 kernel and high's 5×5 window were picked in a live preview.
- **Steady smoothing is the default** (Oct 24, 2026). A fixed average moved every pixel 60% of the way to each new mask, so model noise kept the outline moving while the person sat still. Steady takes in 10% of changes up to 0.03 and all of changes from 0.3 up. Both numbers were picked by eye. It adds 0.12 ms per frame ([BENCHMARK.md](BENCHMARK.md#steady-mask-smoothing-plugged-in-oct-24-2026)).

### The multiclass model, with PP-HumanSeg as the fallback

Decided Oct 23, 2026, in live previews ([BENCHMARK.md](BENCHMARK.md#smaller-models-and-crisp-edges-plugged-in-oct-23-2026)). The multiclass model has clearly the best outline, especially with crisp edges.

PP-HumanSeg v2 Lite is the fallback. Its outline is looser, but it held the hand and stayed steady in good and low light. It takes 7.73 ms on the CPU, where the multiclass model takes 52 ms, so it suits a laptop without a working NPU or iGPU. It is also the low-power choice: in a Meet call it used 1.11 W less, about the same as Meet's own blur ([BENCHMARK.md](BENCHMARK.md#pp-humanseg-against-the-multiclass-model-in-a-meet-call-plugged-in-oct-24-2026)).

MediaPipe's 250 KB models were dropped. meet_1655, which carries Meet's internal model name, is more than ten times faster than the multiclass model on the NPU, but it lost the hand and did worse in low light than ML Kit's model. Both were less steady than PP-HumanSeg.

### A daemon with a socket

sepiad belongs to systemd, and every client talks to it over a Unix socket. Clients can come and go during a call without touching the video, and several can connect at once. Using stdin and stdout would tie sepiad to the one program that started it.

### Framing and lighting without a second model

Framing needs only a person box, which comes from the mask: threshold it and take `cv2.boundingRect`. Portrait light uses the model's face-skin class as the face region. Add a face detector only if these look wrong in practice.

### Latency and lip sync

sepiad measures each frame from the camera driver's buffer timestamp (CLOCK_MONOTONIC) to the moment it is sent; `--bench` reports the average and 95th percentile. The frame reaches sepiad about one frame period (33 ms) after that timestamp, because the camera needs that long to send it ([BENCHMARK.md](BENCHMARK.md#where-the-latency-goes-oct-24-2026)). Chrome waits just as long when it reads the real camera directly.

A WebRTC receiver keeps lip sync by holding back whichever stream is early, going by the capture time stamped on each frame. Chrome on Linux stamps a camera frame with the time Chrome receives it and ignores the driver's timestamp, which its source calls inaccurate on many drivers (`media/capture/video/linux/v4l2_capture_delegate.cc`, checked in Chrome 156.0.8078.47 on Oct 24, 2026). So any delay before Chrome gets a frame is never corrected, and the picture reaches the other side that much behind the sound. Passing the camera's timestamps through v4l2loopback wouldn't help, because Chrome doesn't read them. Meet's own blur runs inside Chrome after the frame is stamped, so receivers can make up for its delay.

On average, people notice the sound leading the picture at about 45 ms and accept it up to about 90 ms (ITU-R BT.1359, [summary](https://en.wikipedia.org/wiki/Audio-to-video_synchronization)). Those limits are for the whole path, including the delay Chrome already leaves uncorrected with the real camera.

**Target:** sepiad's added delay, the measured latency minus one frame period (33.3 ms), is at most 20 ms on average and one frame (33 ms) at the 95th percentile, with Meet reading Sepia Cam. In measured latency that is at most 53.3 ms on average and 66.7 ms at the 95th percentile. In the Oct 24, 2026 call, the multiclass model met the average, at 18.4 to 19.2 ms added, but reached 28.4 to 41.2 ms at the 95th percentile. That is accepted as a known limit ([ROADMAP.md](ROADMAP.md#risks)). A recording test in Chrome, the real camera against Sepia Cam, found no large added offset but couldn't resolve 18 ms ([BENCHMARK.md](BENCHMARK.md#av-sync-in-chrome-real-camera-against-sepia-cam-oct-24-2026)).

### Persistent virtual camera

`modprobe` does not survive a reboot; the module and its options go in `/etc/modules-load.d/` and `/etc/modprobe.d/` ([SETUP.md](SETUP.md), step 4), so `/dev/video10` exists before sepiad starts.

## Sources

- [MediaPipe Selfie Multiclass 256×256 model](https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite)
- [pyvirtualcam](https://github.com/letmaik/pyvirtualcam)
- [v4l2loopback](https://github.com/umlaeute/v4l2loopback)
