# Sepia

Sepia blurs your webcam background in every app on Linux. Meet has its own blur and WhatsApp Web has none, and each app that offers one runs its own model on your CPU or GPU. Sepia does it once, on the laptop's NPU, and gives every app the result as a camera called "Sepia Cam".

You switch it on from a tile in GNOME's Quick Settings. The tile's menu has a live preview and the settings, and a command does the same from a terminal, also during a call:

```
$ sepiactl blur portrait
blur    portrait
edges   crisp
model   multiclass
camera  on, used by an app
```

The webcam opens only while an app uses Sepia Cam or the preview is open.

```mermaid
flowchart LR
    cam[Webcam] --> dec[Decode<br>CPU] --> npu[Person mask<br>OpenVINO, NPU] --> blur[Blur and blend<br>CPU] --> out[Sepia Cam] --> app[Meet, WhatsApp Web, ...]
    dec --> blur
    ui[Quick Settings tile<br>sepiactl] -. settings, preview .- blur
```

The devices were chosen by measurement. The model uses about a third of the power on the NPU that it does on the integrated GPU ([Benchmarks](#benchmarks)).

## Contents

- [Requirements](#requirements)
- [Install](#install)
  - [Updating and removing](#updating-and-removing)
- [Usage](#usage)
  - [From Quick Settings](#from-quick-settings)
  - [From a terminal](#from-a-terminal)
- [Benchmarks](#benchmarks)
- [OpenVINO on the NPU](#openvino-on-the-npu)
- [Troubleshooting](#troubleshooting)
- [Privacy](#privacy)
- [Status](#status)
- [Development](#development)
- [Docs](#docs)
- [License](#license)

## Requirements

- Fedora 44, or Ubuntu 26.04 as an experiment: the installer and both models were tested there in a container, but nobody has run Sepia on a real Ubuntu laptop yet. Other distributions need the steps in [SETUP.md](docs/SETUP.md) done by hand, and are untested
- An Intel Core Ultra processor, for its NPU. Sepia has been tested on a Core Ultra 5 125H
- A webcam that offers MJPG at 1280×720, as most USB and built-in ones do. IPU6/MIPI cameras aren't supported yet
- On Fedora, up to 3 GB to download and 9 GB of disk space, mostly because its OpenVINO packages require PyTorch. On Ubuntu, about 560 MB and 2 GB
- GNOME 50 for the Quick Settings tile. Without it, `sepiactl` does the same

## Install

```sh
git clone https://github.com/rirzoo/sepia.git
cd sepia
./install.sh
```

Then log out and back in once, so that GNOME finds the tile, and pick "Sepia Cam" as the camera in your apps.

Run the script as your own user. It asks for your password for the system parts, and you can run it again at any time, because it skips what is already done. It sets up:

1. **System packages:** OpenVINO, the NPU driver and OpenCV. On Fedora they are Fedora's own, with the NPU driver held at 1.16.0, because newer ones don't work with Fedora's OpenVINO 2025.1. On Ubuntu the same driver version comes from Intel's GitHub releases and OpenVINO from PyPI.
2. **The virtual camera:** the v4l2loopback kernel module, from RPM Fusion or Ubuntu, loaded at every start.
3. **Sepia,** in its own Python environment in `~/.local/share/sepia`.
4. **The two models,** about 20 MB to download, checked against known checksums.
5. **The background service,** which starts at login as long as Sepia is switched on.
6. **The Quick Settings tile.**

Sepia runs from the folder you cloned, so keep it. [SETUP.md](docs/SETUP.md) explains each step and the workarounds behind them.

### Updating and removing

To update:

```sh
git pull && ./install.sh
```

Log out and back in if the tile changed. To remove Sepia:

```sh
sepiactl off
rm ~/.config/systemd/user/sepiad.service ~/.local/bin/sepiactl ~/.local/share/gnome-shell/extensions/sepia@rirzoo
rm -r ~/.local/share/sepia ~/.cache/sepia ~/.config/sepia
sudo rm /etc/modprobe.d/v4l2loopback.conf /etc/modules-load.d/v4l2loopback.conf
sudo dnf versionlock delete intel-npu-driver
sudo dnf remove akmod-v4l2loopback
```

Then delete the folder. Keep the v4l2loopback files and package if something else, such as OBS, uses them.

## Usage

### From Quick Settings

Click the **Sepia Cam** tile to turn it on or off. Off stops Sepia completely: the camera disappears from your apps, and stays off after the next login. During a call, choose Blur: Off instead, which keeps your video running.

The arrow on the tile opens the live preview and the settings:

| Setting | Choices |
| --- | --- |
| Blur | Off, Standard, or a lighter Portrait |
| Edges | How sharply you are cut out: Low, Medium, Crisp (the default) or High. High follows hair most closely and adds about 4 ms of latency |
| Model | Best quality (the default), or Low power with a looser outline |

Changes apply at once and are kept for next time.

### From a terminal

```sh
sepiactl status
sepiactl on                        # start now and at every login
sepiactl off
sepiactl blur off                  # or standard, portrait
sepiactl edges high                # or low, medium, crisp
sepiactl model humanseg            # Low power; multiclass is Best quality
```

## Benchmarks

Every device choice in Sepia comes from a measurement on one laptop, a Core Ultra 5 125H (Meteor Lake) with an NPU 3720. Power is read from the chip's own energy counters (RAPL). Each figure is the power added over a baseline measured in the same session, as the mean of 3 runs of 60 s per configuration. The method, conditions and all results are in [BENCHMARK.md](docs/BENCHMARK.md).

**Which device runs the model?** The default model alone at 30 inferences per second, on battery:

| Device | Package power over idle | Energy per inference | Inferences per second |
| --- | --- | --- | --- |
| **NPU** | **+1.95 W** | **64.9 mJ** | 30.0 |
| Integrated GPU | +5.64 W | 188.1 mJ | 30.0 |
| CPU | +13.76 W | 1001.8 mJ | 13.8 |

The NPU needs about a third of the GPU's power, and the CPU can't keep up ([details](docs/BENCHMARK.md#model-only-power-oct-22-2026)). With the whole blur pipeline on battery, inference on the NPU adds 6.19 W and on the GPU 10.12 W ([details](docs/BENCHMARK.md#blur-pipeline-power-matrix-oct-22-2026)).

**How does it compare with Meet's own blur?** In a Meet call in Chrome:

| Blur | Package power over Meet with no effects |
| --- | --- |
| Meet's own | +2.25 W |
| Sepia, Best quality (default) | +3.20 W |
| Sepia, Low power | +2.09 W |

Sepia's default costs about 1 W more than Meet's blur. It stays the default because its outline is clearly better than the low-power model's. The low-power model costs about the same as Meet's blur ([details](docs/BENCHMARK.md#pp-humanseg-against-the-multiclass-model-in-a-meet-call-plugged-in-oct-24-2026)). Without the model and the blur, sending the webcam through Sepia Cam adds only 0.30 W ([details](docs/BENCHMARK.md#sepia-cam-as-a-passthrough-in-a-meet-call-plugged-in-oct-23-2026)).

**What made the pipeline faster or cheaper?**

| Change | Before | After |
| --- | --- | --- |
| Pre- and post-processing moved into the model, so they run on the NPU | 22.3 fps | 29.0 fps ([details](docs/BENCHMARK.md#blur-pipeline-power-matrix-oct-22-2026)) |
| One OpenCV thread instead of 18 | +6.02 W, 129% CPU | +5.00 W, 54% CPU ([details](docs/BENCHMARK.md#async-inference-and-opencv-threads-oct-22-2026)) |
| Each frame blended with the previous frame's mask | 66.7 ms latency | 51.1 ms latency ([details](docs/BENCHMARK.md#mask-from-the-previous-frame-plugged-in-oct-22-2026)) |

Of those 51.1 ms, about 33 ms is the webcam sending the frame, which every app waits for anyway.

## OpenVINO on the NPU

How Sepia uses OpenVINO, in short. [ARCHITECTURE.md](docs/ARCHITECTURE.md#openvino) has the details.

- **Processing inside the model.** OpenVINO's `PrePostProcessor` adds the colour conversion, scaling, softmax and person mask to the model itself. The NPU returns one mask instead of scores for six classes.
- **Inference alongside the CPU.** The NPU segments a frame while the CPU blends and sends. The wait for the NPU fell from 14.1 to 0.6 ms per frame.
- **Models from three sources.** MediaPipe's multiclass model loads directly from `.tflite`. PaddleSeg's PP-HumanSeg is converted once to OpenVINO IR. MediaPipe's 250 KB models use an operation that OpenVINO doesn't know, `Convolution2DTransposeBias`. They load after a rewrite into standard operations, but the preview showed they lose the hand, so Sepia doesn't use them.
- **Switching models during a call.** The new model is compiled, or loaded from OpenVINO's cache, while the old one keeps running.
- **A driver that matches.** On Fedora 44, an update to the NPU driver broke every NPU compile, because OpenVINO and its compiler stayed at 2025.1. [SETUP.md](docs/SETUP.md#prerequisites) has the cause and the version to pin.
- **The NPU's busy time is recorded.** Every benchmark row includes it.

## Troubleshooting

- **Sepia Cam isn't in an app's camera list.** Check that the tile is on, or run `sepiactl status`. Apps often read the list only when they start, so reload the page or restart the app.
- **The picture says "Can't read the camera".** Another app is using the webcam directly. Close it there, or pick Sepia Cam in that app; Sepia tries again every 2 seconds.
- **The second app gets no picture.** Only one app at a time can use Sepia Cam.
- **Sepia doesn't start.** `journalctl --user -u sepiad` has the reason. `Failed to create compiler executable` means the NPU driver was updated past 1.16.0; run `./install.sh` again.
- **Sepia Cam is gone after a kernel update.** The v4l2loopback module may not be built for the new kernel yet. Run `./install.sh` again, or start the previous kernel.
- **The tile is missing.** Log out and back in, then check `gnome-extensions info sepia@rirzoo`.

## Privacy

Your video stays on the laptop. Sepia makes no network connections while it runs; only the installer downloads packages and models. It doesn't record or save any picture. The preview goes to the tile over a socket that only your user can open.

## Status

The blur, the benchmarks, the background service and the Quick Settings tile are done. Automatic framing comes next, then exposure adjustment and a proper package. [ROADMAP.md](docs/ROADMAP.md) has the plan, the risks and the open questions.

## Development

`./install.sh` installs the folder in place, so a code change needs only `systemctl --user restart sepiad`, and a change to the tile a new login. Run the tests, which need no camera, with Sepia's own Python:

```sh
for t in tests/test_*.py; do ~/.local/share/sepia/venv/bin/python $t; done
```

`sepiad --bench 60` measures the pipeline for a minute and adds a row to `bench.csv`. Stop the service first with `sepiactl off`. [BENCHMARK.md](docs/BENCHMARK.md#harness) has the method.

| Name | What it is |
| --- | --- |
| `sepiad` | The background program that runs the camera pipeline |
| `sepiactl` | The command that controls it |
| `sepia@rirzoo` | The GNOME extension with the tile |
| `sepiacam` | The Python package that holds the first two |

Sepia is named after the cuttlefish genus. Cuttlefish change how their surroundings look around them, as Sepia does with the background behind you.

## Docs

| Doc | What it covers |
| --- | --- |
| [OVERVIEW.md](docs/OVERVIEW.md) | The problem, goal, constraints, alternatives considered, and the feature set |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | How Sepia works: the pipeline, OpenVINO, the on-demand camera, the code map, and design decisions |
| [SETUP.md](docs/SETUP.md) | This laptop's hardware and the setup steps for Fedora and Ubuntu, including the known workarounds |
| [BENCHMARK.md](docs/BENCHMARK.md) | How devices are compared (baselines, matrix, metrics, method) and the results so far |
| [ROADMAP.md](docs/ROADMAP.md) | Levels 1–4, risks, open questions and next steps |

## License

[MIT](LICENSE)
