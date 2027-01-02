# Roadmap

Where Sepia is going, what could go wrong, what's still unknown, and what's next.

The project grows in four levels; the focus is Levels 1 and 2, which are small enough to finish and produce a polished tool plus real Linux NPU/iGPU/CPU benchmark data.

## Level 1: Personal tool plus benchmark (done Jan 2, 2027)

**Scope:** About 500–700 lines of Python, including sepiad and sepiactl. Works on this laptop.

1. Setup checks pass ([SETUP.md](SETUP.md), prerequisites 1–4).
2. Blur-only pipeline with `--infer`, `--post` and `--bench`. This gives both the core of v1 and the benchmark harness.
3. Run the benchmark matrix and baselines ([BENCHMARK.md](BENCHMARK.md)); choose default devices from the data.
4. Blur modes and edge levels ([OVERVIEW.md](OVERVIEW.md#feature-set)): Standard and a lighter Portrait blur, and edges at low, medium, crisp or high ([ARCHITECTURE.md](ARCHITECTURE.md#edge-levels-and-blur-modes)).
5. `sepiactl` talks to the daemon over a Unix socket. `sepiad` runs as a systemd user service and opens the camera only while an app reads Sepia Cam ([ARCHITECTURE.md](ARCHITECTURE.md#on-demand-camera)).

**Done when:** Meet and WhatsApp Web show "Sepia Cam" at a steady 30 fps; its added delay is measured against the target, with any miss recorded ([ARCHITECTURE.md](ARCHITECTURE.md#latency-and-lip-sync)); sepiactl controls the running service; the benchmark table is recorded; and sepiad's power with Meet's blur off is compared against Meet's own blur, whichever way the result goes.

## Level 2: A tool other people can use (focus)

**Scope:** Builds on Level 1 so others can install and use it.

- **Tray app (done):** a tile in GNOME's Quick Settings with an on/off switch, and a menu with a live preview and the blur, edges and model settings. It talks to sepiad the same way sepiactl does
- **Automatic framing:** a smoothed crop window from the mask's person box, after the tray app
- **Exposure adjustment:** brightens the picture in poor light, after automatic framing. Whether it covers the face only (portrait light) or the whole picture is still to be decided
- **Hardware detection:** use the measured default devices, falling back to whatever device exists; support USB and IPU6/MIPI cameras
- **Packaging:** `install.sh` sets up Fedora, and experimentally Ubuntu 26.04; next a COPR/RPM, then Flatpak and AUR
- **Benchmarks:** `sepiad --bench` runnable by anyone, so results from other laptops can be collected
- **Tests and docs:** install guide, troubleshooting for the camera and NPU driver

**Done when:** someone else with a Core Ultra laptop installs it from a package and it works without editing code.

## Level 3: A proper Linux project (if people adopt it)

Replace v4l2loopback with a native PipeWire virtual camera (better with Flatpak apps and sandboxed browsers), offer the effects as a GStreamer element, support other NPUs through ONNX Runtime backends (for example AMD Ryzen AI), and bundle voice focus as a PipeWire filter.

## Level 4: Research-level features (separate project)

Real-time eye-contact correction on an 11 TOPS NPU, model-based relighting, and INT8 quantisation studies of quality vs speed vs power. This suits a technical report or undergrad research project.

## Risks

With the full blur pipeline on battery, NPU inference adds 6.19 W of package power against 10.12 W for the iGPU ([BENCHMARK.md](BENCHMARK.md#blur-pipeline-power-matrix-oct-22-2026)). In a Meet call, Sepia Cam adds 3.35 W of package power and Meet's own blur 2.36 W ([BENCHMARK.md](BENCHMARK.md#meet-comparison-and-meet-style-blur-plugged-in-oct-23-2026)). Most of Sepia's cost is the model and the blur: with sepiad as a passthrough, Sepia Cam adds only 0.30 W ([BENCHMARK.md](BENCHMARK.md#sepia-cam-as-a-passthrough-in-a-meet-call-plugged-in-oct-23-2026)). The multiclass model stays for its quality. PP-HumanSeg v2 Lite, the lower-power fallback, adds 2.09 W in a call, against 3.20 W for the multiclass model and 2.25 W for Meet's blur in the same call ([BENCHMARK.md](BENCHMARK.md#pp-humanseg-against-the-multiclass-model-in-a-meet-call-plugged-in-oct-24-2026)).

- **Latency on battery.** With the `balance_power` profile the CPU stays at low clocks; with no effects the camera path even falls to about 26 fps with 129 ms of latency, because MJPEG decode takes 24 to 31 ms. Blending each frame with the previous frame's mask brought the NPU pipeline to 29.7 fps with 51.1 ms of latency on average and 60.9 ms at the 95th percentile ([BENCHMARK.md](BENCHMARK.md#mask-from-the-previous-frame-plugged-in-oct-22-2026)). About 33 ms of that is the camera's own frame time. In a Meet call, with Chrome encoding on the same CPU, the p95 rose to 78 to 84 ms while the mean stayed at 52 to 54 ms, and to 72.6 to 74.8 ms with the background-only blur. With crisp edges on Oct 24 it was 61.7 to 74.5 ms, and 76.1 to 78.9 ms with PP-HumanSeg. Fewer camera buffers and blur on the iGPU didn't help. Since Oct 24, 2026 the target counts only sepiad's added delay, the latency minus the camera's own 33 ms, which the real camera has too ([ARCHITECTURE.md](ARCHITECTURE.md#latency-and-lip-sync)). The average meets the target, and the 95th percentile can miss it. That is accepted as a known limit (Jan 2, 2027). If it shows up in calls, the options are a cheaper blend, or blending only near the edge of the mask.
- **16 MB model on the CPU.** The multiclass model takes 52 ms on the CPU, so a laptop without a working NPU or iGPU can't run it at 30 fps. The fallback, PP-HumanSeg v2 Lite (`--model humanseg`), took 7.73 ms on the CPU in an offline timing; the full pipeline on the CPU hasn't been measured.
- **Pinned old NPU driver.** Sepia needs `intel-npu-driver` 1.16.0 to match Fedora's OpenVINO 2025.1. Intel's published test coverage for Meteor Lake (about 83% of the extended suite) is for 1.38.0 ([notes](https://www.linuxcompatible.org/story/intel-npu-driver-1380-adds-ubuntu-2604-lts-support-and-major-kernel-70-upgrade/)). The current model runs on 1.16; later models may not. Removing the version lock before Fedora updates OpenVINO breaks the NPU again. Other users of Level 2 packages will hit the same mismatch.
- **Darker image at a fixed 30 fps.** With dynamic frame rate off, exposure is capped at 33 ms, so the picture is darker in low light (mean brightness 82/255 in an evening room). Portrait light and the brightness-normalisation step compensate. The mask also holds up much better in a dark room with −1 to 1 input scaling than with 0 to 1.
- **Mask lag vs flicker.** Temporal smoothing stops flicker but can make edges trail fast movement. Since Oct 24, 2026 the default, steady smoothing, damps small changes and takes large ones at once, so in a live preview the outline held still like Meet's and kept up with movement ([ARCHITECTURE.md](ARCHITECTURE.md#edge-levels-and-blur-modes)). Its two settings were picked by eye and may need tuning in other light.
- **v4l2loopback on new kernels.** The akmod sometimes lags new kernel releases (this laptop runs 7.2); a kernel update can temporarily remove the virtual camera.
- **One app at a time.** v4l2loopback lets only one app read Sepia Cam; a second gets "Device or resource busy". Level 3's PipeWire camera would remove the limit.
- **Noisy power readings.** Battery `power_now` swung between 5.4 and 11.0 W at idle, so measurements use the chip's RAPL counters instead, with alternating idle phases to cancel background load. The counters are root-only and have to be opened again after every reboot ([SETUP.md](SETUP.md), step 6).

## Open questions

- Can the edges get as sharp as Meet's? Meet's HD model takes 512×288 input. Sepia's squeezes the frame into 256×256, so one mask pixel covers about 5×3 frame pixels.

## Next steps

- [x] Enable RPM Fusion free and install the prerequisites (setup steps 2–4)
- [x] Confirm OpenVINO lists `CPU`, `GPU`, `NPU`, OpenCV has OpenCL, and the model runs on all three
- [x] Load v4l2loopback, confirm `/dev/video10`, and pin the NPU driver
- [x] End-to-end check: real 720p MJPG frames → model on the NPU → `/dev/video10` → read back by a second process (pyvirtualcam 0.15.0 installs cleanly on Python 3.14)
- [x] Settle the input scaling: −1 to 1 ([ARCHITECTURE.md](ARCHITECTURE.md#per-frame-loop-30-times-a-second), step 2)
- [x] Model-only power benchmark, 3 runs: inference runs on the NPU ([ARCHITECTURE.md](ARCHITECTURE.md#inference-on-the-npu))
- [x] Write the blur-only sepiad with `--infer`, `--post` and `--bench`: 29.8 fps with inference on the NPU, about 22 ms of added latency
- [x] Run the camera-only baseline and the 6-configuration matrix on battery; inference stays on the NPU; blur and blend run on the CPU, a near tie with the iGPU ([ARCHITECTURE.md](ARCHITECTURE.md#blur-and-blend-on-the-cpu))
- [x] Try async inference and one OpenCV thread on battery: one thread saves 1.02 W and keeps 29.7 fps; async is dropped
- [x] Measure plugged in with the CPU on the battery profile; it matches battery runs within their spread ([BENCHMARK.md](BENCHMARK.md#method))
- [x] Blend each frame with the previous frame's mask: 51.1 ms mean and 60.9 ms p95 latency, from 66.7 and 86.2 ms; fewer camera buffers and iGPU blur didn't help
- [x] Check whether passing the camera's timestamps through would let receivers correct Sepia's delay: no, Chrome on Linux ignores them ([ARCHITECTURE.md](ARCHITECTURE.md#latency-and-lip-sync))
- [x] Measure sepiad's added delay in a call against the target of at most 20 ms on average and 33 ms at the 95th percentile: on Oct 24, 2026 the multiclass model added 18.4 to 19.2 ms on average and 28.4 to 41.2 ms at the 95th percentile, accepted as a known limit ([BENCHMARK.md](BENCHMARK.md#where-the-latency-goes-oct-24-2026), see Risks)
- [x] Measure the lip-sync offset: a Chrome recording of a phone's flash and beep, real camera against Sepia Cam, found no large added offset but can't resolve Sepia's 18 ms, because the offset drifts by about 40 ms within a run ([BENCHMARK.md](BENCHMARK.md#av-sync-in-chrome-real-camera-against-sepia-cam-oct-24-2026))
- [x] Add the blur modes and edge levels: Standard blur and medium edges by default; Portrait costs the same as Standard; high adds about 4 ms and goes over the p95 target ([ARCHITECTURE.md](ARCHITECTURE.md#edge-levels-and-blur-modes))
- [x] Measure Meet's own blur against Meet using Sepia Cam: in a call Meet's blur adds 2.36 W, Sepia Cam 3.35 W with `--post cpu` and 3.54 W with `--post gpu`. Blur and blend stay on the CPU ([BENCHMARK.md](BENCHMARK.md#meet-comparison-and-meet-style-blur-plugged-in-oct-23-2026))
- [x] Blur only the background, as Meet does, so the person has no halo; Standard is 21×21 and high follows hair more closely
- [x] Find where Sepia Cam's extra watt goes in a call: as a passthrough it adds 0.30 W, so the model and the blur cost the rest ([BENCHMARK.md](BENCHMARK.md#sepia-cam-as-a-passthrough-in-a-meet-call-plugged-in-oct-23-2026))
- [x] Try smaller models: the 250 KB MediaPipe models load after a rewrite but lose the hand; PP-HumanSeg v2 Lite becomes the fallback (`--model humanseg`), and the new `crisp` edges the default ([ARCHITECTURE.md](ARCHITECTURE.md#the-multiclass-model-with-pp-humanseg-as-the-fallback))
- [x] Measure PP-HumanSeg against the multiclass model in a Meet call: it adds 2.09 W, 1.11 W less than the multiclass model and about the same as Meet's blur ([BENCHMARK.md](BENCHMARK.md#pp-humanseg-against-the-multiclass-model-in-a-meet-call-plugged-in-oct-24-2026))
- [x] Make the mask as steady as Meet's: `--smooth steady`, the new default, holds the outline still while the person is still and follows them when they move, for 0.12 ms per frame ([BENCHMARK.md](BENCHMARK.md#steady-mask-smoothing-plugged-in-oct-24-2026))
- [x] Add sepiactl, the systemd user service and the on-demand camera, which closes Level 1: the webcam opens when an app reads Sepia Cam and closes 3 s after it stops, and the cost per frame is unchanged ([ARCHITECTURE.md](ARCHITECTURE.md#on-demand-camera), [BENCHMARK.md](BENCHMARK.md#control-socket-and-on-demand-camera-on-power-saver-jan-2-2027))
- [x] Add the GNOME tray app with a live preview: a Quick Settings tile with blur, edges and model settings ([ARCHITECTURE.md](ARCHITECTURE.md#quick-settings-tile))
- [x] Make Sepia installable with one script, `install.sh`, and have sepiad find the webcam itself
- [x] Add experimental Ubuntu 26.04 support to `install.sh`, tested in a container ([SETUP.md](SETUP.md#ubuntu-2604-experimental))
- [ ] Test Sepia on a real Ubuntu laptop: virtual camera, service, tile and Secure Boot
- [ ] Bring the 9 GB install size on Fedora down. Most of the size is PyTorch and ROCm. Fedora's `openvino` package requires them, but Sepia doesn't use them. Reported to Fedora on Jan 2, 2027 ([bug 2610281](https://bugzilla.redhat.com/show_bug.cgi?id=2610281))
- [ ] Add automatic framing, then exposure adjustment
