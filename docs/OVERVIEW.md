# Overview

What Sepia is for, what it must achieve, and what it builds.

## The problem

Linux has no system-wide camera effects, and the effects that do exist cost CPU and battery that a laptop on a video call can't spare.

- **Effects are per-app and uneven.** Google Meet in Chrome has its own blur and background replacement; WhatsApp Web has none; no browser app offers automatic framing or face lighting. Each app that does offer effects runs its own model on the CPU or GPU.
- **Nothing on Linux does what Windows Studio Effects does**: one camera, effects applied once, available to every app. Even on Windows, Microsoft now requires a Copilot+ PC with an NPU over 40 TOPS for the full set ([Microsoft](https://support.microsoft.com/en-us/windows/ai/ai-features/windows-studio-effects)).
- **The hardware for cheap inference sits unused.** The Core Ultra 5 125H has an NPU (NPU 3720, about 11 TOPS) that works on Linux through Intel's driver and OpenVINO, but no desktop app uses it for the camera. On this laptop, inference on the NPU uses about a third of the iGPU's power ([BENCHMARK.md](BENCHMARK.md#model-only-power-oct-22-2026)), and the whole blur pipeline about 40% less than with inference on the iGPU ([BENCHMARK.md](BENCHMARK.md#blur-pipeline-power-matrix-oct-22-2026)).

## Goal

One always-available virtual camera with background blur, framing and lighting that every app can select like a normal webcam, at the lowest power cost this laptop can manage, with each pipeline stage placed on NPU, iGPU or CPU by measurement.

**Secondary output:** published fps, latency and power numbers for NPU vs iGPU vs CPU on a real Linux camera workload ([BENCHMARK.md](BENCHMARK.md)). These numbers are rare and useful to others.

## Constraints

- Runs on Fedora, and experimentally on Ubuntu 26.04, without a full OBS window open all day
- **Uses no more power than Meet's own blur.** Measured in a call on Oct 24, 2026, the low-power model meets this, at 2.09 W against 2.25 W for Meet. The default model doesn't, at 3.20 W; it stays the default for its better outline ([BENCHMARK.md](BENCHMARK.md#pp-humanseg-against-the-multiclass-model-in-a-meet-call-plugged-in-oct-24-2026))
- 30 fps at 720p, adding at most 20 ms of delay on average and one frame (33 ms) at the 95th percentile, so the picture doesn't fall noticeably behind the sound ([ARCHITECTURE.md](ARCHITECTURE.md#latency-and-lip-sync))

## Proposed solution

A background daemon, sepiad, reads the real webcam and runs a segmentation model with OpenVINO on the device chosen by benchmark. It applies the effects and writes the result to a v4l2loopback virtual camera, which browsers list as an ordinary webcam. A companion command, sepiactl, turns effects on and off while the daemon runs. Details: [ARCHITECTURE.md](ARCHITECTURE.md).

**Why a daemon and not OBS:** the OBS route works (Intel's OpenVINO plugins can target the NPU), but OBS has to stay open as a full app. sepiad is lighter, starts at login as a systemd user service, and sepiactl changes effects without restarting it.

**Alternatives considered**

| Option | Uses NPU | Effort | Notes |
| --- | --- | --- | --- |
| sepiad + sepiactl (chosen) | Yes, for inference (measured) | Medium | Light, always-on, fully customisable |
| Meet's built-in blur | No | None | Meet only; **the power baseline to beat** |
| [OBS + Intel OpenVINO plugins](https://github.com/intel/openvino-plugins-for-obs-studio) | Yes | Low | Includes Smart Framing; OBS must stay open |
| [fuel](https://github.com/tdv/fuel) | Yes, with a device edit | Medium | OpenVINO background removal, targets the iGPU |
| [webcam-filters](https://pypi.org/project/webcam-filters/) | No | Low | CPU-only blur |

## Feature set

Sepia builds three camera effects on one shared segmentation pass per frame: blur first, then framing and exposure adjustment after the tray app. Voice focus comes free from EasyEffects. Eye contact and creative filters are out of scope.

| Priority | Studio Effect | What it does | Linux implementation | Runs on | Difficulty |
| --- | --- | --- | --- | --- | --- |
| 1 | Background blur (Standard / Portrait) | Blurs everything behind you; Portrait is a lighter blur | Segmentation mask + blend; smaller kernel for Portrait; image in place of blur for replacement | Measured (mask), CPU or iGPU (blur) | Easy |
| 2 | Automatic framing | Keeps you centred as you move | Person box from the mask → crop window that follows you with smoothing, then scale to 720p | Same mask, CPU (crop) | Medium |
| 3 | Portrait light | Brightens your face in poor light | Measure brightness in the face-skin region of the mask; gamma or CLAHE there, blended into the rest | Same mask, CPU (correct) | Medium |
| 4 | Voice focus | Removes background noise from the mic | EasyEffects with RNNoise or DeepFilterNet, outside sepiad | CPU (light) | Trivial |
| Skip | Eye contact (Standard / Teleprompter) | Redraws eyes to look at the camera | Needs a gaze-redirection model; no good open one ready | – | Hard |
| Skip | Creative filters | Stylised looks (illustrated, watercolour) | Style-transfer models; heavy | NPU | Hard |

**Edge sharpness:** the blur's edge comes in four levels, low, medium, crisp and high, so users can choose softer or sharper edges. Crisp is the default and costs about the same as low and medium. High follows hair and shoulders more closely and adds about 4 ms of latency. Measured power was the same for all four ([ARCHITECTURE.md](ARCHITECTURE.md#edge-levels-and-blur-modes)).

**Not a Studio Effect:** whole-image exposure, white balance and contrast come from the camera. This laptop's USB camera handles them in firmware. If needed, sepiad adds a brightness-normalisation step before inference.
