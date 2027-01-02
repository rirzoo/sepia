# Sepia: Low-Power Camera Effects on Fedora (NPU vs iGPU vs CPU)

Oct 21, 2026 · @Romir Zadoo

**Sepia** is a Linux camera-effects tool: one virtual camera with background blur, framing and lighting that every app can use, at the lowest CPU and battery cost this laptop allows. Each stage runs on whichever device (NPU, integrated GPU or CPU) measures best, and the measurements are published as a secondary output. It is named after the cuttlefish genus *Sepia*: cuttlefish change how their surroundings look around them, as Sepia does with the background behind you. It joins *homer* and *mus* in the animal-named projects.

| Name | What it is |
| --- | --- |
| Sepia | The project |
| `sepiacam` | The package (`pip install sepiacam`, `import sepiacam`) |
| `sepiad` | The background daemon that runs the camera pipeline, as a systemd user service; `sepiad --bench` produces the benchmark data |
| `sepiactl` | The command that controls the running daemon (`sepiactl blur portrait`) |

## Status

Background blur is finished. sepiad runs the model on the NPU and the blur on the CPU, at about 30 fps, and writes the result to the "Sepia Cam" virtual camera. Blur comes in Standard and a lighter Portrait, with four edge levels. In a Meet call, the default model uses about 1 W more than Meet's own blur. The low-power model uses about the same as Meet's ([BENCHMARK.md](docs/BENCHMARK.md#pp-humanseg-against-the-multiclass-model-in-a-meet-call-plugged-in-oct-24-2026)). sepiad runs as a systemd service and opens the webcam only while an app reads Sepia Cam, and sepiactl changes its settings. Next comes a GNOME tray app with a live preview. See [ROADMAP.md](docs/ROADMAP.md#next-steps).

## Docs

| Doc | What it covers |
| --- | --- |
| [OVERVIEW.md](docs/OVERVIEW.md) | The problem, goal, constraints, alternatives considered, and the feature set |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | How sepiad works: the pipeline, the code map, sepiactl, and design decisions |
| [SETUP.md](docs/SETUP.md) | This laptop's hardware and the Fedora setup steps, including the known workarounds |
| [BENCHMARK.md](docs/BENCHMARK.md) | How devices are compared (baselines, matrix, metrics, method) and the results so far |
| [ROADMAP.md](docs/ROADMAP.md) | Levels 1–4, risks, open questions and next steps |
