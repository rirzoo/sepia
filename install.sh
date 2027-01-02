#!/bin/bash
# Installs Sepia on Fedora, or updates it: run it again after a git pull. Steps that are already done are skipped, and
# sudo is used only for the system packages, the NPU driver and the virtual camera. docs/SETUP.md explains each step.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
die() { printf '\ninstall.sh: %s\n' "$*" >&2; exit 1; }
have() { rpm -q "$@" >/dev/null 2>&1; }

[ "$EUID" -ne 0 ] || die "run it as your own user, without sudo; it asks for your password when it needs it"
command -v dnf >/dev/null || die "this script is for Fedora; docs/SETUP.md lists the steps for doing it by hand"

say "1/6 System packages"
packages=(intel-npu-driver intel-npu-compiler openvino openvino-plugins python3-openvino intel-compute-runtime
          python3-opencv python3-numpy python3-setuptools v4l-utils curl unzip)
# without optional packages: with them it is 1 GB more to download (Fedora's OpenVINO needs all of PyTorch either way)
have "${packages[@]}" || sudo dnf install -y --setopt=install_weak_deps=False "${packages[@]}"
# A newer NPU driver can't compile with OpenVINO 2025.1's compiler, so hold it at the version that can.
if [[ $(rpm -q --qf '%{VERSION}' openvino) == 2025.1.* ]]; then
    driver=intel-npu-driver-1.16.0
    have "$driver" || sudo dnf downgrade -y "$driver"
    dnf versionlock list 2>/dev/null | grep -q intel-npu-driver || sudo dnf versionlock add intel-npu-driver
fi

say "2/6 Virtual camera"
if ! have akmod-v4l2loopback; then
    have rpmfusion-free-release ||
        sudo dnf install -y "https://download1.rpmfusion.org/free/fedora/rpmfusion-free-release-$(rpm -E %fedora).noarch.rpm"
    sudo dnf install -y akmod-v4l2loopback
fi
if ! grep -rqs '^options v4l2loopback' /etc/modprobe.d; then
    echo 'options v4l2loopback devices=1 video_nr=10 card_label="Sepia Cam" exclusive_caps=1' |
        sudo tee /etc/modprobe.d/v4l2loopback.conf
fi
grep -rqsx v4l2loopback /etc/modules-load.d || echo v4l2loopback | sudo tee /etc/modules-load.d/v4l2loopback.conf
if [ ! -e /dev/video10 ]; then
    sudo akmods || true  # builds the module now instead of at the next boot
    sudo modprobe v4l2loopback || die "the v4l2loopback module didn't load. Restart the laptop and run this again.
With Secure Boot on, the module also has to be signed: see /usr/share/doc/akmods/README.secureboot"
    sleep 1
    [ -e /dev/video10 ] || die "v4l2loopback is loaded, but without /dev/video10. Your own options in /etc/modprobe.d need
video_nr=10 and exclusive_caps=1 (docs/SETUP.md, step 4)"
fi

say "3/6 Sepia"
venv=~/.local/share/sepia/venv
[ -x $venv/bin/pip ] || python3 -m venv --system-site-packages $venv
$venv/bin/pip install -q --disable-pip-version-check --no-build-isolation -e .
mkdir -p ~/.local/bin
ln -sfn $venv/bin/sepiactl ~/.local/bin/sepiactl

say "4/6 Models"
fetch() {  # url, file, sha256
    curl -fL --progress-bar -o "$2.part" "$1"
    echo "$3  $2.part" | sha256sum -c --quiet || die "the download of $1 is damaged or has changed"
    mv "$2.part" "$2"
}
mkdir -p models/pp_humanseg_v2_lite
[ -f models/selfie_multiclass_256x256.tflite ] || fetch \
    https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite \
    models/selfie_multiclass_256x256.tflite c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0
if [ ! -f models/pp_humanseg_v2_lite/model.bin ]; then  # from Paddle's format to OpenVINO's, once
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    fetch https://paddleseg.bj.bcebos.com/dygraph/pp_humanseg_v2/portrait_pp_humansegv2_lite_256x144_smaller/portrait_pp_humansegv2_lite_256x144_inference_model_with_softmax.zip \
        "$tmp/model.zip" d7b6835ce8faec098d8286a53d91eed8ad22186fae9322acc653d0a0943d4b1b
    unzip -qj "$tmp/model.zip" '*/model.pdmodel' '*/model.pdiparams' -d "$tmp"
    # Fedora's Paddle reader uses protobuf without linking to it, so load protobuf first (docs/SETUP.md, step 8)
    protobuf=$(ls /usr/lib64/libprotobuf.so.[0-9]* | head -1)
    LD_PRELOAD=$protobuf $venv/bin/python - "$tmp/model.pdmodel" models/pp_humanseg_v2_lite/model.xml <<'PY'
import sys
import openvino as ov
m = ov.Core().read_model(sys.argv[1])
m.reshape([1, 3, 144, 256])
ov.save_model(m, sys.argv[2])
PY
fi

say "5/6 Background service"
install -Dm644 systemd/sepiad.service ~/.config/systemd/user/sepiad.service
systemctl --user daemon-reload
if systemctl --user is-active -q sepiad; then
    systemctl --user restart sepiad
else
    ~/.local/bin/sepiactl on
fi

say "6/6 Quick Settings tile"
uuid=sepia@rirzoo
if command -v gnome-shell >/dev/null; then
    mkdir -p ~/.local/share/gnome-shell/extensions
    ln -sfn "$PWD/extension/$uuid" ~/.local/share/gnome-shell/extensions/$uuid
    enabled=$(gsettings get org.gnome.shell enabled-extensions)
    [[ $enabled == *"'$uuid'"* ]] || gsettings set org.gnome.shell enabled-extensions \
        "$(python3 -c 'import ast, sys; print(ast.literal_eval(sys.argv[1].removeprefix("@as ")) + [sys.argv[2]])' "$enabled" $uuid)"
    echo "Log out and back in once, and the Sepia Cam tile is in Quick Settings."
else
    echo "No GNOME Shell here, so no tile. sepiactl does the same from a terminal."
fi

say "Done"
$venv/bin/python - <<'PY'
import openvino as ov
from sepiacam.sepiad import find_camera
print("Webcam:", find_camera() or "none found that offers MJPG")
devices = ov.Core().available_devices
print("NPU:   ", "ready" if "NPU" in devices else f"not found (OpenVINO sees {', '.join(devices)}). sepiad needs it to start.")
PY
echo 'Pick "Sepia Cam" as the camera in your apps. Keep this folder: Sepia runs from it.'
