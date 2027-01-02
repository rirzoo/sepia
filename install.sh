#!/bin/bash
# Installs Sepia on Fedora or Ubuntu 26.04 (experimental), or updates it: run it again after a git pull. Steps that are
# already done are skipped, and sudo is used only for the system packages, the NPU driver and the virtual camera.
# docs/SETUP.md explains each step.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
die() { printf '\ninstall.sh: %s\n' "$*" >&2; exit 1; }
fetch() {  # url, file, sha256
    curl -fL --progress-bar -o "$2.part" "$1"
    echo "$3  $2.part" | sha256sum -c --quiet || die "the download of $1 is damaged or has changed"
    mv "$2.part" "$2"
}

[ "$EUID" -ne 0 ] || die "run it as your own user, without sudo; it asks for your password when it needs it"
. /etc/os-release
case "$ID $VERSION_ID" in
    fedora\ *)
        have() { rpm -q "$@" >/dev/null 2>&1; }
        loopback=akmod-v4l2loopback ;;
    "ubuntu 26.04")
        have() { [ "$(dpkg-query -W -f '${db:Status-Status}\n' "$@" 2>/dev/null | grep -cx installed)" -eq $# ]; }
        loopback=v4l2loopback-dkms ;;
    *) die "this script is for Fedora and Ubuntu 26.04; docs/SETUP.md lists the steps for doing it by hand" ;;
esac
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

say "1/6 System packages"
if [ "$ID" = fedora ]; then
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
else
    packages=(python3-venv python3-setuptools python3-numpy python3-opencv libze1 v4l-utils curl ca-certificates unzip)
    have "${packages[@]}" || { sudo apt-get update; sudo apt-get install -y --no-install-recommends "${packages[@]}"; }
    # Ubuntu has no NPU driver, so it comes from Intel. 1.16.0 is the newest that runs both models (docs/BENCHMARK.md).
    if [[ $(dpkg-query -W -f '${Version} ' intel-level-zero-npu intel-driver-compiler-npu 2>/dev/null) != 1.16.0.*\ 1.16.0.* ]]; then
        url=https://github.com/intel/linux-npu-driver/releases/download/v1.16.0
        build=1.16.0.20250328-14132024782_ubuntu24.04_amd64.deb
        fetch $url/intel-level-zero-npu_$build "$tmp/driver.deb" ee7a006bada1d16664c311a53abb4a22df054b9081a429cd3063cc31bbdcb1ce
        fetch $url/intel-driver-compiler-npu_$build "$tmp/compiler.deb" d121a06aa9138c02f765f99b346030a01a49e35048f8e699719595fddd1bfc6d
        chmod 755 "$tmp"  # lets apt's own user read the files
        sudo apt-get install -y --allow-downgrades "$tmp/driver.deb" "$tmp/compiler.deb"
    fi
fi

say "2/6 Virtual camera"
if ! have $loopback; then
    if [ "$ID" = fedora ]; then
        have rpmfusion-free-release ||
            sudo dnf install -y "https://download1.rpmfusion.org/free/fedora/rpmfusion-free-release-$(rpm -E %fedora).noarch.rpm"
        sudo dnf install -y $loopback
    else
        sudo apt-get install -y "linux-headers-$(uname -r)" $loopback
    fi
fi
if ! grep -rqs '^options v4l2loopback' /etc/modprobe.d; then
    echo 'options v4l2loopback devices=1 video_nr=10 card_label="Sepia Cam" exclusive_caps=1' |
        sudo tee /etc/modprobe.d/v4l2loopback.conf
fi
grep -rqsx v4l2loopback /etc/modules-load.d || echo v4l2loopback | sudo tee /etc/modules-load.d/v4l2loopback.conf
if [ ! -e /dev/video10 ]; then
    if [ "$ID" = fedora ]; then sudo akmods || true; fi  # builds the module now; on Ubuntu, dkms already has
    sudo modprobe v4l2loopback || die "the v4l2loopback module didn't load. Restart the laptop and run this again.
With Secure Boot on, the module's key also has to be enrolled: see /usr/share/doc/akmods/README.secureboot on Fedora,
or run sudo update-secureboot-policy --enroll-key on Ubuntu"
    sleep 1
    [ -e /dev/video10 ] || die "v4l2loopback is loaded, but without /dev/video10. Your own options in /etc/modprobe.d need
video_nr=10 and exclusive_caps=1 (docs/SETUP.md, step 4)"
fi

say "3/6 Sepia"
venv=~/.local/share/sepia/venv
[ -x $venv/bin/pip ] || python3 -m venv --system-site-packages $venv
pip=($venv/bin/pip install -q --disable-pip-version-check)
"${pip[@]}" --no-build-isolation -e .
[ "$ID" = fedora ] || "${pip[@]}" openvino==2026.5.1  # Ubuntu doesn't package it
mkdir -p ~/.local/bin
ln -sfn $venv/bin/sepiactl ~/.local/bin/sepiactl

say "4/6 Models"
mkdir -p models/pp_humanseg_v2_lite
[ -f models/selfie_multiclass_256x256.tflite ] || fetch \
    https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite \
    models/selfie_multiclass_256x256.tflite c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0
if [ ! -f models/pp_humanseg_v2_lite/model.bin ]; then  # from Paddle's format to OpenVINO's, once
    fetch https://paddleseg.bj.bcebos.com/dygraph/pp_humanseg_v2/portrait_pp_humansegv2_lite_256x144_smaller/portrait_pp_humansegv2_lite_256x144_inference_model_with_softmax.zip \
        "$tmp/model.zip" d7b6835ce8faec098d8286a53d91eed8ad22186fae9322acc653d0a0943d4b1b
    unzip -qj "$tmp/model.zip" '*/model.pdmodel' '*/model.pdiparams' -d "$tmp"
    # Fedora's Paddle reader uses protobuf without linking to it, so load protobuf first (docs/SETUP.md, step 8)
    protobuf=
    if [ "$ID" = fedora ]; then protobuf=$(ls /usr/lib64/libprotobuf.so.[0-9]* | head -1); fi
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
