# Source from the Wave 6 directory.
export TMPDIR="$PWD/.build" CUDA_CACHE_PATH="$PWD/.build/cuda-cache" PYTHONDONTWRITEBYTECODE=1
driver=$(awk '/Kernel Module/{print $10}' /proc/driver/nvidia/version)
driver_dir="$HOME/.local/share/flatpak/runtime/org.freedesktop.Platform.GL.nvidia-${driver//./-}/x86_64/1.4/active/files/lib"
if [[ -e "$driver_dir/libcuda.so.1" ]]; then export LD_LIBRARY_PATH="$driver_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
