#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
build_root="$PWD/build/release-cross"
zig=$(python3 -c 'from pathlib import Path; import ziglang; print(Path(ziglang.__file__).with_name("zig"))')

mkdir -p "$build_root"
printf '#!/usr/bin/env bash\nexec %q ar "$@"\n' "$zig" > "$build_root/zig-ar"
printf '#!/usr/bin/env bash\nexec %q ranlib "$@"\n' "$zig" > "$build_root/zig-ranlib"
chmod +x "$build_root/zig-ar" "$build_root/zig-ranlib"

build_target() {
    local platform=$1 system=$2 processor=$3 target=$4
    shift 4
    local build_dir="$build_root/$platform"

    cmake --preset release -B "$build_dir" \
        -DBUILD_TESTING=OFF \
        -DCMAKE_SYSTEM_NAME="$system" \
        -DCMAKE_SYSTEM_PROCESSOR="$processor" \
        "-DCMAKE_C_COMPILER=$zig;cc;-target;$target" \
        "-DCMAKE_CXX_COMPILER=$zig;c++;-target;$target" \
        -DCMAKE_AR="$build_root/zig-ar" \
        -DCMAKE_RANLIB="$build_root/zig-ranlib" \
        -DCMAKE_CXX_COMPILER_AR="$build_root/zig-ar" \
        -DCMAKE_CXX_COMPILER_RANLIB="$build_root/zig-ranlib" \
        -DFETCHCONTENT_BASE_DIR="$build_root/deps" "$@"
    cmake --build "$build_dir" --parallel 3
    cmake --install "$build_dir" --prefix "$PWD/bin/$platform"
}

build_target linux-x64 Linux x86_64 x86_64-linux-gnu.2.28 "$@"
build_target linux-arm64 Linux aarch64 aarch64-linux-gnu.2.28 "$@"
build_target windows-x64 Windows x86_64 x86_64-windows-gnu "$@"
build_target windows-arm64 Windows aarch64 aarch64-windows-gnu "$@"
build_target macos-x64 Darwin x86_64 x86_64-macos.11.0 "$@"
build_target macos-arm64 Darwin arm64 aarch64-macos.11.0 "$@"
