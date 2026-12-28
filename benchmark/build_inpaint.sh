#!/usr/bin/env bash
# Ubuntu 24.04: libceres-dev libopencv-core-dev libopencv-imgproc-dev.
set -euo pipefail
script=$(realpath "$(dirname "$0")")
dir=${1:?provide a working directory for the upstream sources and binary}
mkdir -p "$dir"
cd "$dir"
base=https://raw.githubusercontent.com/ScrollPrize/villa/c82f1a99488f2143cff24b4feeeb8143bcfa3f22/volume-cartographer
for file in core/src/InpaintSurface.cpp core/include/vc/core/util/InpaintSurface.hpp; do
    mkdir -p "$(dirname "$file")"
    if [[ ! -f $file ]]; then
        curl --retry 3 -fsSL "$base/$file" -o "$file"
    fi
done
sha256sum -c <<'SUMS'
098cc3f740eb9da327713fb226d2ed8e5c61ebf0100f875e3db165b587b7e376  core/src/InpaintSurface.cpp
cd3e9812d0858eb04b46f1b2bbcb4a02f0a917bad30994c12c24695253dcc008  core/include/vc/core/util/InpaintSurface.hpp
SUMS
prefix=${PREFIX:-/usr}
lib=$prefix/lib/$(c++ -dumpmachine)
c++ -std=c++17 -O3 -Icore/include -I"$prefix/include" -I"$prefix/include/eigen3" \
    -I"$prefix/include/opencv4" "$script/inpaint.cpp" core/src/InpaintSurface.cpp \
    -L"$lib" -Wl,-rpath-link,"$lib" -lceres -lopencv_imgproc -lopencv_core -lglog -lgflags \
    -o inpaint
