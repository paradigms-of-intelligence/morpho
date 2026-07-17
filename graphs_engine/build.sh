# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -e

if command -v clang >/dev/null 2>&1 && clang --target=wasm32-freestanding -DWASM \
    -nostdlib -O3 -msimd128 -Wl,--no-entry -Wl,--strip-all \
    -o main.wasm src/main.c; then
    :
else
    FLAGS="-target wasm32-freestanding -DWASM -fno-entry -mcpu bleeding_edge --stack 65536 -O ReleaseSmall"
    zig build-exe src/main.c $FLAGS
fi
ls -lh *.wasm
