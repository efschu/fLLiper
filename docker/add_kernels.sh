#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# docker/add_kernels.sh <image> <new image> [<REV>]
#
# The first start of a model compiles the kernels that depend on it (FlashInfer, jit_kernel, Triton) into volumes that its start command creates. Start every model once with <image>,
# then run this: <new image> is <image> with these kernels in it, and whoever starts that one need not wait for them.
# <REV> is what you put for REV in the start command of the 27B (docs/flliper/quickstart.md); without it this takes the only set there is.
# STARTED=<image>: the models were started with that one, an earlier image. What is still the same in <image> is taken over, by the content of its sources.
# <new image> gets its name only when every model was started and none of FlashInfer's and torch's kernels would be compiled again. To leave a model out: WITHOUT="27b qwen3.8-flash-next".
# If you did start one and have removed its container, say so: SEEN="deepseek-v4.1-flash". The names are 27b and those of scripts/serve without the .sh.
set -euo pipefail
{ [ $# = 2 ] || [ $# = 3 ]; } || { sed -n '3,10s/^# \{0,1\}//p' "$0" >&2; exit 2; }
root=$(cd "$(dirname "$0")/.." && pwd)
started=${STARTED:-$1}; docker image inspect "$1" >/dev/null; id=$(docker image inspect -f '{{.Id}}' "$started"); id=${id#sha256:}; id=${id:0:12}                    # the names of common.sh, kernels()
vols=() folders="flashinfer torch_extensions tvm-ffi tilelang cute-dsl triton-pictures torch/kernels flliper-formhp-graph-lib flliper_v100"          # what is looked for below /root/.cache
for k in kernels triton; do if docker volume inspect "flliper-$k-$id" >/dev/null 2>&1; then vols+=(-v "flliper-$k-$id:/$k/$id:ro"); fi; done
# These models share their two volumes, so what is in them does not say which of the models has been started. The containers do, as long as nobody has removed them
used=$(docker ps -a --filter "volume=flliper-kernels-$id" --format '{{.Names}}'); unseen= all=" 27b"
without() { [[ " ${WITHOUT:-} " == *" $1 "* ]]; }; seen() { [[ " ${SEEN:-} " == *" $1 "* ]] || without "$1"; }
for f in "$root"/scripts/serve/*.sh; do n=$(sed -n 's/^NAME=${NAME:-\(.*\)}$/\1/p' "$f"); [ -n "$n" ] || continue; m=$(basename "$f" .sh); all+=" $m"; grep -qxF -- "$n" <<<"$used" || seen "$m" || unseen+=" $m"; done
for m in ${WITHOUT:-} ${SEEN:-}; do [[ "$all " == *" $m "* ]] || { echo "$m is no model. WITHOUT and SEEN take:$all" >&2; exit 2; }; done
# The 27B is started by a command in the guide. It has volumes of its own, one for every folder, and their names are read out of that command: they stand in one place only
if ! without 27b; then
  guide=docs/flliper/quickstart.md
  mapfile -t its < <(sed -nE 's/^ *-v (flliper-27b-[a-z0-9-]*)\$REV([a-z0-9-]*):(\/root\/[^ :]+).*/\1 \2 \3/p' "$root/$guide")
  [ ${#its[@]} -gt 0 ] && [ ${#its[@]} = "$(grep -c '^ *-v flliper-27b-' "$root/$guide")" ] ||
    { echo "$guide names no volumes for the kernels of the 27B, or one that is not understood here: nothing is built. WITHOUT=27b leaves it out" >&2; exit 1; }
  read -r head tail _ <<<"${its[0]}"
  mapfile -t revs < <(docker volume ls -q | sed -nE "s/^$head(.+)$tail\$/\1/p" | sort)
  rev=${3:-}
  [ ${#vols[@]} -gt 0 ] || [ ${#revs[@]} -gt 0 ] || { echo "there is no volume flliper-kernels-$id and none of the 27B: nothing was started with $started yet" >&2; exit 1; }
  if [ ${#revs[@]} = 0 ]; then echo "NOTHING OF THE 27B: there is no volume $head<REV>$tail, so it was never started with the command in $guide. Start it once, or leave it out: WITHOUT=27b $0 $1 $2" >&2; exit 1; fi
  if [ -z "$rev" ]; then
    [ ${#revs[@]} = 1 ] || { echo "there are ${#revs[@]} sets of kernels of the 27B: ${revs[*]}. Say which one is of $1: $0 $1 $2 <REV>" >&2; exit 1; }
    rev=${revs[0]}
  fi
  for x in "${its[@]}"; do
    read -r head tail to <<<"$x"
    docker volume inspect "$head$rev$tail" >/dev/null 2>&1 || { echo "there is no volume $head$rev$tail. REV of the 27B can be: ${revs[*]}" >&2; exit 1; }
    if [ "$to" = /root/.triton ]; then to=/triton/27b; elif [[ " $folders " == *" ${to#/root/.cache/} "* ]]; then to=/kernels/27b/${to#/root/.cache/}
    else echo "$guide puts $head\$REV$tail into $to, where no kernels are looked for: nothing is built" >&2; exit 1; fi
    vols+=(-v "$head$rev$tail:$to:ro")
  done
  [ -n "$(docker ps -a --filter "volume=$head$rev$tail" --filter "ancestor=$started" --format '{{.Names}}')" ] || seen 27b || unseen+=" 27b"
fi
[ ${#vols[@]} -gt 0 ] || { echo "there is no volume flliper-kernels-$id: nothing was started with $started yet" >&2; exit 1; }
[ -z "$unseen" ] || { echo "NOT SEEN:$unseen. No container of theirs that was started with $started has used these volumes, so their kernels may be missing, or be those of another image: nothing is built. Start them once. If you did and have removed the containers: SEEN=\"${unseen# }\". To do without: WITHOUT=\"${unseen# }\"" >&2; exit 1; }
new=$(mktemp -d); trap 'rm -r "$new"; rm -f "$new".*' EXIT
# Only what is compiled: these folders hold nothing else. With their times, ninja goes by them. A folder that is one module comes whole from one start; where every file is a library of its own, whatever
# any start has compiled is taken. A module without its library or its mark was cut short and stays behind, and so does the one that is compiled from the driver source of whoever starts the server
# (barlink_bar1_dmabuf_ext): another driver, other headers
# Of a kernel of Triton only the machine code and its description are taken. The stages before them are five times as large; a start that finds them reads them all and uses none of them, one that does not
# find them compiles nothing (Triton 3.6.0, CacheManager.get_group and CompiledKernel; its own switch for it is TRITON_STORE_BINARY_ONLY)
# The stamp with which the 27B's entrypoint marks a volume as its own (.flliper-stand) stays behind too: in the image it would mark every new volume, and the other code line refuses those
docker run --rm "${vols[@]}" -v "$new":/new --entrypoint bash "$started" -c '
  add() { (cd "$1" 2>/dev/null && find . \( -type f -o -type l \) -printf "%h\n" | sort -u) | while read -r d; do
      [ -n "$(find "$2/$d" -maxdepth 1 ! -type d 2>/dev/null | head -1)" ] && [ -n "$(find "$1/$d" -maxdepth 1 \( -name "*ninja*" -o -name "*.sgl_jit_complete" -o -name "*.cubin" \) | head -1)" ] && continue
      mkdir -p "$2/$d"; find "$1/$d" -maxdepth 1 ! -type d -exec cp -a --update=none -t "$2/$d" {} +; done; }
  # Docker makes the volumes as soon as a start is asked for. One that was refused, for want of the model say, leaves them empty
  for s in $(ls -d /kernels/* /triton/* 2>/dev/null | sed "s#.*/##" | sort -u); do
    find -L /kernels/$s/ /triton/$s/ \( -name "*.cubin" -o -name "*.so" \) 2>/dev/null | grep -q . || { echo "NOTHING OF $([ "$s" = 27b ] && echo "THE 27B" || echo "THE MODELS OF scripts/serve"): the volumes are there and hold no kernel. Nothing is built" >&2; exit 1; }
  done
  mkdir /new/.cache /new/.triton
  for v in /kernels/*; do for d in $1; do add "$v/$d" /new/.cache/$d; done; done
  for v in /triton/*; do add "$v" /new/.triton; done
  for d in /new/.cache/flashinfer/*/*/cached_ops/*/; do ls "$d"*.so >/dev/null 2>&1 || rm -rf "$d"; done
  for d in /new/.cache/tvm-ffi/*/; do [ -e "$d.sgl_jit_complete" ] || rm -rf "$d"; done
  find /new/.triton /new/.cache/triton-pictures -type f \( -name "*.source" -o -name "*.ttir" -o -name "*.ttgir" -o -name "*.llir" -o -name "*.ptx" \) -delete 2>/dev/null || true
  rm -rf /new/.cache/flliper_v100/nv-compute-cache /new/.cache/torch_extensions/*/barlink_bar1_dmabuf_ext; find /new/ -name ".*-stand" -delete; chmod 755 /new; chown -R "$0" /new' "$(id -u)" "$folders"
# Nothing of this computer goes along. The record beside a compiled module names the machine that compiled it, a field nobody reads. Then everything is searched, the compiled files too, for the
# machine's name, the numbers of its cards and the home folder
find "$new" -name sgl_jit_provenance.json -exec sed -i 's/"host": "[^"]*"/"host": ""/' {} +
find "$new" -name '*.log' ! -name '.*' -delete
{ uname -n; echo "$HOME"; nvidia-smi -q 2>/dev/null | sed -n 's/^ *\(GPU UUID\|Serial Number\|GPU PDI\) *: *//p'; } | grep -vx '/root\|localhost.*' | grep '.....' | sort -u >"$new.own" || true
if grep -rlawFf "$new.own" "$new" >&2; then echo "these files name this computer, its cards or your home folder: nothing is built" >&2; exit 1; fi
# Whether FlashInfer's and torch's kernels still hold, ninja decides at every start, by the time of their sources, and in a newer image all of these are younger. kernel_times.py compares what is in them:
# where it is the same, the kernel gets a time that says so, and where it is not, nothing is built. The finished image is asked once more, ninja itself, before it gets its name.
# The other kernels are found by a name that carries a checksum of their source. One from an old source is never used, and nobody says so here
in_image() { local image=$1; shift; docker run --rm --network none -v "$new":/new -v "$new.sums":/sums -v "$root/docker/kernel_times.py":/kernel_times.py:ro --entrypoint python3 "$image" /kernel_times.py "$@"; }
no() { echo "$2 is not made: the first start of $1 would compile the kernels named above again. Start their models once with $1 and take those" >&2; exit 1; }
: >"$new.sums"; found=$(in_image "$started" sums /new/.cache /root/.cache); printf '%s' "$found" >"$new.sums"
in_image "$1" stamp /new/.cache /root/.cache /sums || no "$@"
printf 'FROM %s\nCOPY . /root/\n' "$1" >"$new.Dockerfile"; made=$(docker build -q -f "$new.Dockerfile" "$new")
in_image "$made" check /root/.cache || { docker rmi "$made" >/dev/null; no "$@"; }
docker tag "$made" "$2"
# What is in it, and what is not: a model that is missing here compiles for minutes at its first start, and nothing else would say so
count() { find "$new/.triton" "$new/.cache/triton-pictures" -name '*.cubin' 2>/dev/null | wc -l; }
echo "$2 has $(count) kernels of Triton and $(find "$new/.cache" -name '*.so' | wc -l) libraries, $(du -sh "$new" | cut -f1)$(without 27b || echo ", those of the 27B from the set $rev")"
[ -z "${WITHOUT:-}" ] || echo "NOT IN IT, or not all of them: the kernels of $WITHOUT (WITHOUT)" >&2
