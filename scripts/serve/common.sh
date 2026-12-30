# shellcheck shell=bash
# SPDX-License-Identifier: Apache-2.0
# What the start commands in this folder share. Sourced, not started: it finds the cards, looks at the host and collects the docker command in `args`.
# Whatever keeps the server from starting is collected as well and said at once, in plain words, before anything is started. What only makes it slower is a note.

ROOT=${HOST_ROOT:-}                       # the tests put a /sys, /proc and /dev of their own below a directory
HERE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
V100_DOC=docs/flliper/v100_driver.md      # how the second driver is built and installed
args=() PROBLEMS=() FOLDERS=() ALL=() TAKEN=() V100=()

bad() { PROBLEMS+=("$*"); }
note() { echo "note: $*" >&2; }
vol() { args+=(-v "$1"); }
env_() { args+=(-e "$1"); }
keep() { FOLDERS+=("$DATA_DIR/$1"); vol "$DATA_DIR/$1:$2"; }                       # a folder below DATA_DIR that outlives the container
need_file() { [ -s "$1" ] || bad "missing: $1 ($2)"; }

# where the conversations go on the disk: into one folder with those of the other models, POT_DIR. There they share one limit, and what was not used for the longest time goes first, whichever model it is of. Nobody has to name it: it lies
# beside DATA_DIR. With POT_DIR="" each model has its own below DATA_DIR, up to DISK_GIB. So it stays where they lie there since an earlier start, and where no folder can be made beside it
# (What was moved aside or withdrawn stays there for good and holds nobody up: only what join_pot.py would move counts)
stores_in() {
  local d
  for d in "$1"/*/; do
    case $d in *.replaced-* | *.revoked*) continue ;; esac
    if grep -qs '"model_' "${d}L3_IDENTITY.json" || compgen -G "${d}L3_SUFFIXES*.json" >/dev/null || { compgen -G "${d}kv/??/*.p*" && compgen -G "${d}st/*.s*"; } >/dev/null; then return 0; fi
  done
  return 1
}
choose_pot() {
  local beside old=
  [ -z "${POT_DIR+x}" ] && [ -n "${DATA_DIR:-}" ] || return 0
  beside=$(dirname "$DATA_DIR")/flliper-conversations
  if stores_in "$DATA_DIR/l3"; then old=$DATA_DIR/l3; fi
  if [ -n "$old" ]; then
    note "the conversations of earlier starts lie in $old and stay there, up to DISK_GIB=$DISK_GIB for this model alone. For one limit for all models stop the servers and call, once: sudo python3 $HERE/join_pot.py --join $beside $old"
  elif [ "${DRY:-0}" = 1 ] || { mkdir -p "$DATA_DIR" && [ "$(stat -c %d "$(dirname "$DATA_DIR")")" = "$(stat -c %d "$DATA_DIR")" ] && mkdir -p "$beside" && [ -w "$beside" ]; } 2>/dev/null; then POT_DIR=$beside
  else note "$beside cannot be made or written, or DATA_DIR is a disk of its own: this model keeps its conversations for itself, up to DISK_GIB=$DISK_GIB. For one limit for all models name a folder: POT_DIR=..."; fi
}
conversations() {
  if [ -z "${POT_DIR:-}" ]; then keep l3 /var/lib/htsglang/l3; return; fi
  FOLDERS+=("$POT_DIR"); vol "$POT_DIR:/var/lib/htsglang/l3"; env_ FLLIPER_L3_POT_GB="${POT_GB:-280}"
}

# A folder or a file given without a leading slash lies below the folder the script was started from. Docker would take "models/x" for the name of a volume and refuse it, and make a new, empty volume of "x"
absolute() { local n; for n in "$@"; do case ${!n:-} in "" | /*) ;; *) printf -v "$n" %s "$(realpath -ms -- "${!n}")" ;; esac; done; }
absolute MODEL_DIR DRAFT_DIR ENGRAM_DIR GGUF_DIR DATA_DIR POT_DIR PROJECTION_DIR PICTURES_DIR VISION_FILE MTP_FILE V100_DRIVER NV_SOURCE

# The image brings its kernels compiled. Docker fills a new volume with a name from the image, a folder of the host would hide them; what this machine still compiles goes there too and outlives the
# container. Another image gets volumes of its own
kernels() {
  local id
  id=$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null) || id=
  id=${id#sha256:}; id=${id:0:12}
  vol "flliper-kernels-${id:-new}:/root/.cache"; vol "flliper-triton-${id:-new}:/root/.triton"
  env_ TILELANG_CACHE_DIR=/root/.cache/tilelang       # TileLang keeps its kernels in /root/.tilelang otherwise, and there they go with the container: every start of Qwen3.8-Flash-Next compiled four anew, 24 s
  env_ FLLIPER_BARLINK_BUILD_WINDOW_CAP_S=7200        # so long the others wait for a card whose process compiles: a first start without kernels in the image takes its time. It only ends a hang
  env_ FLLIPER_JIT_COLD_BUILD_TIMEOUT_MULT=400        # a wait on a card is stretched by this factor meanwhile, up to the line above
}

# counted_experts <name>: which experts are asked for most. The server counts it into this file, and the next start places them by it: how many of a layer lie on the RTX 5090 stays as planned until the
# server ends, the exchange between the cards only decides which. The first start has nothing of its own to go by. It gets the count beside this script (counts/<name>.json: the answers to the questions a
# release is tested with, no more than a number per layer and expert), and the server keeps that one until it has counted as much itself. A count that does not fit the model it names and does without
FIRST_COUNT=
counted_experts() {
  local f
  f=$HERE/counts/$1.json
  if [ ! -s "${DATA_DIR:-}/state/formhp-heat-decode.json" ]; then
    [ -n "${DATA_DIR:-}" ] && [ -s "$f" ] && [ -s "$f.meta.json" ] || return 0
    FIRST_COUNT=$f
  fi
  env_ FLLIPER_FORMHP_HEAT_PRIOR=/var/lib/htsglang/evidence/formhp-heat-decode.json
}

# the same model a second time with some directions taken out (PROJECTION_DIR). Docker makes a folder that is not there, an empty one: the server then ends for want of the manifest
projection() {
  [ -n "$PROJECTION_DIR" ] || return 0
  need_file "$PROJECTION_DIR/manifest.json" 'PROJECTION_DIR is the folder it lies in; or PROJECTION_DIR="": the model alone'
  vol "$PROJECTION_DIR:/proj:ro"; env_ FLLIPER_PROJECTION_MANIFEST=/proj/manifest.json
}

# need <VARIABLE> <what it is>: from here on it is empty where nobody set it, so what reads it further down does not end the script in front of the list of what is missing
need() { [ -n "${!1:-}" ] || { bad "$1 is not set: $2"; printf -v "$1" %s ""; }; }

# ---- the cards ---------------------------------------------------------------------------------------------------------------------------------------------

# every card of the running driver, in PCI order, as "address,uuid,MiB,MiB in use,name"
read_cards() {
  local line a
  command -v nvidia-smi >/dev/null || { bad "nvidia-smi is not here: this machine has no NVIDIA driver"; return 0; }
  while IFS= read -r line; do a=${line%%,*}; a=${a: -12}; ALL+=("${a,,},${line#*,}"); done < <(
    nvidia-smi --query-gpu=pci.bus_id,uuid,memory.total,memory.used,name --format=csv,noheader,nounits | sed 's/ *, */,/g' | sort)
  ((${#ALL[@]})) || bad "nvidia-smi names no card"
}

# want <name> <least MiB> <how many>: takes them in PCI order. GPUS="<PCI address or UUID>,..." leaves only those to choose from
want() {
  local name=$1 least=$2 many=$3 got=0 small="" line a u total used n
  for line in "${ALL[@]}"; do
    IFS=, read -r a u total used n <<<"$line"
    [[ $n == *"$name" ]] || continue
    [ -z "${GPUS:-}" ] || [[ ",$GPUS," == *",$a,"* || ",$GPUS," == *",$u,"* ]] || continue
    ((total >= least)) || { small+="; the one at $a has $total MiB"; continue; }
    ((got < many)) || { note "the $n at $a stays free, this start takes $many (GPUS= names others)"; continue; }
    ((used < 2000)) || note "$used MiB of the $n at $a are in use already: should the memory not suffice, end that program"
    TAKEN+=("$a,$u"); got=$((got + 1))
  done
  ((got == many)) || bad "this start needs $many x $name with $((least / 1000)) GB and found $got$small"
}

# the taken cards by UUID. For CUDA the order counts: the first one is rank 0, the card that computes the attention, wherever it sits. For docker's --gpus it does not:
# it only leaves whatever else sits in the machine out of the container
card_order() { local c out=""; for c in "${TAKEN[@]}"; do out+=",${c#*,}"; done; echo "${out#,}"; }
card_list() { echo "\"device=$(card_order)\""; }

# link <address> <share>: GB/s of the card's PCIe link in one direction, times the share of it that copies reach. The lanes count as they are now, the speed is what
# card and slot can do both: an idle card runs it lower
link() {
  local d=$ROOT/sys/bus/pci/devices/$1 up lanes
  up=$(dirname "$(readlink -f "$d")"); lanes=$(cat "$d/current_link_width" 2>/dev/null) || lanes=0
  { cat "$d/max_link_speed" "$up/max_link_speed" 2>/dev/null || true; } | awk -v lanes="$lanes" -v share="$2" '
    $1 + 0 > 0 && (!low || $1 + 0 < low) { low = $1 + 0 }
    END { printf "%.2f", low / 8 * (low > 5 ? 128 / 130 : 0.8) * lanes * share }'
}

# the partner cards as the server wants them, in the order of their ranks: the two RTX 3080, then the V100 cards there are. The share of a pass a card gets goes by its link: 65 % of what the link of
# a 3080 carries is what a copy from card to card was measured at; the start measures the links of the V100 cards itself and puts its figure in place of this one. v100a is the one with the faster link
partner_cards() {
  local i out=""
  for i in 1 2; do [ -z "${TAKEN[i]:-}" ] || out+=";name=3080$([ $i = 1 ] && echo a || echo b),link=$(link "${TAKEN[i]%,*}" 0.65),prefill=1"; done
  for i in "${!V100[@]}"; do
    out+=";name=v100$([ "$i" = 0 ] && echo a || echo b),kernel=sm70_nvfp4_fp16,dtype=fp16,link=$(link "${V100[i]}" 0.8),prefill=1,pull=0,lane_d=0,swaps=1,vram=16144,bdf=${V100[i]}"
  done
  echo "${out#;}"
}

# want_v100 <how many>: Tesla V100 cards, the one with the fastest link first (V100). They live under a driver of their own, nvidia-smi does not know them
want_v100() {
  local d a on found=()
  mapfile -t found < <(
    for d in "$ROOT"/sys/bus/pci/devices/*; do
      [ "$(cat "$d/vendor" 2>/dev/null)" = 0x10de ] || continue
      case $(cat "$d/device") in 0x1db[1-8] | 0x1df[56]) echo "$(link "${d##*/}" 1) ${d##*/}" ;; esac
    done | sort -k1,1gr -k2,2)
  for a in "${found[@]}"; do
    a=${a#* }; on=$(basename "$(readlink "$ROOT/sys/bus/pci/devices/$a/driver" 2>/dev/null || echo none)")
    if ((${#V100[@]} == $1)); then note "the V100 at $a stays free, this start takes $1"; continue; fi
    V100+=("$a"); [ "$on" = nvidia_v ] || bad "the V100 at $a runs under the driver '$on', it has to be the second one, nvidia_v ($V100_DOC)"
  done
  ((${#V100[@]} == $1)) || bad "this start needs $1 x Tesla V100 and found ${#V100[@]}"
}

# the V100 cards inside the container: their device files and the part of their driver that programs use (V100_DRIVER)
add_v100() {
  local f v pkg module
  for f in "$ROOT"/dev/nvidia_v[0-9]*; do [ -e "$f" ] && args+=(--device "${f#"$ROOT"}"); done
  for f in nvidia_vctl nvidia_v-uvm nvidia_v-uvm-tools nvidia_v-caps/nvidia-cap1 nvidia_v-caps/nvidia-cap2; do
    [ -e "$ROOT/dev/$f" ] || bad "/dev/$f is missing: the second driver is not loaded, or not completely ($V100_DOC)"
    args+=(--device "/dev/$f")
  done
  [ -d "$V100_DRIVER" ] || { bad "V100_DRIVER=$V100_DRIVER is not there: the folder of the second driver ($V100_DOC)"; return 0; }
  vol "$V100_DRIVER:/root/nvidia-v580:ro"
  [ -e "$V100_DRIVER/libv/libcuda.so.1" ] || [ -L "$V100_DRIVER/libv/libcuda.so.1" ] || bad "missing: $V100_DRIVER/libv/libcuda.so.1 (a link into the unpacked driver)"
  pkg=$(find "$V100_DRIVER/" -maxdepth 1 -type d -name 'NVIDIA-Linux-x86_64-*' 2>/dev/null | sort | head -n 1)
  [ -n "$pkg" ] || { bad "$V100_DRIVER holds no unpacked driver (NVIDIA-Linux-x86_64-<version>)"; return 0; }
  pkg=${pkg##*/}; v=${pkg##*-}; module=$(version_in "$ROOT/proc/driver/nvidia_v/version")
  [ "$v" = "$module" ] || bad "the V100s' driver in $V100_DRIVER is ${v}, the loaded module is ${module:-unknown}: they have to be the same"
  [ "$v" = 580.196.07 ] || { env_ "NVV_C_PKG=/root/nvidia-v580/$pkg"; V100_WORDS=",\"env\":{\"NVV_C_PKG\":\"/root/nvidia-v580/$pkg\"}"; }
}

# the V100 cards as ranks 3 and up; call it after add_v100
v100_ranks() { local i out=""; for i in "${!V100[@]}"; do out+=",{\"tp_rank\":$((i + 3)),\"bdf\":\"${V100[i]}\"${V100_WORDS:-}}"; done; echo "[${out#,}]"; }

# ---- the host ----------------------------------------------------------------------------------------------------------------------------------------------

version_in() { grep -oE '[0-9]{3}\.[0-9]+(\.[0-9]+)?' "$1" 2>/dev/null | head -n 1 || true; }

# The cards copy straight into each other's memory over PCIe. That takes the open driver with this project's patch, a small module beside it and the driver's headers (docs/flliper/rtx_driver.md).
# Where one of them is missing the server sends everything through host memory by itself: slower, but no reason not to start
look_at_copies() {
  local p=$ROOT/proc/driver/nvidia v d why=()
  v=$(version_in "$p/version")
  [ -n "$v" ] || { bad "the NVIDIA driver is not loaded ($p/version)"; return 0; }
  grep -q "Open Kernel Module" "$p/version" || why+=("the driver is the closed kernel module")
  grep -q "RMSmallBarP2PPeerBar1=1" "$p/params" 2>/dev/null || why+=("the nvidia module runs without RMSmallBarP2PPeerBar1=1")
  [ -e "$ROOT/dev/dmabuf_holder" ] || why+=("/dev/dmabuf_holder is missing")
  if [ -z "${NV_SOURCE:-}" ]; then
    # what tools/rtx_driver/install.sh has put there counts most. NVIDIA's package kmod-nvidia-open-dkms has a folder of such a name as well, without the headers the server compiles with
    for d in "$ROOT"/usr/src/*open*"$v" "$ROOT"/opt/*open*"$v" "$ROOT/usr/src/flliper-nvidia-open-$v"; do
      if [ -f "$d/version.mk" ] && [ -d "$d/src/common/sdk/nvidia/inc" ]; then NV_SOURCE=$d; fi
    done
    [ -n "${NV_SOURCE:-}" ] || why+=("the headers of driver $v are not here (NV_SOURCE)")
  else
    for d in kernel-open/common/inc src/common/sdk/nvidia/inc src/nvidia/arch/nvalloc/unix/include; do [ -d "$NV_SOURCE/$d" ] || bad "missing: $NV_SOURCE/$d (NV_SOURCE is not the source of the driver)"; done
    d=$(sed -n 's/^NVIDIA_VERSION *= *//p' "$NV_SOURCE/version.mk" 2>/dev/null || true)
    [ -z "$d" ] || [ "$d" = "$v" ] || bad "NV_SOURCE is the source of driver $d, $v is running: the headers have to be the running one's"
  fi
  if ((${#why[@]})); then
    note "the cards cannot copy straight into each other's memory, everything between them goes through host memory and the server is slower (docs/flliper/rtx_driver.md):$(printf '\n        %s' "${why[@]}")"
    return 0
  fi
  vol "$NV_SOURCE:/opt/nvidia-open-595:ro"; env_ FLLIPER_BARLINK_BAR1_NV_SOURCE=/opt/nvidia-open-595; vol /sys/devices:/sys/devices
  args+=(--device /dev/dmabuf_holder)
}

# look_at_memory <GB>: what the model was measured with. MEMORY, the container's limit, is all of the host's but 8 GB. Too little is no reason not to start
look_at_memory() {
  local have swap
  read -r have swap < <(awk '/^MemTotal:/ { m = $2 } /^SwapTotal:/ { s = $2 } END { printf "%d %d\n", m / 1048576 + 0.5, s / 1048576 + 0.5 }' "$ROOT/proc/meminfo")
  ((have * 100 >= $1 * 95)) || note "this model was measured with $1 GB of memory, here are $have GB: what does not fit is swapped out, answers can stop for seconds"
  ((swap > 0)) || note "there is no swap: if the memory runs out, the kernel ends the server"
  MEMORY=${MEMORY:-$((have > 24 ? have - 8 : 16))g}
}

# look_at_folder <GB> [conversations]: DATA_DIR can be written and has room; where conversations are kept it takes direct writes as well (they go to the disk past the page cache)
# With POT_DIR they are kept there (the server leaves 32 GiB of its disk free)
look_at_folder() {
  local d new=()
  [ "${2:-}" != conversations ] || choose_pot
  if [ "${2:-}" != conversations ] || [ -z "${POT_DIR:-}" ]; then look_into DATA_DIR "$@"; return; fi
  look_into DATA_DIR 1; look_into POT_DIR 35 conversations
  for d in "$POT_DIR"/*/; do [ ! -e "${d}L3_IDENTITY.json" ] || [ -e "${d}L3_HELD" ] || new+=("$d"); done
  [ ${#new[@]} = 0 ] || note "$POT_DIR has conversations of a build before (models: ${#new[@]}). They count, but none of them goes until their model has been started with this build, however old they are. To change that stop the servers and call, once: sudo python3 $HERE/join_pot.py --join $POT_DIR"
}
look_into() {
  local name=$1 dir=${!1:-} free t
  [ -n "$dir" ] && [ "${DRY:-0}" != 1 ] || return 0
  mkdir -p "$dir" 2>/dev/null || { bad "$name=$dir cannot be made"; return 0; }
  t=$dir/.can-write.$$
  if ! (: >"$t") 2>/dev/null; then bad "$name=$dir cannot be written"
  elif [ "${3:-}" = conversations ] && ! dd if=/dev/zero of="$t" bs=4096 count=1 oflag=direct status=none 2>/dev/null; then
    bad "$name=$dir lies on $(stat -f -c %T "$dir"), which takes no direct writes: choose a folder on a local disk (XFS, ext4)"
  fi
  rm -f "$t"
  free=$(df -Pk "$dir" | awk 'NR == 2 { printf "%d", $4 / 1048576 }')
  ((free >= $2)) || note "$name has $free GB free, up to $2 GB will be asked for${3:+: the oldest conversations go early}"
}

# look_at_disk <folder> <what is read there>: for files that are read in small pieces from all over while the server runs. What a folder lies on is looked up through partitions, LVM, RAID and encryption
look_at_disk() {
  local dev kind
  [ -d "$1" ] || return 0
  dev=$(findmnt -nvo SOURCE -T "$1" 2>/dev/null | tail -n 1) || dev=unknown
  kind=$(lsblk -sno TRAN,ROTA "$dev" 2>/dev/null | awk '
    NF == 2 { known++; if ($1 == "virtio") known = -99; else if ($1 != "nvme") other = other " " $1 }        # a virtual machine does not say what its disk lies on
    $NF == 1 { turns = 1 }
    END { print known <= 0 ? "" : turns ? "turns" : other ? "other" other : "nvme" }') || kind=
  case $kind in
    nvme) ;;
    turns) bad "$1 lies on a hard disk ($dev), it has to be an NVMe disk: $2" ;;
    other*) note "$1 lies on an SSD that is no NVMe disk ($dev,${kind#other}), this model was run with an NVMe disk only: $2" ;;
    *) note "it cannot be told what kind of disk $1 lies on ($dev), it should be an NVMe disk: $2" ;;
  esac
}

# A host can keep Docker's containers to some of its cores (system.slice); a slice of its own has them all. CGROUP names one, CGROUP=none (or empty) = Docker's. Not set, the
# server gets one where the host does that, the same for every model, and one line says so and why. A server that gets fewer cores than there are is told so, whoever decided it
look_at_cores() {
  local cg=$ROOT/sys/fs/cgroup all docker some
  all=$(cat "$cg/cpuset.cpus.effective" 2>/dev/null) || all=
  docker=$(cat "$cg/system.slice/cpuset.cpus.effective" 2>/dev/null) || docker=$all
  if [ -z "${CGROUP+set}" ]; then
    CGROUP=
    if [ "$docker" != "$all" ]; then
      CGROUP=flliper.slice
      note "the server runs in a slice of its own, $CGROUP, with all cores: this host keeps Docker's containers to $docker of $all, and the server needs every core. CGROUP=none leaves it with Docker's"
    fi
  fi
  [ "$CGROUP" != none ] || CGROUP=
  some=$docker
  [ -z "$CGROUP" ] || some=$(cat "$cg/$CGROUP/cpuset.cpus.effective" 2>/dev/null) || some=$all            # (a slice nobody has made yet has them all)
  [ "$some" = "$all" ] || note "the server gets the cores $some of $all (${CGROUP:-system.slice}) and needs every one: it is slower. CGROUP=<name>.slice gives it another slice"
}

look_at_docker() {
  [ "${DRY:-0}" != 1 ] || return 0
  command -v docker >/dev/null || { bad "docker is not here"; return 0; }
  docker info >/dev/null 2>&1 || { bad "docker does not answer: is its service running, and may this user use it?"; return 0; }
  command -v nvidia-container-cli >/dev/null || command -v nvidia-ctk >/dev/null || bad "the NVIDIA container toolkit is missing: docker cannot pass the cards on"
  docker image inspect "$IMAGE" >/dev/null 2>&1 || bad "the image $IMAGE is not on this machine: build it in the folder of the repository with  docker build -f docker/Dockerfile --build-arg REVISION=\$(git rev-parse HEAD) -t flliper:0.1 .  (docs/flliper/build_image.md), or name another one with IMAGE="
}

look_at_port() {
  [ "${DRY:-0}" != 1 ] || return 0
  if docker container inspect "$NAME" >/dev/null 2>&1; then bad "there is a container named $NAME already: docker rm $NAME (it must have ended), or another NAME"; fi
  if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then bad "port $PORT is taken: another PORT"; fi
}

# ---- the end -----------------------------------------------------------------------------------------------------------------------------------------------

extras() { local x; for x in ${EXTRA_ENV:-}; do env_ "$x"; done; for x in ${EXTRA_VOLUMES:-}; do vol "$x"; done; }

# names everything that is in the way and ends, or does nothing
stop_if_bad() {
  ((${#PROBLEMS[@]})) || return 0
  { echo "This cannot start yet:"; printf '  - %s\n' "${PROBLEMS[@]}"; echo "How it is set up: $DOC"; } >&2
  exit 2
}

# answer <path>: what the server says to that from where its clients on this machine ask it, HOST and PORT; nothing, if nobody is there
answer() {
  local at=$HOST
  case $at in 0.0.0.0 | "") at=127.0.0.1 ;; esac
  # shellcheck disable=SC2016
  timeout 15 bash -c 'exec 3<>"/dev/tcp/$1/$2" && printf "GET %s HTTP/1.0\r\nHost: %s\r\n\r\n" "$3" "$1" >&3 && cat <&3' answer "$at" "$PORT" "$1" 2>/dev/null | tr -d '\r' || true
}

# until the server answers at its port: "started" is not "there". It ends with the address, or with what is wrong. The container goes on by itself, Ctrl-C ends only the waiting
wait_for_answer() {
  local at=$HOST most=${WAIT_S:-3600} t0=$SECONDS name said=0 runs silent=0
  case $at in 0.0.0.0 | "") at=127.0.0.1 ;; esac
  ((most > 0)) || { echo "$NAME is starting; nobody waits for it here (WAIT_S=0). Whether it is there says http://$at:$PORT/health"; return 0; }
  echo "$NAME is starting, that takes some minutes, a first start longer. docker logs -f $NAME shows what it does; Ctrl-C ends only the waiting here"
  while :; do
    if [[ $(answer /health | head -n 1) == HTTP/*" 200"* ]]; then
      name=$(answer /v1/models | grep -oE '"id": ?"[^"]+"' | head -n 1 | cut -d '"' -f 4) || name=
      [ -z "$name" ] || { echo "server answers at http://$at:$PORT ($name, after $((SECONDS - t0)) s)"; return 0; }
    fi
    runs=$(docker container inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null) || runs=
    if [ -n "$runs" ]; then silent=0; else silent=$((silent + 1)); fi                  # (a busy docker may not answer once: that says nothing about the server)
    if [ "$runs" = false ] || ((silent >= 2)); then
      { echo "ERROR: the server has ended and never answered at http://$at:$PORT. Its last lines (all of them: docker logs $NAME):"; docker logs --tail 20 "$NAME" 2>&1; } >&2
      return 1
    fi
    ((SECONDS - t0 < most)) || { echo "ERROR: no answer at http://$at:$PORT for $most s (WAIT_S). The container still runs, docker logs $NAME says what it does" >&2; return 1; }
    ((SECONDS - t0 < said + 30)) || { said=$((SECONDS - t0)); echo "still starting, $said s"; }
    sleep "${WAIT_STEP_S:-3}"
  done
}

# keep_slice: how much of the slice's memory the host leaves alone when it swaps, SLICE_LOW (nothing, where a script does not say). The models share flliper.slice, and the value outlives a server: every start sets
# its own, or a model would keep the protection of the one before. In a slice somebody else has named only a script that asks for protection sets it
keep_slice() {
  [ -n "${CGROUP:-}" ] || return 0
  [ -n "${SLICE_LOW:-}" ] || [ "$CGROUP" = flliper.slice ] || return 0
  # --memory-reservation is memory.low with cgroup v2, and it holds only as far as the slice above has it as well
  { systemctl start "$CGROUP" && systemctl set-property --runtime "$CGROUP" MemoryLow="${SLICE_LOW:-0}"; } 2>/dev/null || [ -z "${SLICE_LOW:-}" ] ||
    note "the slice $CGROUP has no memory protection: under pressure the host may swap experts out, answers then stop for seconds"
}

# the last word of a start command. DRY=1 prints the command, one argument a line, and starts nothing
launch() {
  [ "${DRY:-0}" != 1 ] || printf '%s\n' "${args[@]}"
  stop_if_bad
  [ "${DRY:-0}" != 1 ] || exit 0
  mkdir -p "${FOLDERS[@]}"
  if [ -n "$FIRST_COUNT" ]; then                      # (the server looks for formhp-heat-live.json to see whether there was a count before it: without that it writes its own over this one within a minute)
    { cp "$FIRST_COUNT.meta.json" "$DATA_DIR/state/formhp-heat-decode.json.meta.json" && cp "$FIRST_COUNT" "$DATA_DIR/state/formhp-heat-live.json" &&
      cp "$FIRST_COUNT" "$DATA_DIR/state/formhp-heat-decode.json"; } ||
      { bad "$DATA_DIR/state cannot be written: an earlier start left it to another user"; stop_if_bad; }
  fi
  keep_slice
  "${args[@]}" || { echo "ERROR: docker did not start the container" >&2; exit 1; }
  wait_for_answer || exit 1
  exit 0
}

# prepare <GB> <file> <rtx | v100 | index> <form> [...]: writes every one of these files that is missing: the experts of MODEL_DIR once more, in the form in which this kind of
# card computes them, or an index that says where the checkpoint has them (no card needed). The server reads them from there while it runs. Ends the script
prepare() {
  local tool=flliper.srt.layers.moe.formhp_formstore_build todo=() free sum=0 pass t
  stop_if_bad
  while (($#)); do [ -s "$2" ] || { todo+=("$3 $4"); sum=$((sum + $1)); }; shift 4; done
  ((${#todo[@]})) || { echo "nothing to do: MODEL_DIR has its expert files"; exit 0; }
  [ -w "$MODEL_DIR" ] || bad "MODEL_DIR=$MODEL_DIR cannot be written"
  free=$(df -Pk "$MODEL_DIR" | awk 'NR == 2 { printf "%d", $4 * 1024 / 1e9 }')
  ((free >= sum)) || bad "MODEL_DIR has $free GB free, the expert files take $sum GB"
  for pass in look write; do                                                       # everything is looked at before the first one is written
    for t in "${todo[@]}"; do
      args=(docker run --rm -v "$MODEL_DIR:/m")
      if [ "${t% *}" = index ]; then
        extras; args+=(--entrypoint python "$IMAGE" -m "$tool" /m --form "${t#* }" --index)
      elif [ "${t% *}" = rtx ]; then
        args+=(--gpus "\"device=${TAKEN[0]#*,}\""); extras
        args+=(--entrypoint python "$IMAGE" -m "$tool" /m --form "${t#* }")
      else
        # (the V100's device files are laid over those of the first driver, and docker puts those into a container with --gpus alone)
        args+=(--gpus "\"device=${TAKEN[0]#*,}\"" --cap-add SYS_ADMIN --security-opt apparmor=unconfined --ulimit memlock=-1); add_v100; extras
        # shellcheck disable=SC2016
        args+=(--entrypoint bash "$IMAGE" -c 'd=$(python -c "import importlib.util as u; print(u.find_spec(\"flliper\").submodule_search_locations[0])") &&
          exec bash "$d/srt/layers/moe/formhp_v100_container/v100_run.sh" "$@"' v100_run.sh -m "$tool" /m --form "${t#* }")
      fi
      if [ $pass = look ]; then continue; elif [ "${DRY:-0}" = 1 ]; then printf '%s\n' "${args[@]}"; else "${args[@]}"; fi
    done
    stop_if_bad
  done
  exit 0
}
