#!/usr/bin/env bash
# Hermetic test for order 1995: make_rigdash_ctx.sh, entrypoint_rigdash.sh, the MODE=editor hook in the entrypoint.
# No Docker, no GPU, no network, nothing outside a throwaway directory (mktemp -d), no /opt. Call from the worktree:
#     bash docker/pdflip-release/test_rigdash_ctx_1995.sh            (RIGDASH_TEST_PYTHON=python3, RIGDASH_TEST_TREE=<tree>/python optional)
# It builds a throwaway git repo from the files of the work tree (branch with and without --editor-only), a throwaway context with Dockerfile and
# base entrypoint, and runs make_rigdash_ctx.sh against it. The part "server" (entrypoint MODE=editor really starts rigdash) needs
# a planner tree with the editor modules (RIGDASH_TEST_TREE, default $FLLIPER_RIG_ROOT/wt-profil-release-27b/python) and is otherwise dropped with SKIP.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
PYTHON=${RIGDASH_TEST_PYTHON:-python3}
TREE=${RIGDASH_TEST_TREE:-${FLLIPER_RIG_ROOT:-/srv/flliper}/wt-profil-release-27b/python}
BASE_COMMIT=0471c2c05c
T=$(mktemp -d "${TMPDIR:-/tmp}/rdctx1995.XXXXXX")
SRV_PID=""
cleanup() { [ -z "$SRV_PID" ] || kill "$SRV_PID" 2>/dev/null; rm -rf "$T"; }
trap cleanup EXIT
PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); echo "  ok   $*"; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL $*" >&2; }
check() { local what=$1; shift; if "$@"; then ok "$what"; else bad "$what"; fi; }
rcis() { local want=$1 what=$2; shift 2; local out rc; out=$("$@" 2>&1); rc=$?; if [ "$rc" = "$want" ]; then ok "$what (rc $rc)"; else bad "$what: rc $rc, expected $want: $(echo "$out" | tail -3)"; fi; LAST_OUT=$out; }
snap() { (cd "$1" && find . -type f -print0 | sort -z | xargs -0 md5sum | md5sum | cut -d' ' -f1); }
MK=$HERE/make_rigdash_ctx.sh

echo "== throwaway repo ($T)"
R=$T/repo; mkdir -p "$R/tools/rig_dashboard" "$R/docker/pdflip-release"
cp -a "$ROOT/tools/rig_dashboard/rigdash" "$ROOT/tools/rig_dashboard/kartenplan_build" "$ROOT/tools/rig_dashboard/entrypoint_rigdash.sh" "$R/tools/rig_dashboard/"
cp -a "$HERE/entrypoint.sh" "$R/docker/pdflip-release/entrypoint.sh"
find "$R" -name __pycache__ -prune -exec rm -rf {} +
git -C "$R" init -q -b main && git -C "$R" add -A && git -C "$R" -c user.name=t -c user.email=t@t commit -q -m good && GOOD=$(git -C "$R" rev-parse HEAD)
sed -i 's/--editor-only/--nope-only/g' "$R/tools/rig_dashboard/rigdash/server.py"
git -C "$R" -c user.name=t -c user.email=t@t commit -q -am noeditor && NOED=$(git -C "$R" rev-parse HEAD)
git -C "$R" checkout -q "$GOOD"
export RIGDASH_ALLOW_UNPUSHED=1

# Base entrypoint of the context = state before the hook (commit $BASE_COMMIT of the working tree); without this commit (flat repo) this part is dropped
mkctx() { local c=$1; rm -rf "$c"; mkdir -p "$c/tools"; printf 'FROM scratch\nLABEL x=1\n' > "$c/Dockerfile"
  git -C "$ROOT" show "$BASE_COMMIT:docker/pdflip-release/entrypoint.sh" > "$c/tools/entrypoint.sh" 2>/dev/null; chmod 755 "$c/tools/entrypoint.sh"; }
HAVE_BASE=1; git -C "$ROOT" cat-file -e "$BASE_COMMIT:docker/pdflip-release/entrypoint.sh" 2>/dev/null || HAVE_BASE=0

echo "== invocation"
rcis 2 "without --ctx -> 2" "$MK" --rev "$GOOD" --repo "$R"
rcis 2 "without --rev -> 2" env -u RIGDASH_REV "$MK" --ctx "$T/c" --repo "$R"
rcis 2 "relative --ctx -> 2" "$MK" --ctx rel --rev "$GOOD" --repo "$R"
rcis 2 "unknown option -> 2" "$MK" --ctx "$T/c" --rev "$GOOD" --repo "$R" --nonsense
rcis 3 "unknown revision -> 3" "$MK" --ctx "$T/c" --rev deadbeef00 --repo "$R"

if [ "$HAVE_BASE" = 1 ]; then
  echo "== check / dry-run write nothing"
  C=$T/ctx1; mkctx "$C"; S0=$(snap "$C")
  rcis 0 "--check" "$MK" --check --ctx "$C" --rev "$GOOD" --repo "$R"
  check "--check names the file count" grep -q "files (without rigdash/tests, rigdash/deploy)" <<<"$LAST_OUT"
  rcis 0 "default = --check" "$MK" --ctx "$C" --rev "$GOOD" --repo "$R"
  rcis 0 "--dry-run" "$MK" --dry-run --ctx "$C" --rev "$GOOD" --repo "$R"
  check "--dry-run shows EXPOSE 30081" grep -q "EXPOSE 30081" <<<"$LAST_OUT"
  check "--dry-run shows the LABEL" grep -q "LABEL io.github.efschu.flliper.rigdash=" <<<"$LAST_OUT"
  check "--dry-run lists couplings_worker.py" grep -q "tools/rigdash/kartenplan_build/couplings_worker.py" <<<"$LAST_OUT"
  check "--dry-run lists NO tests" bash -c '! grep -q "tools/rigdash/rigdash/tests/" <<<"$0"' "$LAST_OUT"
  check "--dry-run lists NO deploy" bash -c '! grep -q "tools/rigdash/rigdash/deploy/" <<<"$0"' "$LAST_OUT"
  check "context byte-identical after check/dry-run" test "$(snap "$C")" = "$S0"

  echo "== checks refuse (rc 3, nothing written)"
  rcis 3 "revision without --editor-only" "$MK" --apply --ctx "$C" --rev "$NOED" --repo "$R"
  check "  reason named" grep -q -- "does not know --editor-only" <<<"$LAST_OUT"
  check "  context unchanged" test "$(snap "$C")" = "$S0"
  rcis 3 "not pushed (hook off)" env -u RIGDASH_ALLOW_UNPUSHED "$MK" --apply --ctx "$C" --rev "$GOOD" --repo "$R"
  check "  reason named" grep -q "not pushed" <<<"$LAST_OUT"
  rcis 3 "context without Dockerfile" "$MK" --apply --ctx "$T/leer" --rev "$GOOD" --repo "$R"
  C2=$T/ctx2; mkctx "$C2"; echo '# foreign' >> "$C2/tools/entrypoint.sh"; S2=$(snap "$C2")
  rcis 3 "foreign context entrypoint" "$MK" --apply --ctx "$C2" --rev "$GOOD" --repo "$R"
  check "  reason named" grep -q "neither the base" <<<"$LAST_OUT"
  check "  context unchanged" test "$(snap "$C2")" = "$S2"
  rcis 0 "foreign entrypoint with --keep-entrypoint" "$MK" --apply --keep-entrypoint --ctx "$C2" --rev "$GOOD" --repo "$R"
  check "  context entrypoint stays" grep -q '^# foreign$' "$C2/tools/entrypoint.sh"
  check "  package is there" test -f "$C2/tools/rigdash/rigdash/__main__.py"

  echo "== --apply"
  rcis 0 "--apply" "$MK" --apply --ctx "$C" --rev "$GOOD" --repo "$R"
  P=$C/tools/rigdash
  check "rigdash/__main__.py" test -f "$P/rigdash/__main__.py"
  check "static/index.html" test -s "$P/rigdash/static/index.html"
  check "kartenplan_build/couplings_worker.py" test -f "$P/kartenplan_build/couplings_worker.py"
  check "entrypoint_rigdash.sh executable" test -x "$P/entrypoint_rigdash.sh"
  check "no rigdash/tests" test ! -e "$P/rigdash/tests"
  check "no rigdash/deploy" test ! -e "$P/rigdash/deploy"
  check "context entrypoint replaced (= repo version)" cmp -s "$C/tools/entrypoint.sh" "$HERE/entrypoint.sh"
  check "entrypoint executable" test -x "$C/tools/entrypoint.sh"
  check "Dockerfile block: COPY" grep -q '^COPY tools/rigdash/ /opt/flliper/rigdash/$' "$C/Dockerfile"
  check "Dockerfile block: LABEL with full SHA" grep -q "^LABEL io.github.efschu.flliper.rigdash=\"$GOOD\"$" "$C/Dockerfile"
  check "Dockerfile block: EXPOSE 30081" grep -q '^EXPOSE 30081$' "$C/Dockerfile"
  check "Dockerfile preamble unchanged" bash -c 'head -2 "$0" | cmp -s - <(printf "FROM scratch\nLABEL x=1\n")' "$C/Dockerfile"
  check "block exactly once" test "$(grep -c 'rigdash profile editor (order' "$C/Dockerfile")" = 1
  check "no leftovers (.new/.vor_rigdash)" test -z "$(ls "$C/tools" | grep -E '\.(new|vor_rigdash)$')"
  S1=$(snap "$C")
  rcis 3 "second --apply refused" "$MK" --apply --ctx "$C" --rev "$GOOD" --repo "$R"
  check "  context unchanged" test "$(snap "$C")" = "$S1"
  echo "== import probe as in the Dockerfile block (with $PYTHON, no image)"
  check "import rigdash.server ... (stdlib package)" bash -c 'cd "$0" && CUDA_VISIBLE_DEVICES= PYTHONPATH="$0" "$1" -B -c "import rigdash.server, rigdash.profil, rigdash.profile_recompute, rigdash.hwprofil, rigdash.modellprofil; print(rigdash.server._version())"' "$P" "$PYTHON"
  check "bash -n entrypoint_rigdash.sh" bash -n "$P/entrypoint_rigdash.sh"

  echo "== entrypoint: MODE=editor (command line, --check)"
  H=$T/home; mkdir -p "$H/src-27b/python/flliper/srt/pdflip" "$H/src-nf/python/flliper/srt/pdflip" "$H/profiles" "$T/state/profiles"
  : > "$H/src-27b/python/flliper/srt/pdflip/profile_json.py"; : > "$H/src-nf/python/flliper/srt/pdflip/profile_json.py"
  EP=$C/tools/entrypoint.sh
  ed() { env -i PATH="$PATH" HOME="$T" MODE=editor RIGDASH_DIR="$P" RIGDASH_HOME="$H" FLLIPER_PDFLIP_VENV="$T/venv" "$@" "$EP" --check; }
  rcis 0 "MODE=editor --check" ed FLLIPER_PROFILES_DIR="$T/state/profiles"
  O=$LAST_OUT
  check "  --edition release --editor-only" grep -q -- "--edition release --editor-only" <<<"$O"
  check "  port 30081, bind 0.0.0.0" grep -q -- "--port 30081" <<<"$O"
  check "  planner tree = src-27b/python (default line)" grep -q -- "--profile-tree $H/src-27b/python" <<<"$O"
  check "  coupling Python = image venv" grep -q -- "--couplings-python $T/venv/bin/python" <<<"$O"
  check "  --profile-dir = FLLIPER_PROFILES_DIR" grep -q -- "--profile-dir $T/state/profiles" <<<"$O"
  check "  --profiles-release-dir = <home>/profiles" grep -q -- "--profiles-release-dir $H/profiles" <<<"$O"
  check "  without --trust-proxy" bash -c '! grep -q -- "--trust-proxy" <<<"$0"' "$O"
  check "  nothing on the rig: --gpuq to a dead address" grep -qF -- "--gpuq http://127.0.0.1:1 " <<<"$O"
  check "  nothing on the rig: --docker-ssh empty" grep -qF -- "--docker-ssh '' " <<<"$O"
  check "  nothing on the rig: --vm-url empty" grep -qF -- "--vm-url '' " <<<"$O"
  rcis 0 "FLLIPER_RIGDASH_LINE=nf -> src-nf" ed FLLIPER_RIGDASH_LINE=nf
  check "  tree src-nf" grep -q -- "--profile-tree $H/src-nf/python" <<<"$LAST_OUT"
  rcis 0 "FLLIPER_RIGDASH_TRUST_PROXY=1 -> --trust-proxy" ed FLLIPER_RIGDASH_TRUST_PROXY=1
  check "  --trust-proxy" grep -q -- "--trust-proxy" <<<"$LAST_OUT"
  rcis 0 "FLLIPER_RIGDASH_PORT=31999 + MODEL_ROOTS" ed FLLIPER_RIGDASH_PORT=31999 FLLIPER_RIGDASH_MODEL_ROOTS=/m/a:/m/b
  check "  Port 31999" grep -q -- "--port 31999" <<<"$LAST_OUT"
  check "  two --model-root" test "$(grep -o -- '--model-root' <<<"$LAST_OUT" | wc -l)" = 2
  for badport in 30030 30080 8890 abc; do rcis 3 "port $badport refused" ed FLLIPER_RIGDASH_PORT=$badport; done
  rcis 3 "FLLIPER_RIGDASH_LINE=xx refused" ed FLLIPER_RIGDASH_LINE=xx
  rcis 3 "FLLIPER_RIGDASH_TRUST_PROXY=2 refused" ed FLLIPER_RIGDASH_TRUST_PROXY=2
  rcis 3 "FLLIPER_RIGDASH=0 -> no editor, rc 3" ed FLLIPER_RIGDASH=0
  rcis 3 "FLLIPER_RIGDASH=7 refused" ed FLLIPER_RIGDASH=7
  rm "$H/src-27b/python/flliper/srt/pdflip/profile_json.py"
  rcis 3 "tree without profile_json.py (code state without editor modules) -> rc 3" ed
  check "  reason named" grep -q "does not carry flliper/srt/pdflip/profile_json.py" <<<"$LAST_OUT"
  : > "$H/src-27b/python/flliper/srt/pdflip/profile_json.py"
  rcis 3 "image without package -> rc 3 with plain text" env -i PATH="$PATH" HOME="$T" MODE=editor RIGDASH_DIR="$T/doesnotexist" "$EP" --check
  check "  reason named" grep -q "does not carry the profile editor" <<<"$LAST_OUT"
  echo "== entrypoint: default path unchanged (no MODE=editor): the hook touches nothing"
  check "hook in the pdflip part only behind a file test" grep -q '^if \[ -f /opt/flliper/rigdash/entrypoint_rigdash.sh \]; then \. /opt/flliper/rigdash/entrypoint_rigdash.sh && rigdash_start; fi$' "$HERE/entrypoint.sh"
  check "teardown calls rigdash_stop only if defined" grep -q 'declare -F rigdash_stop' "$HERE/entrypoint.sh"
  check "diff to the base: additions only (at most the EP_PRODUCT_NAMES line wrapped)" bash -c 'git -C "$0" diff --numstat '"$BASE_COMMIT"' -- docker/pdflip-release/entrypoint.sh | awk "{d=\$2} END{exit !(d<=1)}"' "$ROOT"
else
  echo "SKIP: commit $BASE_COMMIT not in the repo -- context/entrypoint parts dropped"
fi

echo "== server: entrypoint MODE=editor really starts rigdash (throwaway port, throwaway state)"
if [ -f "$TREE/flliper/srt/pdflip/profile_json.py" ] && [ "$HAVE_BASE" = 1 ]; then
  PORT=$("$PYTHON" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
  H2=$T/home2; mkdir -p "$H2/profiles" "$T/venv/bin" "$T/state2"; ln -s "$TREE/.." "$H2/src-27b"; ln -sf "$(command -v "$PYTHON")" "$T/venv/bin/python"
  env -i PATH="$PATH" HOME="$T" MODE=editor RIGDASH_DIR="$P" RIGDASH_HOME="$H2" FLLIPER_PDFLIP_VENV="$T/venv" FLLIPER_PROFILES_DIR="$T/state2" \
      FLLIPER_RIGDASH_PORT="$PORT" FLLIPER_RIGDASH_BIND=127.0.0.1 FLLIPER_RIGDASH_TRUST_PROXY=0 "$EP" > "$T/srv.log" 2>&1 &
  SRV_PID=$!
  for _ in $(seq 1 60); do curl -fsS -m 2 "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1 && break; sleep 0.5; done
  g() { curl -sS -m 20 -o "$T/body" -w '%{http_code}' "$@"; }
  check "/healthz 200" test "$(g "http://127.0.0.1:$PORT/healthz")" = 200
  check "  editor_only true" grep -q '"editor_only": true' "$T/body"
  check "/ 200 with data-editor-only" test "$(g "http://127.0.0.1:$PORT/")" = 200
  check "  page carries data-editor-only" grep -q 'data-edition="release" data-editor-only="1"' "$T/body"
  check "/api/live 404" test "$(g "http://127.0.0.1:$PORT/api/live")" = 404
  check "/api/profil/list 200" test "$(g "http://127.0.0.1:$PORT/api/profil/list")" = 200
  check "  planner tree in the editor = src-27b" grep -q "src-27b" "$T/body"
  check "proxy header without switch -> 403" test "$(g -H 'X-Forwarded-For: 1.2.3.4' "http://127.0.0.1:$PORT/api/profil/list")" = 403
  kill "$SRV_PID" 2>/dev/null; wait "$SRV_PID" 2>/dev/null; SRV_PID=""
  check "process ended (nothing left on the port)" bash -c '! curl -fsS -m 2 "http://127.0.0.1:$0/healthz" >/dev/null 2>&1' "$PORT"
  # second run with --trust-proxy
  env -i PATH="$PATH" HOME="$T" MODE=editor RIGDASH_DIR="$P" RIGDASH_HOME="$H2" FLLIPER_PDFLIP_VENV="$T/venv" FLLIPER_PROFILES_DIR="$T/state2" \
      FLLIPER_RIGDASH_PORT="$PORT" FLLIPER_RIGDASH_BIND=127.0.0.1 FLLIPER_RIGDASH_TRUST_PROXY=1 "$EP" > "$T/srv2.log" 2>&1 &
  SRV_PID=$!
  for _ in $(seq 1 60); do curl -fsS -m 2 "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1 && break; sleep 0.5; done
  check "with FLLIPER_RIGDASH_TRUST_PROXY=1: proxy header -> 200" test "$(g -H 'X-Forwarded-For: 1.2.3.4' "http://127.0.0.1:$PORT/api/profil/list")" = 200
  kill "$SRV_PID" 2>/dev/null; wait "$SRV_PID" 2>/dev/null; SRV_PID=""
else
  echo "SKIP: no planner tree ($TREE) or no base commit"
fi

echo
echo "ERGEBNIS: $PASS ok, $FAIL FAIL"
[ "$FAIL" = 0 ]
