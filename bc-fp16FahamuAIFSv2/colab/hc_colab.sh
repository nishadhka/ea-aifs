#!/usr/bin/env bash
# Local driver for the Colab hindcast (COLAB_PLAN.md). Runs on the gateway box, which has
# the `colab` and `source-coop` CLIs logged in.
#
#   hc_colab.sh up    NAME cpu                create a high-RAM CPU runtime and write its ssh config
#   hc_colab.sh up    NAME L4 MMDD            GPU runtime -- refused unless all 271 pkls of MMDD are
#                                             on source.coop (HC_FORCE_GPU=1 overrides; user's call only)
#   hc_colab.sh push  NAME                    code tarball (+ ~/.ecmwfapirc on CPU runtimes)
#   hc_colab.sh creds NAME                    source.coop S3 credentials -> /root/.sc.env (600)
#   hc_colab.sh sh    NAME 'command'          run a shell command on the runtime (exec or ssh transport)
#   hc_colab.sh env   NAME                    AI-WQ .env -> /root/.aiwq.env (600)
#   hc_colab.sh phaseA NAME MMDD YEARS [JOBS] [--perturbed 2-11]  build pkls -> source.coop (background)
#   hc_colab.sh realtime NAME YYYYMMDD [JOBS] 51 real-time IFS open-data pkls -> <MMDD>/<YYYY>/ (background)
#   hc_colab.sh setup NAME                    GPU env + checkpoint (background, log /content/setup.log)
#   hc_colab.sh worker NAME MMDD [ARGS...]    GPU worker (background, log /content/worker_MMDD.log)
#   hc_colab.sh stop  NAME                    stop the runtime; prints sessions and usage
#
# Colab allows ONE ssh connection per runtime: every command here connects, runs, and
# disconnects; long jobs run under nohup on the VM. Credentials travel only over ssh stdin or colab upload,
# never in `colab exec` code (which the Colab CLI records in ~/.config/colab-cli/history/).
set -eu
CMD=$1; NAME=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
CFGDIR=${HC_CFGDIR:-$HOME/.cache/hc_colab}; mkdir -p "$CFGDIR"; chmod 700 "$CFGDIR"
CFG=$CFGDIR/$NAME.cfg
KEY=${KEY:-$HOME/.ssh/colab_only}
BC=/content/ea-aifs/bc-fp16FahamuAIFSv2
SSH="ssh -F $CFG $NAME"

write_cfg() { cat >"$CFG" <<CFG
Host $NAME
  ProxyCommand $(command -v colab) --auth oauth2 ssh --proxy-mode -s $NAME -i $KEY
  User root
  IdentityFile $KEY
  IdentitiesOnly yes
  StrictHostKeyChecking no
  UserKnownHostsFile /dev/null
  LogLevel ERROR
  ServerAliveInterval 30
  ServerAliveCountMax 6
CFG
}

# Transport. ssh (the original) or exec: since 2026-12-04 every `colab ssh` to the runtimes
# returns HTTP 403 ("runtime-proxy token may lack permission"), while `colab exec` and
# `colab upload` work. exec runs each shell command through the kernel (subprocess) and
# moves files with `colab upload`; secrets go only by upload (never inside exec code, which
# the CLI records in ~/.config/colab-cli/history/).   HC_TRANSPORT=ssh|exec (default exec)
TRANSPORT=${HC_TRANSPORT:-exec}
if [ "$TRANSPORT" = ssh ]; then
  rsh()        { ssh -n -F "$CFG" "$NAME" "$1"; }
  put_file()   { scp -q -F "$CFG" "$1" "$NAME":"$2"; }
  put_secret() { ssh -F "$CFG" "$NAME" "umask 077; cat > $1.up && mv $1.up $1"; }   # content on stdin
else
  rsh() {
    local b64 out rc
    b64=$(printf '%s' "$1" | base64 -w0)
    local try
    for try in 1 2 3; do   # "Connection was lost" on the kernel websocket: retry (not for bg starts)
    out=$(printf 'import base64,subprocess,sys\nr=subprocess.run(["bash","-c",base64.b64decode("%s").decode()],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)\nsys.stdout.write(r.stdout.decode(errors="replace"))\nprint("\\n__RC__=%%d" %% r.returncode)\n' "$b64" \
          | timeout "${HC_EXEC_TIMEOUT:-900}" colab exec -s "$NAME" 2>&1) && break
    echo "$out" | grep -v '^\[colab\]' | tail -1 >&2
    [ "${HC_NORETRY:-0}" = 1 ] || [ $try = 3 ] && return 255
    sleep 20
    done
    rc=$(echo "$out" | grep -o '__RC__=[0-9]*' | tail -1 | cut -d= -f2)
    echo "$out" | grep -v -E '^\[colab\]|__RC__=' | sed -e '${/^$/d}'
    [ -n "$rc" ] || return 255
    return "$rc"
  }
  put_file() { timeout 600 colab upload -s "$NAME" "$1" "$2" >/dev/null 2>&1 || { echo "upload failed: $1 -> $2" >&2; return 1; }; }
  put_secret() {                                                  # content on stdin -> $1 (mode 600)
    local t; t=$(umask 077; mktemp)
    cat > "$t"
    put_file "$t" "$1.up"; local r=$?; rm -f "$t"
    [ $r -eq 0 ] && rsh "chmod 600 $1.up && mv $1.up $1"
  }
fi

# setsid -f: fully detached, so the call returns at once (with plain nohup & the channel stayed open)
bg() { HC_NORETRY=1 rsh "cd $BC/colab && setsid -f nohup $1 > $2 2>&1 < /dev/null; echo started: $2"; }

# `colab ssh` CREATES a runtime if NAME is gone (Colab ends idle or long-lived runtimes):
# refuse to connect unless the session exists (a status check on 2026-11-14 started one).
if [ "$CMD" != up ] && [ "$CMD" != stop ]; then
  colab sessions 2>/dev/null | grep -q "\[$NAME\]" || { echo "no Colab session '$NAME' (ended?); run: hc_colab.sh up $NAME ..."; exit 3; }
fi

case $CMD in
  up)
    ACC=${1:-cpu}
    if [ "$ACC" != cpu ]; then
      # GPU gate (RUNBOOK_20261126 section 5): no GPU runtime until ALL starting states of the
      # cycle are on source.coop -- GPUs that wait for pkls burn ~2.3 CU/h each for nothing
      # (12 Nov: ~25 CU). Override only on the user's say-so: HC_FORCE_GPU=1.
      MD=${2:-}; NEED=${HC_NEED_PKLS:-271}
      [ -n "$MD" ] || { echo "GPU gate: give the cycle: hc_colab.sh up $NAME $ACC MMDD"; exit 4; }
      if [ "${HC_FORCE_GPU:-0}" != 1 ]; then
        N=$(cd "$HERE" && "${HC_PY:-$HOME/venvs/realvenv/bin/python}" -c "
import sc_io; print(sum(k.endswith('.pkl') for k,_ in sc_io.ls(sc_io.BASE+'/hc-inputs-tmp/$MD/')))") \
          || { echo "GPU gate: could not count pkls on source.coop; not starting $ACC"; exit 4; }
        [ "$N" -ge "$NEED" ] || { echo "GPU gate: only $N/$NEED pkls for $MD on source.coop; not starting $ACC"; exit 4; }
        echo "GPU gate: $N/$NEED pkls for $MD on source.coop -- ok"
      fi
    fi
    if [ "$ACC" = cpu ]; then colab new -s "$NAME" --high-mem; else colab new -s "$NAME" --gpu "$ACC"; fi
    write_cfg; colab usage 2>&1 | grep -E 'rate|balance' ;;
  push)
    T=$(mktemp --suffix=.tgz)
    ( cd "$ROOT" && tar czf "$T" --exclude='*.png' --exclude='*.txt' --exclude='__pycache__' \
      --exclude='loadtest_artifacts' --exclude='dev-test' \
      --exclude='epistemic-reasoning-risk' --exclude='.ecmwfapirc' --exclude='.cdsapirc' --exclude='.env' --exclude='*.pkl' \
      s3_grib_pkl shared/aifs_n320_grib_1p5defg_nc_cli.py fp16FahamuAIFSv2/*.py \
      fp16FahamuAIFSv2/ts-mjo fp16FahamuAIFSv2/run-pre50r1-dates fp16FahamuAIFSv2/O96-icechunk-store/*.py bc-fp16FahamuAIFSv2 )
    put_file "$T" /content/code.tgz
    rsh 'mkdir -p /content/ea-aifs && tar xzf /content/code.tgz -C /content/ea-aifs && echo code pushed'
    rm -f "$T"
    RC=$HERE/../.ecmwfapirc; [ -f "$RC" ] || RC=$HOME/.ecmwfapirc
    if [ -f "$RC" ]; then put_secret /root/.ecmwfapirc < "$RC" && echo "MARS key pushed"; fi
    # MJO and indices inputs (vpm_clim_1991_2020.npz, rmm_basis.npz, land_sea_mask_1pt5DEG.nc),
    # from the GPU box (aifs_20261105_bundle.zip inputs_for_colab/) -> /content/aux/
    if ls "$HERE"/../colab_aux/*.n* >/dev/null 2>&1; then
      rsh 'mkdir -p /content/aux' >/dev/null
      # verify: on 4 Dec an upload to hcC failed silently and its 135 members had no MJO/indices
      NA=$(ls "$HERE"/../colab_aux | wc -l)
      for try in 1 2 3; do
        for f in "$HERE"/../colab_aux/*; do put_file "$f" /content/aux/$(basename "$f"); done
        [ "$(rsh 'ls /content/aux | wc -l' 2>/dev/null | tail -1)" = "$NA" ] && break
        echo "aux check failed (try $try); uploading again" >&2; sleep 20
      done
      [ "$(rsh 'ls /content/aux | wc -l' 2>/dev/null | tail -1)" = "$NA" ] \
        && echo "aux pushed: $(ls "$HERE"/../colab_aux | tr '\n' ' ')" \
        || { echo "ERROR: aux files missing on $NAME -- MJO and indices would be skipped; do not start a worker"; exit 5; }
    else echo "WARNING: no colab_aux/: MJO and indices will be skipped"; fi
    RC=$HERE/../.cdsapirc; [ -f "$RC" ] || RC=$HOME/.cdsapirc
    if [ -f "$RC" ]; then put_secret /root/.cdsapirc < "$RC" && echo "CDS key pushed"; fi ;;
  creds)
    source-coop creds --format env >/dev/null 2>&1 || { echo "source-coop creds failed: log in again"; exit 1; }
    # atomic: write a temp file, move it into place only if it holds a key -- a plain
    # `cat > .sc.env` emptied the file while a worker read it (KeyError, worker exited, 2026-11-28)
    C=$(source-coop creds --format env 2>/dev/null)
    echo "$C" | grep -q AWS_ACCESS_KEY_ID || { echo "source-coop creds returned no key; not pushed"; exit 1; }
    echo "$C" | put_secret /root/.sc.env.tmp && rsh 'grep -q AWS_ACCESS_KEY_ID /root/.sc.env.tmp && mv /root/.sc.env.tmp /root/.sc.env && echo "source.coop credentials in /root/.sc.env"'
    source-coop creds 2>/dev/null | python3 -c "import json,sys; print('expire', json.load(sys.stdin)['Expiration'])" ;;
  sh)     rsh "$1" ;;
  env)    put_secret /root/.aiwq.env < "$HERE/../.env" && echo "AI-WQ env pushed" ;;
  phaseA)
    rsh "mkdir -p /content/bc; test -f /content/bc/ref_wave_land_n320.npy || echo 'WARNING: no /content/bc/ref_wave_land_n320.npy (control builds only; see RUNBOOK_20261105.md section 4.1)'"
    M=$1 Y=$2 J=${3:-4}; shift 3 2>/dev/null || shift $#
    bg "env BC_CACHE=/content/bc CDSAPI_RC=/root/.cdsapirc python3 -u hc_phaseA.py --mmdd $M --years $Y --jobs $J $*" /content/phaseA_$M${*:+_pert}.log ;;
  realtime) bg "env BC_CACHE=/content/bc python3 -u hc_phaseA.py --realtime $1 --jobs ${2:-4}" /content/realtime_$1.log ;;
  setup)  bg "bash hc_gpu_setup.sh" /content/setup.log ;;
  worker) M=$1; shift; bg "/usr/bin/python3 -u hc_gpu_worker.py --mmdd $M $*" /content/worker_$M.log ;;
  stop)   colab stop -s "$NAME" || true; sleep 2; colab sessions 2>&1 | tail -3; colab usage 2>&1 | grep -E 'rate|balance' ;;
  *) echo "unknown command $CMD"; exit 2 ;;
esac
