#!/usr/bin/env bash
# One foreground job. A fresh output mount also works in an unpacked source archive.
set -euo pipefail
cd "$(dirname "$0")"
usage() {
    cat <<'EOF'
./run.sh setup                    Build if missing, verify packages, CUDA and MuJoCo
./run.sh evaluate                 Frozen PD, Phase 9 and 14A, 130 triplets + 7 nominal
./run.sh demo                     Render seven synchronized nominal videos and an overview
./run.sh train phase9|phase14a [--check]
./run.sh reproduce [--check]      Train both, then evaluate each run's Best and Final
--check stops at 2,100 steps per arm. Without it each arm trains for 500,000 steps.
EOF
}
die() { echo "$*" >&2; exit 1; }
case "$#:$*" in
    0:|1:--help|1:-h) usage; exit 0 ;;
    1:setup|1:evaluate|1:demo|1:reproduce|"2:reproduce --check") ;;
    "2:train phase9"|"2:train phase14a"|"3:train phase9 --check"|"3:train phase14a --check") ;;
    *) usage >&2; exit 2 ;;
esac
if [[ $1 == evaluate || $1 == demo ]]; then
    [[ -f results/verification.json ]] || die "Missing results/verification.json. Restore the released results."
fi
[[ ! -L runs && ! -L runs/phase15 ]] || die "Expected a local runs/phase15 directory."
mkdir -p runs/phase15
exec 9<runs
flock -n 9 || die "A study or evaluation already owns the project lock."
active=$(docker ps -q --filter label=com.docker.compose.project=residual-assembly \
                      --filter label=com.docker.compose.service=train)
[[ -z $active ]] || die "An existing training or evaluation job is active."
export HOST_UID="$(id -u)" HOST_GID="$(id -g)"
if ! docker image inspect residual-assembly:public >/dev/null 2>&1; then
    docker compose build train
fi
image=$(docker image inspect residual-assembly:public --format '{{.Id}}')
expected=$(sed -n 's/^ENV RLKIT_COMMIT=//p' docker/Dockerfile)
[[ $expected =~ ^[0-9a-f]{40}$ ]] || die "Missing rlkit pin in docker/Dockerfile"
dev=(--rm --name residual-assembly-release --init --network none --read-only
     --label com.docker.compose.project=residual-assembly --label com.docker.compose.service=train
     --cap-drop=ALL --security-opt=no-new-privileges -e "RLKIT_COMMIT=$expected"
     --tmpfs /tmp:rw,exec,size=1g --user "$HOST_UID:$HOST_GID" --gpus 1
     -e HOME=/tmp -e NUMBA_CACHE_DIR=/tmp/numba -e "ASSEMBLY_IMAGE=$image")
if [[ $1 == setup ]]; then
    docker run "${dev[@]}" -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
        -v "$PWD/requirements:/workspace/requirements:ro" \
        -v "$PWD/scripts:/workspace/scripts:ro" -v "$PWD/src:/workspace/src:ro" \
        -v "$PWD/assets:/workspace/assets:ro" "$image" bash -ec '
            python -m pip check
            python -m pip freeze > /tmp/packages
            diff -u requirements/lock.txt /tmp/packages
            python scripts/checks/check_environment.py
            python scripts/checks/check_cuda.py
            python scripts/checks/check_mujoco.py'
    exit 0
fi

need=1
if [[ ${!#} != --check ]]; then
    case $1 in train) need=8 ;; reproduce) need=18 ;; esac
fi
free=$(df -B1 --output=avail runs | tail -1)
(( free >= need * 1024**3 )) || die "Need at least $need GiB available."
root="runs/phase15/$1"
[[ ! -L $root ]] || die "Refusing linked output directory."
mkdir -p "$root"
out="$root/$(date -u +%Y%m%dT%H%M%S%6NZ)"
mkdir "$out"
echo "Output: $out"
echo RUNNING > "$out/job_status.txt"
trap 'echo FAILED > "$out/job_status.txt"' ERR
interrupted() { echo "$1" > "$out/signal.txt"; echo INTERRUPTED > "$out/job_status.txt"; exit 130; }
trap 'interrupted INT' INT
trap 'interrupted TERM' TERM
trap 'interrupted HUP' HUP
revision=$(git rev-parse HEAD 2>/dev/null || echo "source-archive")
echo "$revision" > "$out/code_revision.txt"
echo "$image" > "$out/image.txt"
echo "./run.sh $*" > "$out/commands.sh"
# Freeze the exact sources, including uncommitted edits, for the entire job.
mkdir "$out/source"
cp -R src scripts configs assets run.sh compose.yaml docker requirements "$out/source/"
(cd "$out/source" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) > "$out/source.sha256"
for dir in src scripts assets configs requirements; do
    dev+=(-v "$PWD/$out/source/$dir:/workspace/$dir:ro")
done
if [[ $1 == evaluate || $1 == demo ]]; then
    dev+=(-v "$PWD/pretrained:/workspace/pretrained:ro" -v "$PWD/results:/workspace/results:ro")
fi
if [[ $1 == demo ]]; then
    dev+=(-e NVIDIA_DRIVER_CAPABILITIES=graphics,utility,compute -e MUJOCO_GL=egl -e PYOPENGL_PLATFORM=egl)
else
    dev+=(-e NVIDIA_DRIVER_CAPABILITIES=compute,utility)
fi
docker run "${dev[@]}" -e "ASSEMBLY_CODE_REVISION=$revision" \
    -v "$PWD/$out:/workspace/$out:rw" "$image" \
    python -B -u scripts/reproduce.py "$out" "$@" 2>&1 | tee "$out/console.log"
echo COMPLETE > "$out/job_status.txt"
echo "PASS  $out"
