#!/bin/bash
# Same user/network/IPC/mount/PID isolation as Gate A; only the chosen actor graph is copied.
set -eu
jail=$1
code=$2
graph=$3
probe=${4:-}
rl=/home/wingrl/.local/wing-rl
sim=/home/wingrl/.local/wing-sim
/bin/mount --make-rprivate /
/usr/sbin/ip link set lo up
/bin/mount -t tmpfs -o size=64m,mode=0755 tmpfs "$jail"
/bin/mkdir -p "$jail"/{usr,proc,tmp,dev/shm,app,etc,home/policy}
bind_ro() {
    /bin/mkdir -p "$jail$1"
    /bin/mount --rbind "$1" "$jail$1"
    /bin/mount -o remount,bind,ro "$jail$1"
}
bind_ro /usr
bind_ro "$rl"
/bin/ln -s usr/bin "$jail/bin"
/bin/ln -s usr/sbin "$jail/sbin"
/bin/ln -s usr/lib "$jail/lib"
/bin/ln -s usr/lib64 "$jail/lib64"
/bin/mount -t proc proc "$jail/proc"
for dev in null zero urandom random; do
    /bin/touch "$jail/dev/$dev"
    /bin/mount --bind "/dev/$dev" "$jail/dev/$dev"
done
for config in passwd group hosts nsswitch.conf; do
    /bin/cp "/etc/$config" "$jail/etc/$config"
done
/bin/cp "$graph" "$jail/app/actor.onnx"
/bin/cp "$code/onnx_server.py" "$jail/app/onnx_server.py"
if [[ -n "$probe" ]]; then
    bind_ro "$sim"
    /bin/cp "$code/../../gate_a/isolation_probe.py" "$jail/app/probe.py"
    /bin/cp "$probe" "$jail/app/probe.json"
fi
export HOME=/home/policy PATH=/usr/bin:/bin PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH LD_LIBRARY_PATH AMENT_PREFIX_PATH GAZEBO_PLUGIN_PATH
cd "$jail"
exec /usr/sbin/chroot . /usr/bin/setpriv --no-new-privs --bounding-set=-all --inh-caps=-all --ambient-caps=-all "$rl/bin/python" -B -u /app/onnx_server.py
