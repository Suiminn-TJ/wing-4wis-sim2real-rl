#!/bin/bash
set -euo pipefail
jail=$1
app=$2
rl=/home/wingrl/.local/wing-rl
sim=/home/wingrl/.local/wing-sim
mount --make-rprivate /
/usr/sbin/ip link set lo up
mount -t tmpfs -o size=32m,mode=0755 tmpfs "$jail"
mkdir -p "$jail"/{usr,proc,tmp,dev/shm,app,etc,home/policy}
bind_ro() {
    mkdir -p "$jail$1"
    mount --rbind "$1" "$jail$1"
    mount -o remount,bind,ro "$jail$1"
}
bind_ro /usr
bind_ro "$rl"
if [[ -f "$app/probe.json" ]]; then bind_ro "$sim"; fi
mount --bind "$app" "$jail/app"
mount -o remount,bind,ro "$jail/app"
ln -s usr/bin "$jail/bin"
ln -s usr/sbin "$jail/sbin"
ln -s usr/lib "$jail/lib"
ln -s usr/lib64 "$jail/lib64"
mount -t proc proc "$jail/proc"
for dev in null zero urandom random; do
    touch "$jail/dev/$dev"
    mount --bind "/dev/$dev" "$jail/dev/$dev"
done
for name in passwd group hosts nsswitch.conf; do cp "/etc/$name" "$jail/etc/$name"; done
export HOME=/home/policy PATH=/usr/bin:/bin PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
unset PYTHONPATH LD_LIBRARY_PATH AMENT_PREFIX_PATH GAZEBO_PLUGIN_PATH
cd "$jail"
exec /usr/sbin/chroot . /usr/bin/setpriv --no-new-privs --bounding-set=-all --inh-caps=-all --ambient-caps=-all "$rl/bin/python" -B -u /app/server.py
