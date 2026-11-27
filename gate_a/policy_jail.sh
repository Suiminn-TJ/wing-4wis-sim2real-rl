#!/bin/bash
set -eu
# Entered through unshare --user --map-root-user --net --ipc --mount --pid --fork.
# The caller creates an empty temporary directory and retains only stdin/out IPC.
jail="$1"
source_dir="$2"
mode="$3"
sim_prefix=/home/wingrl/.local/wing-sim
/bin/mount --make-rprivate /
/usr/sbin/ip link set lo up
/bin/mount -t tmpfs -o size=64m,mode=0755 tmpfs "$jail"
/bin/mkdir -p "$jail"/{usr,proc,tmp,dev/shm,app,etc,home/policy}
for target in usr; do
    /bin/mount --rbind "/$target" "$jail/$target"
    /bin/mount -o remount,bind,ro "$jail/$target"
done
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
/bin/cp "$source_dir/policy.py" "$jail/app/policy.py"
export HOME=/home/policy PATH=/usr/bin:/bin PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH LD_LIBRARY_PATH AMENT_PREFIX_PATH GAZEBO_PLUGIN_PATH
python=/usr/bin/python3
if [[ "$mode" == probe ]]; then
    /bin/mkdir -p "$jail$sim_prefix"
    /bin/mount --bind "$sim_prefix" "$jail$sim_prefix"
    /bin/mount -o remount,bind,ro "$jail$sim_prefix"
    /bin/cp "$source_dir/isolation_probe.py" "$jail/app/isolation_probe.py"
    export PATH="$sim_prefix/bin:$PATH" LD_LIBRARY_PATH="$sim_prefix/lib" AMENT_PREFIX_PATH="$sim_prefix"
    python="$sim_prefix/bin/python"
    program=/app/isolation_probe.py
else
    program=/app/policy.py
fi
cd "$jail"
exec /usr/sbin/chroot . /usr/bin/setpriv --no-new-privs --bounding-set=-all --inh-caps=-all --ambient-caps=-all "$python" -B -u "$program"
