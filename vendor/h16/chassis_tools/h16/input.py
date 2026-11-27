"""解析 H16 的 35 字节 USB 帧，按实测键位映射速度。SDK 以向前、向左和逆时针为正。"""

from functools import reduce
import math
from operator import xor
import struct
from typing import NamedTuple


# 供旧配置（缺少 operator）与直接调用映射函数的现有调用方使用。
LEGACY_LINEAR_MPS = 0.15
LEGACY_ANGULAR_RADPS = 0.30
GEAR_GAINS = (0.25, 0.5, 1.0)


def frames(buffer):
    """从 bytearray 取出完整校验帧；读到半帧时留给下一次串口读取。"""
    while buffer:
        start = buffer.find(b'\x0f')
        if start < 0:
            buffer.clear()
            return
        del buffer[:start]
        if len(buffer) < 35:
            return
        channels = struct.unpack_from('>16H', buffer, 1)
        if max(channels) > 2047 or reduce(xor, buffer[1:34], 0) != buffer[34]:
            del buffer[0]
            continue
        flags = buffer[33]
        del buffer[:35]
        yield channels, flags


class H16Controls(NamedTuple):
    switch: str
    mode: int
    gear: int
    pivot: tuple
    forward: float
    left: float
    turn: float

    @property
    def neutral(self):
        return self.forward == self.left == self.turn == 0


def _position(value, detents):
    # 只接受实测档位附近的读数；两档之间的值不能选中另一个模式。
    for index, detent in enumerate(detents):
        if abs(value - detent) <= 60:
            return index
    raise ValueError(f"H16 switch between detents: {value}")


def _axis(value):
    delta = value - 1002
    if abs(delta) > 820:
        raise ValueError(f"H16 stick outside calibrated travel: {value}")
    if abs(delta) <= 60:
        return 0.0
    return math.copysign(min(1.0, (abs(delta) - 60) / 660), delta)


def controls(channels):
    # SW1~4 均依次为朝天线、中位、朝操作者；CH2、旋钮及云台不参与驾驶。
    sw1, sw2, sw3, sw4 = (_position(value, (1722, 1002, 282)) for value in channels[4:8])
    mode = 1 + _position(channels[8], (426, 685, 858, 1074, 1290, 1578))
    return H16Controls(
        ('stop', 'control', 'park')[sw1], mode, sw2, (1 - sw3, 1 - sw4),
        _axis(channels[2]), -_axis(channels[3]), -_axis(channels[0]),
    )


def velocity(sticks, linear=LEGACY_LINEAR_MPS, angular=LEGACY_ANGULAR_RADPS, half_length=0.185, half_width=0.130):
    """返回参考点处的 vx、vy、wz 及该点的车体 x、y；轮速与过渡由 SDK 处理。"""
    if sticks.switch != 'control' or sticks.mode == 6:
        return (0.0,) * 5
    gain = GEAR_GAINS[sticks.gear]
    speed = linear * gain
    forward = speed * sticks.forward
    yaw = angular * gain * sticks.turn
    if sticks.mode == 1:  # 普通：速度与转向独立，左杆回中仍可自转。
        return forward, 0.0, yaw, 0.0, 0.0
    if sticks.mode == 2:  # 蟹行：右杆选择平移角，左杆决定沿该方向的有符号速度。
        bearing = sticks.turn * math.pi / 2
        return forward * math.cos(bearing), forward * math.sin(bearing), 0.0, 0.0, 0.0
    if sticks.mode == 3:
        return 0.0, 0.0, yaw, 0.0, 0.0
    if sticks.mode == 4:  # 圆规：所选支点线速度为零，由现有 SDK 计算车轮目标。
        return 0.0, 0.0, yaw, half_length * sticks.pivot[0], half_width * sticks.pivot[1]
    if sticks.mode == 5:
        norm = max(1.0, math.hypot(sticks.forward, sticks.left))
        return forward / norm, speed * sticks.left / norm, yaw, 0.0, 0.0
    raise ValueError(f"Unknown H16 mode: {sticks.mode}")
