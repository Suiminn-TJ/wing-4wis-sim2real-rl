"""H16 state transitions use the chassis node's existing, explicitly owned session."""
import math
import time

from .input import LEGACY_ANGULAR_RADPS, LEGACY_LINEAR_MPS, velocity
from ..client import LatchedFault
from ..stream import VelocityStream


class H16Control:
    def __init__(self, client, linear=LEGACY_LINEAR_MPS, angular=LEGACY_ANGULAR_RADPS, half_length=0.185,
                 half_width=0.130, timeout=30.0, *, open_on_switch=False, boot_control=False, auto_claim=False):
        self.client = client
        self.open_on_switch = open_on_switch
        self.boot_control = boot_control
        self.auto_claim = boot_control and auto_claim
        self.saw_input = False
        self.tuning = linear, angular, half_length, half_width
        self.timeout = timeout
        self.phase = "idle"
        self.status = "等待摇杆回中，SW1 停止→遥控"
        if self.auto_claim:
            self.status = "底盘就绪后，SW1 在遥控位并回中即可接管"
        self.ready_edge = False
        self.cancel_claim = None
        self.releasing_open = False
        self.selection = None
        self.stream = None
        self.future = None
        self.operation = 0
        self.completed = None
        self.deadline = 0.0
        self.release_note = ""
        self.exiting = False
        self.centered = None  # 仅已正式接管的正常退出才开始确认回正。

    def _idle(self, message):
        self.phase, self.status = "idle", message
        self.ready_edge = False
        self.stream = None

    def _hold_fault(self, reason):
        # SDK 已撤销运动并独立停车；丢弃旧票据，只保留原会话心跳。
        self.phase = "fault_hold"
        self.stream = self.future = self.completed = None
        self.operation = 0
        self.selection = None
        self.status = f"SDK 故障锁存，H16 保持控制权，已禁止运动。{reason} 拨 SW1 停止可交权维护。"

    # halt/park 留在本会话；release/control_lost 仅撤销自己的会话，不向其他控制者发全局 STOP。
    def _command(self, command, now, reason=""):
        client = self.client
        if self.centered is False and command in ("release", "control_lost"):
            reason = f"退出回正未确认。{reason}"
        self.releasing_open = (self.phase == "open_driving" and self.completed is None
                               and command in ("release", "control_lost"))
        self.phase = command
        self.status = f"等待 {command} 停稳确认"
        if command == "open_driving":
            self.status = "正在打开底盘，请保持模式 1、SW1 中位和摇杆回中"
        if command == "set_steering":
            self.status = "退出中，等待四轮回到标定零位"
        self.stream = None
        self.operation, self.completed = 0, None
        self.deadline = now + self.timeout
        if command in ("release", "control_lost"):
            self.release_note = reason
            if command == "control_lost":
                self.release_note += " 控制失联；请先检查 SDK 故障并由维护端显式复位。"
            if self.release_note:
                self.status += " " + self.release_note
            client.active = False
            if client.timer:
                client.timer.cancel()
            # 心跳或流检查可能已调用 lose()，不能重复撤销。
            if client.release_request is not None:
                self.phase, self.future = client.release_request
                return
        self.future = client.send(command)

    def _poll_stop(self, now):
        """Wait for receipt, terminal operation, then fresh stationary feedback."""
        if now >= self.deadline:
            raise TimeoutError(f"{self.phase} 未确认停稳")
        if self.completed is not None:
            if self.releasing_open:
                state, received = self.client.snapshot()
                if state is None or state.fault:
                    return False
                # SDK 已撤销未完成的 open 并验证停车/失能，断开后没有新的车轮采样。
                if state.phase == 0:
                    stamp = state.published_at.sec + state.published_at.nanosec / 1e9
                    return (not state.owner and state.session_id == 0 and not state.velocity_stream
                            and self.completed < received <= now and now - received <= 0.5
                            and 0 <= time.time() - stamp <= min(0.5, now - self.completed))
                if not self.operation:
                    return False
            return self.client.stopped_feedback(self.completed)
        if not self.future.done():
            return False
        response = self.future.result()
        releasing = self.phase in ("release", "control_lost")
        if response.fault_latched and not releasing:
            if self.operation or response.session_id == self.client.session:
                raise LatchedFault(response.message)
        if not self.operation:
            self.operation = self.client.accept_command(self.phase, response)
            if not self.operation:
                if self.releasing_open:
                    self.completed = now
                    return False
                return True  # 撤销会话时 SDK 已关闭。
        elif response.progress == 3:
            self.completed = now
            return False
        elif response.progress not in (1, 2):
            raise RuntimeError(f"{self.phase} 执行失败: {response.message}")
        self.future = self.client.query_operation(self.operation)
        return False

    def tick(self, sample, now, *, exiting=False, frame_received=None):
        """Call even on silence. None means RF timeout, bad flags, or invalid input."""
        if exiting and not self.exiting:
            self.exiting = True
            if self.phase in ("drive", "halt", "neutral"):
                self.centered = False
        try:
            self._tick(sample, now, now if frame_received is None else frame_received)
        except LatchedFault as exc:
            self._hold_fault(str(exc))
        except Exception as exc:
            if self.phase in ("release", "control_lost"):
                self.phase = "blocked"
                self.completed = now
                ownership = "会话已交还" if not self.client.session else "会话撤销未确认"
                self.status = f"{ownership}，停车未确认：{exc}。等待维护检查、复位及新的停稳反馈。"
            elif self.client.session:
                self._command("control_lost", now, str(exc))
            else:
                self._idle(f"{exc}；请回中并重新拨 SW1 接管")

    def _tick(self, sample, now, frame_received):
        client = self.client
        if self.phase == "blocked":
            # 未确认的停止不重试。只有看到无人持权、故障已清且重新停稳，才接受新手势。
            try:
                state = client.fresh_state()
            except TimeoutError:
                return
            if state.owner or state.session_id or state.fault or client.snapshot()[1] <= self.completed:
                return
            if state.phase != 0:
                if len(state.drive_channels) != 4 or not client.stopped_feedback(self.completed):
                    return
                lag = self._feedback_lag(state)
                if any(w.fault or w.age_s + lag > now - self.completed for w in state.drive_channels):
                    return
            client.session = 0
            self._idle("维护后已确认无会话，底盘已关闭或停稳，请回中并重新拨 SW1 接管。")
            return
        if self.phase in ("release", "control_lost"):
            if self._poll_stop(now):
                note = "" if self.exiting else " 请回中并重新拨 SW1 接管。"
                self._idle(f"会话已结束。{self.release_note}{note}")
            return

        if self.phase == "idle":
            if self.exiting:
                return
            self._idle_input(sample, now, frame_received)
            return

        # CLAIM 若迟到，仍须取得返回的 session_id 才能撤销；等待期间不发运动命令。
        if self.phase == "claim":
            if sample is None or now >= self.deadline:
                self.cancel_claim = "control_lost"
            elif self.exiting or sample.switch != "control" or not sample.neutral or sample.mode == 6:
                self.cancel_claim = self.cancel_claim or "release"
            if self.cancel_claim:
                self.status = "接管已取消，等待处理迟到的回复"
                if now >= self.deadline:
                    self.status += "；若无回复，检查 ROS 服务后重启 H16 节点"
            if not self.future.done():
                return
            client.accept_claim(self.future.result())
            if self.cancel_claim:
                self._command(self.cancel_claim, now)
            else:
                self.phase, self.status = "feedback", "等待本会话的新鲜停稳反馈"
                self.deadline = now + 2.0
            return

        if sample is None or client.lost or not client.active or not client.session:
            self._command("control_lost", now)
            return
        if sample.switch == "stop":
            self._command("release", now)
            return
        if self.phase == "feedback":
            # 首个本会话状态可能晚于拨杆。记住撤回的手势，健康反馈到达后不能复活它。
            if self.exiting or not sample.neutral or sample.switch != "control" or sample.mode == 6:
                self.cancel_claim = "release"
            state, received = client.snapshot()
            if (state is None or received < client.claimed_at or state.owner != client.owner or
                    state.session_id != client.session):
                if now >= self.deadline:
                    self._command("control_lost", now, "未收到本会话的底盘状态。")
                return
        state = client.checked_state(allow_fault=True)
        if self.phase == "fault_hold" or state.fault or client.heartbeat_fault:
            if self.exiting:
                self._command("release", now, "故障中人工退出，停车须核对反馈。")
            elif self.phase != "fault_hold" or state.fault:
                self._hold_fault(state.fault_message)
            return
        if sample.mode == 6 or (self.phase in ("park", "parked") and sample.switch != "park"):
            self._command("release", now)
            return
        if self.exiting and (sample.switch != "control" or self.phase in ("feedback", "park", "parked")):
            self._command("release", now)
            return
        if self.phase == "feedback" and (now >= self.deadline or self.cancel_claim):
            self._command("release", now)
            return
        # 冷启动的第一把手势只打开硬件，完成并交权后须重新从停止档接管。
        if self.phase == "feedback" and state.phase == 0 and self.open_on_switch:
            if self.exiting or sample.mode != 1:
                self._command("release", now, "打开底盘需要模式 1 和回中手势。")
            else:
                self._command("open_driving", now)
            return
        if self.phase == "open_driving":
            if self.exiting or not sample.neutral or sample.mode != 1 or sample.switch != "control":
                self._command("release", now, "打开手势已撤销。")
                return
            if self._poll_stop(now):
                lag = self._feedback_lag(state)
                if (state.phase == 3 and state.velocity_stream and len(state.drive_channels) == 4 and
                        all(not w.fault and w.age_s + lag <= now - self.completed for w in state.drive_channels)):
                    self._command("release", now, "底盘已打开，四轮已停稳。")
            return
        if not state.velocity_stream:
            self._command("release", now, "请确认底盘已用 measured 配置打开并开放连续速度。")
            return
        if self.exiting:
            self._center_on_exit(state, now)
            return
        selected = (sample.mode, sample.pivot if sample.mode == 4 else None)
        if self.phase == "feedback":
            if self.boot_control:
                if frame_received <= client.claimed_at or not self._boot_ready(state, now, client.claimed_at):
                    return
            elif not client.stopped_feedback(client.claimed_at):
                return
            self.selection = selected
            self.phase, self.status = "drive", "遥控已接管"
            return

        # 模式或圆规支点改变先 halt；等操作完成、反馈停稳且摇杆回中后接受新模式。
        if self.phase in ("halt", "park"):
            if not self._poll_stop(now):
                return
            if self.phase == "park":
                self.phase, self.status = "parked", "已驻车；请经停止档重新接管"
            else:
                self.phase, self.status = "neutral", "已停稳，等待回中以切换模式"
        if self.phase == "parked":
            return
        if sample.switch == "park":
            self._command("park", now)
            return
        if self.phase == "neutral":
            if sample.neutral and client.stopped_feedback(self.completed):
                self.selection = selected
                self.phase, self.status = "drive", "新模式已就绪"
            return
        if selected != self.selection:
            # 已接管但尚未发速度，或上轮 HALT 已完成且仍未再发速度。
            # 只有四驱保持停稳且摇杆在中位，才可直接切换输入映射。
            since = max(client.claimed_at, self.completed or client.claimed_at)
            max_age = min(0.5, now - since) - self._feedback_lag(state)
            if (self.stream is None and sample.neutral and state.phase == 3
                    and len(state.drive_channels) == 4 and client.stopped_feedback(since)
                    and all(not w.fault and w.age_s <= max_age for w in state.drive_channels)):
                self.selection, self.status = selected, "新模式已就绪"
            else:
                self._command("halt", now)
            return

        target = velocity(sample, *self.tuning)
        if self.stream is None:
            if not any(target[:3]):
                return  # 仅接管或切换模式不启动 SDK 的流使能流程。
            self.stream = VelocityStream(client, change_period=0.02)
        self.stream.tick(target[:3], target[3:])

    def _idle_input(self, sample, now, frame_received):
        if sample is None:
            if self.auto_claim and self.saw_input:
                self.auto_claim = False
                self.status = "开机接管前遥控帧中断，需回中并重新拨 SW1 接管"
            self.ready_edge = False
            return
        self.saw_input = True
        if sample.switch != "control" or sample.mode == 6:
            if self.auto_claim:
                self.auto_claim = False
                self.status = "等待摇杆回中，SW1 停止→遥控"
            self.ready_edge = sample.switch == "stop" and sample.neutral
            return
        if not sample.neutral:
            if self.auto_claim:
                self.status = "开机接管前请先将摇杆回中"
            self.ready_edge = False
            return
        if not self.ready_edge and not self.auto_claim:
            return

        client = self.client
        if self.boot_control:
            try:
                state = client.fresh_state()
            except TimeoutError:
                return
            if state.owner or state.session_id:
                self.status = "底盘已有控制者，待其交权后回中并重新拨 SW1 接管"
                self.auto_claim = self.ready_edge = False
                return
            if state.fault:
                self.auto_claim = False
                if not self.ready_edge:
                    self.status = f"底盘故障：{state.fault_message}。检查复位后回中并重新拨 SW1 接管"
                    return
            elif frame_received < client.snapshot()[1] or not self._boot_ready(state, now):
                self.status = "等待底盘就绪、四轮停稳及新的遥控回中帧"
                return

        command = "claim_boot" if self.auto_claim else "claim"
        self.auto_claim = self.ready_edge = False
        self.cancel_claim = None
        client.lost = False
        self.phase, self.status = "claim", "等待接管回复"
        self.deadline = now + 1.0
        self.future = client.send(command)

    def _boot_ready(self, state, now, since=0.0):
        # 接管前等开机打开完成；接管后用采样年龄确认四轮都在本会话内重新测得。
        if state.phase != 3 or state.mode != 1 or not state.velocity_stream or not state.stopped:
            return False
        steering, drives = state.steering_by_id, state.drive_channels
        max_age = min(0.5, now - since) - self._feedback_lag(state)
        return (len(steering) == len(drives) == 4 and {w.id for w in steering} == {1, 2, 3, 4}
                and all(w.valid and not w.fault and 0 <= w.age_s <= max_age for w in (*steering, *drives))
                and all(w.calibrated and math.isfinite(w.angle_rad) for w in steering)
                and all(math.isfinite(w.motor_rpm) and abs(w.motor_rpm) <= 0.5 for w in drives))

    def _feedback_lag(self, state):
        stamp = state.published_at.sec + state.published_at.nanosec / 1e9
        return max(0.0, time.time() - stamp, time.monotonic() - self.client.snapshot()[1])

    def _center_on_exit(self, state, now):
        # 和遥控接收共用一条非阻塞循环；等待 SDK 操作时，失联或 SW1 停止仍优先。
        if self.phase in ("drive", "neutral"):
            self._command("halt", now)
            return
        steering, drives = state.steering_by_id, state.drive_channels
        lag = self._feedback_lag(state)
        if ({w.id for w in steering} != {1, 2, 3, 4} or len(steering) != 4 or len(drives) != 4
                or any(not w.valid or w.fault or not 0 <= w.age_s <= 0.5 - lag for w in (*steering, *drives))
                or any(not w.calibrated or not math.isfinite(w.angle_rad) for w in steering)
                or any(not math.isfinite(w.motor_rpm) for w in drives)):
            raise RuntimeError("四轮转向或驱动反馈异常")
        # SET_STEERING 内部会重新累计 stopped 的 200 ms 静止窗口，此处看实际驱动转速。
        if self.phase == "set_steering" and any(abs(w.motor_rpm) > 0.5 for w in drives):
            raise RuntimeError("回正期间底盘未保持停稳")
        if not self._poll_stop(now):
            return
        # 只接受完成回执之后重新采到的轮角和转速，排除重复发布的旧测量。
        if any(w.age_s + lag > now - self.completed for w in (*steering, *drives)):
            return
        if self.phase == "halt":
            self._command("set_steering", now)  # SDK 相对标定零位，四轮默认均为 0 rad。
        elif all(abs(w.angle_rad) <= math.radians(1) for w in steering):
            self.centered = True
            self._command("release", now, "四轮回正已确认。")

    def shutdown(self, *, lost=False):
        """ROS must keep spinning during bounded final cleanup."""
        client = self.client
        if self.phase == "claim":
            client.accept_claim(client.wait(self.future, seconds=2.0))
            lost = lost or self.cancel_claim == "control_lost"
        if self.phase in ("idle", "blocked") and not client.session:
            return
        # USB 拔出或强制退出会结束串口循环，继续确认已请求的打开撤销。
        if self.phase == "open_driving" and self.completed is None:
            self._command("control_lost" if lost else "release", time.monotonic())
        if self.releasing_open and self.phase in ("release", "control_lost"):
            while not self._poll_stop(time.monotonic()):
                time.sleep(0.02)
            self._idle("打开操作已撤销，会话已结束。")
            return
        if lost and client.session and client.release_request is None:
            client.lose("H16 监视结束", report=False)
        if client.session or client.release_request is not None:
            client.release()
