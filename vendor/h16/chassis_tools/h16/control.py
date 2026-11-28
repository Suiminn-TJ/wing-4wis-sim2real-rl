"""H16 state transitions use the chassis node's existing, explicitly owned session."""
import math
import time

from .input import LEGACY_ANGULAR_RADPS, LEGACY_LINEAR_MPS, velocity
from ..client import LatchedFault, feedback_age_limit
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
        self.pending_claim = None
        self.releasing_open = False
        self.selection = None
        self.reset_gesture = ""
        self.reset_frame = self.reset_hold_at = self.reset_epoch = self.reset_cooldown = 0.0
        self.reset_manual = ""
        self.saw_maintenance = False
        self.reset_releasing = False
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

    # STOP 由真实拨杆边沿触发；其余交权路径只撤销本会话。
    def _command(self, command, now, reason=""):
        client = self.client
        if self.centered is False and command in ("release", "control_lost"):
            reason = f"退出回正未确认。{reason}"
        self.releasing_open = (command == "stop" or (self.phase == "open_driving" and self.completed is None
                                                   and command in ("release", "control_lost")))
        self.phase = command
        self.status = f"等待 {command} 停稳确认"
        if command == "open_driving":
            self.status = "正在打开底盘，请保持模式 1、SW1 中位和摇杆回中"
        if command == "set_steering":
            self.status = "退出中，等待四轮回到标定零位"
        self.stream = None
        self.operation, self.completed = 0, None
        self.deadline = now + self.timeout
        if command in ("stop", "release", "control_lost"):
            self.release_note = reason
            if command == "control_lost":
                self.release_note += " 控制失联；请先检查 SDK 故障并由维护端显式复位。"
            if self.release_note:
                self.status += " " + self.release_note
            client.active = False
            if client.timer:
                client.timer.cancel()
            # 心跳或流检查可能已调用 lose()，不能重复撤销。
            if command != "stop" and client.release_request is not None:
                self.phase, self.future = client.release_request
                return
        try:
            self.future = client.send(command)
        except Exception as exc:
            if command not in ("stop", "release", "control_lost"):
                raise
            self._stop_failed(now, exc)

    def _stop_failed(self, now, reason):
        self._reset_abort(str(reason), now, preempt=True)
        self.phase, self.completed = "blocked", now
        self.status = f"停车未确认：{reason}。等待无会话及新的停稳反馈。"

    def _poll_stop(self, now, snapshot=None):
        """Wait for receipt, terminal operation, then fresh stationary feedback."""
        if now >= self.deadline:
            raise TimeoutError(f"{self.phase} 未确认停稳")
        if self.completed is not None:
            snapshot = self.client.snapshot() if snapshot is None else snapshot
            if self.releasing_open:
                state, received = snapshot
                if state is None or (state.fault and (self.phase != "stop" or state.phase == 0)):
                    return False
                # SDK 已撤销未完成的 open 并验证停车/失能，断开后没有新的车轮采样。
                if state.phase == 0:
                    stamp = state.published_at.sec + state.published_at.nanosec / 1e9
                    closed = (not state.owner and state.session_id == 0 and not state.velocity_stream
                              and self.completed < received <= now and now - received <= 0.5
                              and 0 <= time.time() - stamp <= min(0.5, now - self.completed))
                    if closed:
                        self.release_note = "底盘已断开，无在线轮速反馈。"
                    return closed
                if not self.operation:
                    return False
            if self.phase == "stop":
                state = snapshot[0]
                if state is None or len(state.drive_channels) != 4 or any(w.fault for w in state.drive_channels):
                    return False
            return self.client.stopped_feedback(self.completed, snapshot)
        if not self.future.done():
            return False
        response = self.future.result()
        releasing = self.phase in ("stop", "release", "control_lost")
        if self.phase == "reset_fault" and self.operation and response.progress == 3 and response.fault_latched:
            raise LatchedFault("复位票据完成时仍有故障锁存")
        if response.fault_latched and not releasing and self.phase != "reset_fault":
            if self.operation or response.session_id == self.client.session:
                raise LatchedFault(response.message)
        if not self.operation:
            self.operation = self.client.accept_command(self.phase, response)
            if not self.operation:
                if self.releasing_open:
                    self.completed = time.monotonic()
                    return False
                return True  # 撤销会话时 SDK 已关闭。
        elif response.progress == 3:
            self.completed = time.monotonic()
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
            if self.phase in ("stop", "release", "control_lost"):
                self._stop_failed(now, exc)
            elif self.client.session:
                self._command("control_lost", now, str(exc))
            else:
                self._idle(f"{exc}；请回中并重新拨 SW1 接管")

    def _quarantine_claim(self, now):
        # 回执丢失时不能假定请求被拒。服务器发布时钟与服务端 TTL 检查使用同一时基。
        self.pending_claim = self.future, self.client.claim_expires_ns, now
        self.auto_claim = False
        self._idle("接管回执未知，等待原会话撤销或服务端确认请求已过期。")

    def _reconcile_claim(self):
        future, expires_ns, abandoned = self.pending_claim
        client = self.client
        if future is not None and future.done():
            self.pending_claim = None, expires_ns, abandoned
            try:
                response = future.result()
                if not response.accepted:
                    self.pending_claim = None
                    return
                if response.session_id:
                    client.send("release", revoke_session=response.session_id)
            except Exception as exc:
                self.status = f"迟到接管撤销未确认：{exc}"
        snapshot = client.snapshot()
        try:
            state = client.fresh_state(snapshot)
        except TimeoutError:
            return
        stamp = state.published_at
        if (snapshot[1] > abandoned and stamp.sec * 1_000_000_000 + stamp.nanosec > expires_ns
                and state.owner != client.owner):
            if future is not None and not future.done():
                client.control.remove_pending_request(future)
            self.pending_claim = None
            self.ready_edge = False

    def usb_disconnected(self, now):
        self.auto_claim = self.ready_edge = False
        self.stream = None
        self._reset_abort("USB 断开", now, preempt=True)
        if self.phase == "claim":
            self._quarantine_claim(now)
        elif self.phase not in ("stop", "control_lost", "release", "blocked"):
            if self.client.session:
                self._command("control_lost", now, "USB 断开。")
            else:
                self._idle("USB 断开，等待重新拨杆。")

    def _tick(self, sample, now, frame_received):
        client = self.client
        if sample is not None and sample.stop_edge:
            self.auto_claim = self.ready_edge = False
            self._reset_abort("SW1 全局停车", now, preempt=True)
            if self.phase == "claim":
                self._quarantine_claim(now)
            self._command("stop", now)
            return
        if self.pending_claim is not None:
            self._reconcile_claim()
            if self.pending_claim is not None and self.phase not in ("stop", "release", "control_lost"):
                return
        if self._reset_tick(sample, now, frame_received):
            return
        if self.phase == "blocked":
            # 未确认的停止不重试。只有看到无人持权、故障已清且重新停稳，才接受新手势。
            snapshot = client.snapshot()
            try:
                state = client.fresh_state(snapshot)
            except TimeoutError:
                return
            if state.owner or state.session_id or state.fault or snapshot[1] <= self.completed:
                return
            if state.phase != 0 and (len(state.drive_channels) != 4 or any(w.fault for w in state.drive_channels)
                                     or not client.stopped_feedback(self.completed, snapshot)):
                return
            client.session = 0
            self._idle("维护后已确认无会话，底盘已关闭或停稳，请回中并重新拨 SW1 接管。")
            return
        if self.phase in ("stop", "release", "control_lost"):
            if self._poll_stop(now):
                self.reset_releasing = False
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
            if now >= self.deadline:
                self._quarantine_claim(now)
                return
            if sample is None:
                self.cancel_claim = "control_lost"
            elif self.exiting or sample.switch != "control" or not sample.neutral or sample.mode == 6:
                self.cancel_claim = self.cancel_claim or "release"
            if self.cancel_claim:
                self.status = "接管已取消，等待处理迟到的回复"
            if not self.future.done():
                return
            try:
                response = self.future.result()
            except Exception:
                self._quarantine_claim(now)
                return
            client.accept_claim(response)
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
        snapshot = client.snapshot()
        if self.phase == "feedback":
            # 首个本会话状态可能晚于拨杆。记住撤回的手势，健康反馈到达后不能复活它。
            if self.exiting or not sample.neutral or sample.switch != "control" or sample.mode == 6:
                self.cancel_claim = "release"
            state, received = snapshot
            if (state is None or received < client.claimed_at or state.owner != client.owner or
                    state.session_id != client.session):
                if now >= self.deadline:
                    self._command("control_lost", now, "未收到本会话的底盘状态。")
                return
        state = client.checked_state(allow_fault=True, snapshot=snapshot)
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
            if (self._poll_stop(now, snapshot) and state.phase == 3 and state.velocity_stream
                    and len(state.drive_channels) == 4 and not any(w.fault for w in state.drive_channels)):
                self._command("release", now, "底盘已打开，四轮已停稳。")
            return
        if not state.velocity_stream:
            self._command("release", now, "请确认底盘已用 measured 配置打开并开放连续速度。")
            return
        if self.exiting:
            self._center_on_exit(snapshot, now)
            return
        selected = (sample.mode, sample.pivot if sample.mode == 4 else None)
        if self.phase == "feedback":
            if self.boot_control:
                if frame_received <= client.claimed_at or not self._boot_ready(snapshot, client.claimed_at):
                    return
            elif not client.stopped_feedback(client.claimed_at, snapshot):
                return
            self.selection = selected if sample.pivot_settled else None
            self.phase, self.status = "drive", "遥控已接管"
            return

        # 模式或圆规支点改变先 halt；等操作完成、反馈停稳且摇杆回中后接受新模式。
        if self.phase in ("halt", "park"):
            if not self._poll_stop(now, snapshot):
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
        if not sample.pivot_settled:
            if self.phase == "drive":
                self._command("halt", now)
            return
        if self.phase == "neutral":
            if sample.neutral and client.stopped_feedback(self.completed, snapshot):
                self.selection = selected
                self.phase, self.status = "drive", "新模式已就绪"
            return
        if selected != self.selection:
            # 已接管但尚未发速度，或上轮 HALT 已完成且仍未再发速度。
            # 只有四驱保持停稳且摇杆在中位，才可直接切换输入映射。
            since = max(client.claimed_at, self.completed or client.claimed_at)
            if (self.stream is None and sample.neutral and state.phase == 3 and len(state.drive_channels) == 4
                    and not any(w.fault for w in state.drive_channels) and client.stopped_feedback(since, snapshot)):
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
            snapshot = client.snapshot()
            try:
                state = client.fresh_state(snapshot)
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
            elif frame_received < snapshot[1] or not self._boot_ready(snapshot):
                self.status = "等待底盘就绪、四轮停稳及新的遥控回中帧"
                return

        command = "claim_boot" if self.auto_claim else "claim"
        self.auto_claim = self.ready_edge = False
        self.cancel_claim = None
        client.lost = False
        self.phase, self.status = "claim", "等待接管回复"
        self.deadline = now + 1.0
        self.future = None
        try:
            self.future = client.send(command)
        except Exception:
            self._quarantine_claim(now)

    def _reset_abort(self, reason, now, *, preempt=False):
        self.reset_gesture = ""
        active = self.phase in ("reset_claim", "reset_owned", "reset_fault")
        if not active and not self.reset_releasing:
            return
        state = self.client.snapshot()[0]
        fault = state.fault_message if state and state.fault else "无当前锁存"
        message = f"H16 复位转人工：{reason}（{self.phase}，会话 {self.client.session}，票据 {self.operation}，{fault}）"
        self.saw_maintenance = False
        self.reset_cooldown = now + 10.0
        self.reset_manual = self.status = message
        print(message, flush=True)
        self.reset_releasing = self.auto_claim = self.ready_edge = False
        if self.phase == "reset_claim" and self.future is not None:
            self._quarantine_claim(now)
        if active and not preempt:
            if self.client.session:
                self._command("release", now, message)
            else:
                self._idle(message)

    def _reset_tick(self, sample, now, frame_received):
        client = self.client
        if self.reset_cooldown:
            if not self.reset_manual and self.reset_epoch < client.fault_changed_at <= self.reset_cooldown:
                self.saw_maintenance = False
                self.reset_manual = self.status = "H16 复位后 10 秒内再次锁存，须人工检查。"
                print(self.status, flush=True)
                self.ready_edge = self.auto_claim = False
                if self.phase == "claim":
                    self._quarantine_claim(now)
                elif client.session and self.phase not in ("stop", "release", "control_lost", "blocked"):
                    self._command("release", now, self.reset_manual)
            elif now >= self.reset_cooldown:
                self.reset_cooldown = 0.0
        active = self.phase in ("reset_claim", "reset_owned", "reset_fault")
        switches = sample.reset_switches if sample is not None and sample.reset_batch_ok else None
        frame_gap = frame_received - self.reset_frame
        self.reset_frame = max(self.reset_frame, frame_received)
        if self.reset_manual and self.phase == "idle":
            snapshot = client.snapshot()
            state = snapshot[0]
            self.status = self.reset_manual
            if feedback_age_limit(snapshot) >= 0:
                if state.owner and state.owner != client.owner and state.session_id:
                    self.saw_maintenance = True
                elif (self.saw_maintenance and not state.owner and not state.session_id and not state.fault
                      and self._boot_ready(snapshot)):
                    self.reset_epoch = client.fault_changed_at
                    self.reset_manual = ""
                    self._idle("维护端已交权，底盘就绪；请回中并重新拨 SW1。")
            return True
        if not active and (self.phase != "idle" or self.reset_cooldown or switches is None):
            self.reset_gesture = ""
            return False
        snapshot = client.snapshot()
        state = snapshot[0]
        # velocity_stream 首次置位于正式 open 完成后；断开/未完成打开不能凭旧轮样本复位。
        eligible = (state is not None and state.mode == 1 and state.velocity_stream
                    and self._healthy_wheels(snapshot)
                    and all(math.isfinite(w.absolute_deg) for w in state.steering_by_id)
                    and {(w.controller, w.channel) for w in state.drive_channels} == {(0, 0), (0, 1), (1, 0), (1, 1)})
        faulted = eligible and state.phase == 6 and state.fault
        if active:
            try:
                if (not eligible or self.exiting or switches != (0, 0) or not 0 <= now - frame_received < 0.2
                        or client.fault_changed_at != self.reset_epoch):
                    raise RuntimeError("输入、轮反馈或锁存状态已变化")
                if now >= self.deadline:
                    raise TimeoutError("维护会话、复位票据或终态反馈超时")
                if self.phase == "reset_claim":
                    if not faulted or not state.stopped or (state.owner and state.owner != client.owner):
                        raise RuntimeError("接管期间停稳或所有者已变化")
                    if self.future.done():
                        response = self.future.result()
                        if not response.accepted or not response.session_id:
                            self.future = None
                            raise RuntimeError(response.message or "维护接管未获授权")
                        client.accept_claim(response)
                        self.phase, self.deadline = "reset_owned", now + 1.0
                    return True
                if client.lost or not client.active or not client.session:
                    raise RuntimeError("维护会话已失效")
                if self.phase == "reset_owned" and not state.owner and not state.session_id:
                    return True  # CLAIM 回执可能先于包含新 owner 的状态。
                if state.owner != client.owner or state.session_id != client.session:
                    raise RuntimeError("维护会话已变更")
                if self.phase == "reset_owned":
                    if not faulted or not state.stopped:
                        raise RuntimeError("提交复位前锁存或停稳条件已变化")
                    if self._healthy_wheels(snapshot, client.claimed_at):
                        self._command("reset_fault", now)
                    return True
                if not (faulted or (state.phase == 3 and not state.fault)):
                    raise RuntimeError("复位期间底盘离开故障或就绪态")
                # SDK 执行 RESET 会清 stopped 并重新累计 200 ms。只接受查询成功后的新实测。
                if self._poll_stop(now, snapshot) and state.phase == 3 and not state.fault:
                    if self._healthy_wheels(snapshot, math.nextafter(self.completed, math.inf)):
                        self.reset_cooldown = now + 10.0
                        self.reset_releasing = True
                        self._command("release", now, "故障复位已验证就绪并实停。")
            except Exception as exc:
                self._reset_abort(str(exc), now)
            return True

        if (not faulted or not state.stopped or state.owner or state.session_id or client.session
                or self.exiting or not 0 <= now - frame_received < 0.2):
            self.reset_gesture = ""
            return False
        # 缓存的中位、故障发生前的帧、同一批中的多个边沿均不能给手势计时。
        epoch = client.fault_changed_at
        if self.reset_epoch != epoch:
            self.reset_gesture = ""
            self.reset_epoch = epoch
        if frame_gap <= 0 or frame_received <= epoch:
            return True
        if frame_gap >= 0.2:
            self.reset_gesture = ""
        if switches == (0, 0):
            if self.reset_gesture == "return":
                self.reset_gesture = ""
                self.auto_claim = self.ready_edge = client.lost = False
                self.phase, self.status = "reset_claim", "等待故障复位维护会话"
                self.deadline, self.future = now + 1.0, None
                try:
                    self.future = client.send("claim")
                except Exception as exc:
                    self._reset_abort(str(exc), now)
                    self._quarantine_claim(now)
            else:
                self.reset_gesture = "armed"
        elif switches == (1, -1) and self.reset_gesture == "armed":
            self.reset_gesture, self.reset_hold_at = "holding", frame_received
        elif switches == (1, -1) and self.reset_gesture == "holding":
            if frame_received - self.reset_hold_at >= 2.0:
                self.reset_gesture = "return"
        elif switches[0] == -1 or switches[1] == 1 or self.reset_gesture == "holding":
            self.reset_gesture = ""
        return True

    def _boot_ready(self, snapshot, since=0.0):
        # 接管前等开机打开完成；接管后用采样年龄确认四轮都在本会话内重新测得。
        state = snapshot[0]
        if state.phase != 3 or state.mode != 1 or not state.velocity_stream or not state.stopped:
            return False
        return self._healthy_wheels(snapshot, since)

    @staticmethod
    def _healthy_wheels(snapshot, since=0.0):
        state = snapshot[0]
        steering, drives = state.steering_by_id, state.drive_channels
        max_age = feedback_age_limit(snapshot, since)
        return (len(steering) == len(drives) == 4 and {w.id for w in steering} == {1, 2, 3, 4}
                and all(w.valid and not w.fault and 0 <= w.age_s <= max_age for w in (*steering, *drives))
                and all(w.calibrated and math.isfinite(w.angle_rad) for w in steering)
                and all(math.isfinite(w.motor_rpm) and abs(w.motor_rpm) <= 0.5 for w in drives))

    def _center_on_exit(self, snapshot, now):
        # 和遥控接收共用一条非阻塞循环；等待 SDK 操作时，失联或 SW1 停止仍优先。
        if self.phase in ("drive", "neutral"):
            self._command("halt", now)
            return
        state = snapshot[0]
        steering, drives = state.steering_by_id, state.drive_channels
        max_age = feedback_age_limit(snapshot)
        if ({w.id for w in steering} != {1, 2, 3, 4} or len(steering) != 4 or len(drives) != 4
                or any(not w.valid or w.fault or not 0 <= w.age_s <= max_age for w in (*steering, *drives))
                or any(not w.calibrated or not math.isfinite(w.angle_rad) for w in steering)
                or any(not math.isfinite(w.motor_rpm) for w in drives)):
            raise RuntimeError("四轮转向或驱动反馈异常")
        # SET_STEERING 内部会重新累计 stopped 的 200 ms 静止窗口，此处看实际驱动转速。
        if self.phase == "set_steering" and any(abs(w.motor_rpm) > 0.5 for w in drives):
            raise RuntimeError("回正期间底盘未保持停稳")
        if not self._poll_stop(now, snapshot):
            return
        # 只接受完成回执之后重新采到的轮角和转速，排除重复发布的旧测量。
        max_age = feedback_age_limit(snapshot, self.completed)
        if any(w.age_s > max_age for w in steering):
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
        if self.releasing_open and self.phase in ("stop", "release", "control_lost"):
            while not self._poll_stop(time.monotonic()):
                time.sleep(0.02)
            self._idle("打开操作已撤销，会话已结束。")
            return
        if lost and client.session and client.release_request is None:
            client.lose("H16 监视结束", report=False)
        if client.session or client.release_request is not None:
            client.release()
