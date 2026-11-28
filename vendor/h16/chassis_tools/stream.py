"""Check each target receipt and observe one operation plus the latest target."""
import time

from .client import LatchedFault


class VelocityStream:
    def __init__(self, client, *, change_period=0.1):
        self.client = client
        self.change_period = change_period
        self.last_target = None
        self.next_change_at = None
        self.pending = None
        self.query = None
        self.latest = 0
        self.sent = self.queried = 0.0
        self.status = "No target sent"

    # 每次发送都检查受理；正在查询的票据查到终态，其余目标只保留最新一个。
    def tick(self, velocity, reference=(0.0, 0.0)):
        now = time.monotonic()
        limit = min(0.5, self.client.lease / 2)
        if self.pending is not None:
            if self.pending.done():
                response = self.pending.result()
                self.pending = None
                if response.session_id != self.client.session:
                    raise RuntimeError("Velocity receipt belongs to another session")
                if response.fault_latched:
                    raise LatchedFault(response.message)
                if not response.accepted:
                    raise RuntimeError("Target rejected: " + response.message)
                if not response.operation_id:
                    raise RuntimeError("Target accepted without operation ID")
                self.latest = response.operation_id
            elif now - self.sent > limit:
                self.client.lose("Velocity response timeout")
                raise TimeoutError("Velocity outcome unknown; request not retried")
        if self.query is not None:
            operation, future = self.query
            if future.done():
                result = future.result()
                self.status = f"operation={operation} progress={result.progress}: {result.message}"
                if result.fault_latched:
                    raise LatchedFault(result.message)
                if result.progress == 3 or (result.progress == 4 and "supersed" in result.message.lower()):
                    self.query = None
                    if self.latest == operation:
                        self.latest = 0
                elif result.progress in (0, 4, 5, 6):
                    raise RuntimeError(self.status)
                elif now - self.queried >= 0.03:
                    self.query = operation, self.client.query_operation(operation)
                    self.queried = now
            elif now - self.queried > limit:
                self.client.lose("Operation query timeout")
                raise TimeoutError("Cannot observe target execution")
        if self.latest and self.query is None and now - self.queried >= 0.03:
            self.query = self.latest, self.client.query_operation(self.latest)
            self.queried = now
        # 连续拨杆时按输入端节拍发送最新目标，保持同一目标时只需定期续发。
        target = tuple(velocity), tuple(reference)
        changed = target != self.last_target
        interval = self.change_period if changed else 0.1
        send_at = self.sent + min(interval, self.client.lease / 4)
        self.next_change_at = send_at if changed and now < send_at else None
        if self.pending is None and now >= send_at:
            vx_mps, vy_mps, yaw_rate_radps = velocity
            self.pending = self.client.send("set_velocity", vx_mps=vx_mps,
                                            vy_mps=vy_mps, yaw_rate_radps=yaw_rate_radps,
                                            reference_x_m=reference[0], reference_y_m=reference[1])
            self.sent = time.monotonic()
            self.last_target = target
