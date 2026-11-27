"""Private per-step scoreboard tail. H16 feedback can precede WorldUpdateEnd by one step."""


class NativeScore:
    def __init__(self,path):
        self.stream=path.open("r")
        self.columns=self.stream.readline().strip().split(",")
        for name in ("step","sim_ns","x","y","roll","pitch","yaw","body_obstacle","obstacle_mask","mask"):
            if name not in self.columns:raise ValueError(f"missing scorer column {name}")
        self.pending=None

    def begin(self,t):
        self.stream.seek(0,2)
        self.pending=None
        self.floor=round(t*1e9)
        self.last=self.floor
        self.steps=self.full=0

    def read(self,t,clearance):
        end=round(t*1e9)
        contact=False
        while True:
            line=self.pending if self.pending is not None else self.stream.readline()
            self.pending=None
            if not line:break
            if not line.endswith("\n"):raise RuntimeError("partial flushed native step")
            row=dict(zip(self.columns,line.strip().split(",")))
            ns=int(row["sim_ns"])
            if ns<=self.floor:continue
            if ns>end:
                self.pending=line
                break
            if ns-self.last!=1_000_000:raise RuntimeError(f"native step gap: {self.last} to {ns}")
            self.last=ns
            self.steps+=1
            self.full+=int(int(row["mask"])==15)
            clearance.sample(row,int(row["step"]),ns,True)
            contact|=bool(int(row["body_obstacle"]) or int(row["obstacle_mask"]))
        if end-self.last>1_000_001:raise RuntimeError(f"native scorer is stale at {t}: {self.last}")
        return contact

    def close(self):
        self.stream.close()
