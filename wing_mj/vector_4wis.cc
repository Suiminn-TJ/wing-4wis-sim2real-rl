#ifdef __CUDACC__
#define INLINE __device__ __forceinline__
#else
#include <math.h>
#include <omp.h>
#define INLINE inline
#endif

// Every lane runs one complete macro option. Internal samples are 20 ms.
constexpr float PI = 3.141592653589793f, DT = .02f, LIMIT = 100 * PI / 180;
constexpr float RPM = 2 * PI * .0535f / 60;
constexpr int TICKS = 6750, STATE = 112, RESULT = 6;
enum Channel { X, Y, H, OX, OY, OH, LEG, CLOCK, MODE, PIVOT_X, PIVOT_Y, SWITCH,
               DWELL, QUALIFIED, EXITING, LINE, STILL, HEAD, MU, STEER, DELAY, GAIN,
               A = 22, R = 26, VX = 30, VY, W, RING = 33, WIRE = 88, TRUTH_DWELL = 108 };

INLINE float clip(float x, float lo, float hi) { return fmaxf(lo, fminf(hi, x)); }
INLINE float wrap(float x) {
    while (x > PI) x -= 2 * PI;
    while (x < -PI) x += 2 * PI;
    return x;
}

INLINE float edge(const float* map, const float* scene, float x, float y) {
    int i = int(floorf((x - scene[15]) * 20 + .5f));
    int j = int(floorf((y - scene[16]) * 20 + .5f));
    int width = int(scene[17]), height = int(scene[18]);
    return i >= 0 && i < width && j >= 0 && j < height ? map[j * width + i] : -1.f;
}
INLINE float post(const float* scene, float x, float y, float c, float s) {
    float dx = scene[12] - x, dy = scene[13] - y;
    float a = fabsf(c * dx + s * dy) - .26f, b = fabsf(-s * dx + c * dy) - .21f;
    return hypotf(fmaxf(a, 0.f), fmaxf(b, 0.f)) + fminf(fmaxf(a, b), 0.f) - .12f;
}
INLINE float clearance(const float* scene, const float* map, float x, float y, float c, float s) {
    return fminf(edge(map, scene, x, y) - .34f, post(scene, x, y, c, s));
}
INLINE int old(const float* q) { return (int(q[HEAD]) + 5 - int(q[DELAY])) % 5; }
INLINE float heading(const float* scene, int leg) { return leg ? scene[14] : -PI / 6; }
INLINE void local(float dx, float dy, float c, float s, float& f, float& l) {
    f = c * dx + s * dy;
    l = c * dy - s * dx;
}
INLINE void goal(const float* scene, int leg, const float* measured, float& f, float& l, float& err) {
    local(scene[2 * leg] - measured[0], scene[2 * leg + 1] - measured[1],
          cosf(measured[2]), sinf(measured[2]), f, l);
    err = wrap(heading(scene, leg) - measured[2]);
}
INLINE void record(float* q) {
    float* p = q + RING + int(q[HEAD]) * 11;
    p[0] = q[OX]; p[1] = q[OY]; p[2] = q[OH];
    for (int i = 0; i < 4; ++i) { p[3 + i] = q[A + i]; p[7 + i] = q[R + i]; }
}
INLINE float phi(const float* scene, const float* q) {
    const int leg = int(q[LEG]);
    float d = hypotf(q[X] - scene[0], q[Y] - scene[1]);
    float remaining = (leg ? 0.f : d), head = heading(scene, leg), total = 0.f;
    for (int k = leg > 0 ? leg : 1; k < 5; ++k) {
        float dx = scene[2 * k] - scene[2 * k - 2], dy = scene[2 * k + 1] - scene[2 * k - 1];
        float len = hypotf(dx, dy);
        remaining += len; total += len;
        if (k == leg)
            remaining -= clip(((q[X] - scene[2*k-2]) * dx + (q[Y] - scene[2*k-1]) * dy) / len, 0.f, len);
    }
    if (leg == 1) {
        float t = clip((d - .03f) / .1f, 0.f, 1.f);
        t = t*t*(3.f-2.f*t);
        remaining = (1.f-t)*(total+d) + t*remaining;
        head = -PI/6 + t*wrap(head+PI/6);
    }
    return -remaining / .22f - fabsf(wrap(head - q[H])) / .30f;
}

INLINE void primitive(int a, int leg, float f, float l, float err, bool& line,
                      float& vx, float& vy, float& w) {
    vx = vy = w = 0;
    float d = hypotf(f, l);
    if (a == 6 || ((leg == 0 || leg == 4) && d <= (leg ? .008f : .030f)
                    && fabsf(err) <= (leg ? PI/60 : PI/120))) return;
    w = clip(1.6f * err, -.30f, .30f);
    if (a >= 2 && a <= 4) return;
    const float cruise = leg ? .22f : .16f;
    if (a == 0) {
        if (d < .023f) return;
        float bearing = atan2f(l, f);
        if (fabsf(bearing) > .48f) { w = clip(1.6f * bearing, -.30f, .30f); return; }
        float curvature = 2 * sinf(bearing) / fmaxf(.12f, d);
        vx = fminf(fminf(cruise, .85f*d), .30f / fmaxf(.001f, fabsf(curvature)));
        w = vx * curvature;
        return;
    }
    if (leg == 4 && d <= .22f) {
        line = (fabsf(l) <= .004f && fabsf(err) <= PI/180) ||
               (line && a == 5 && fabsf(err) <= PI/60 && fabsf(l) + fabsf(f*sinf(err)) <= .008f);
        if (line) { vx = clip(.85f*f, -.22f, .22f); w = 0; return; }
        f -= copysignf(fminf(.06f, sqrtf(fmaxf(0.f, .22f*.22f-l*l))), f);
        d = hypotf(f,l);
    } else if (a == 5 && d < (leg ? .017f : .014f)) {
        if (fabsf(err) <= PI/120) w = 0;
        return;
    }
    float scale = d > 0 ? fminf(.85f, cruise/d) : 0;
    vx = scale*f; vy = scale*l;
    if (a == 1) w = 0;
}

INLINE int advance(float* q, const float* scene, const float* map, int action, float* result) {
    const float before = phi(scene, q);
    const int start = int(q[CLOCK]), first_leg = int(q[LEG]);
    const bool rotation = action >= 2 && action <= 4;
    const int desired = action >= 4 ? action : action + 1;
    float minimum = 100.f;
    int active = 0, outcome = 0;
    do {
        int leg = int(q[LEG]);
        const float* p = q + RING + old(q)*11;
        float f,l,err,vx,vy,w,px=0,py=0;
        bool line = q[LINE] != 0;
        goal(scene,leg,p,f,l,err);
        primitive(action,leg,f,l,err,line,vx,vy,w);
        q[LINE] = line;
        bool moving = vx != 0 || vy != 0 || w != 0;
        bool changed = moving && int(q[MODE]) != desired;
        if (changed && !q[SWITCH]) q[SWITCH] = q[STILL] >= 10 ? 1 : 15;
        if (q[SWITCH] > 0) {
            vx=vy=w=0;
            if (q[SWITCH] > 1 || q[STILL] >= 10) --q[SWITCH];
            if (!q[SWITCH]) q[MODE]=desired;
        } else if (moving && rotation) {
            if (action >= 3) {
                px = copysignf(.185f,w);
                py = copysignf(action == 3 ? .130f : -.130f, w) * (action == 3 ? 1.f : -1.f);
            }
        }
        q[PIVOT_X] = px / .185f; q[PIVOT_Y] = py / .130f;
        float cc = cosf(p[2]), ss = sinf(p[2]);
        // The planar range surrogate uses occupied geometry and a 0.30 s public sweep.
        float xx = p[0] + .30f*(cc*vx - ss*vy), yy = p[1] + .30f*(ss*vx + cc*vy);
        float swept = clearance(scene,map,xx,yy,cosf(p[2]+.30f*w),sinf(p[2]+.30f*w));
        if (swept < .075f && action == 5 && leg > 0 && !q[EXITING]) {
            float speed = fminf(.10f, hypotf(vx,vy)), best = -1.f, tx = 0.f, ty = 0.f;
            float direction = atan2f(vy,vx);
            for (int k=-3;k<=3;++k) {
                if (!k) continue;
                float side = direction + k * (PI/7);
                float dx = speed*cosf(side), dy = speed*sinf(side);
                float mx = .30f*(cc*dx - ss*dy), my = .30f*(ss*dx + cc*dy);
                float m = clearance(scene,map,p[0]+mx,p[1]+my,cc,ss);
                float score = fminf(.16f,m) + .02f*cosf(k*(PI/7));
                if (m >= .065f && score > best) { tx = dx; ty = dy; best = score; }
            }
            vx = tx; vy = ty; w = 0;
        } else if (swept < .055f || q[EXITING]) {
            vx=vy=w=0;
        }
        if (!q[SWITCH]) ++active;
        int present = int(q[HEAD]), delayed = old(q);
        float* wire = q + WIRE + 4*present;
        wire[0] = vx + py*w; wire[1] = vy - px*w; wire[2] = w;
        const float* cmd = q + WIRE + 4*delayed;
        float u=0,v=0,r=0,maxrpm=0,maxang=0;
        for (int k=0;k<4;++k) {
            float x = k < 2 ? .185f : -.185f, y = k%2 ? -.130f : .130f;
            float ax = cmd[0] - y*cmd[2], ay = cmd[1] + x*cmd[2];
            float speed = hypotf(ax,ay), angle=q[A+k], rpm=q[R+k];
            float steer = angle, ref=0;
            if (speed > 1e-6f) {
                steer = atan2f(ay,ax);
                float opposite = wrap(steer+PI);
                if (fabsf(steer)>LIMIT || (fabsf(opposite)<=LIMIT && fabsf(opposite-angle)<fabsf(steer-angle))) {
                    steer=opposite; speed=-speed;
                }
                ref = speed/RPM;
            } else if (q[EXITING] && q[STILL]>=10) {
                steer=0.f;
            }
            float da = steer-angle;
            if (fabsf(da)>q[STEER]+1e-5f || ref*rpm<0) ref=0;
            if (fabsf(rpm)<=.5f || fabsf(da)<=q[STEER])
                angle += clip(da,-q[STEER],q[STEER]);
            float rate = fabsf(ref) <= fabsf(rpm) ? 180.f : 125.f;
            rpm += clip(ref-rpm,-rate*DT,rate*DT);
            q[A+k]=angle; q[R+k]=rpm;
            maxrpm=fmaxf(maxrpm,fabsf(rpm)); maxang=fmaxf(maxang,fabsf(angle));
            ax=RPM*rpm*cosf(angle); ay=RPM*rpm*sinf(angle);
            u+=ax*.25f; v+=ay*.25f; r+=(x*ay-y*ax)/(4*(.185f*.185f+.130f*.130f));
        }
        q[STILL] = maxrpm<=.5f ? q[STILL]+1 : 0;
        const float slip=clip(q[GAIN]-.045f*(1-q[MU])*hypotf(u,v)/.22f,.75f,1.05f);
        float dvx=slip*u-q[VX], dvy=slip*v-q[VY], acceleration=hypotf(dvx,dvy);
        float traction=fminf(1.f, 9.81f*q[MU]*DT/fmaxf(1e-6f,acceleration));
        q[VX]+=traction*dvx; q[VY]+=traction*dvy; q[W]=r*slip;
        q[H]=wrap(q[H]+DT*q[W]); q[OH]=wrap(q[OH]+DT*(q[W]+.003f*(1-q[MU])*u));
        cc=cosf(q[H]); ss=sinf(q[H]);
        q[X]+=DT*(cc*q[VX]-ss*q[VY]); q[Y]+=DT*(ss*q[VX]+cc*q[VY]);
        cc=cosf(q[OH]); ss=sinf(q[OH]);
        q[OX]+=DT*(cc*u-ss*v); q[OY]+=DT*(ss*u+cc*v);
        q[HEAD]=(present+1)%5; ++q[CLOCK]; record(q);
        float current=clearance(scene,map,q[X],q[Y],cosf(q[H]),sinf(q[H]));
        minimum=fminf(minimum,current);
        p=q+RING+old(q)*11;
        goal(scene,leg,p,f,l,err);
        const float dist=hypotf(f,l);
        if (current<.05f) outcome=3;
        else if (q[CLOCK]>=TICKS) outcome=2;
        else if (q[EXITING]) {
            if (++q[EXITING]>=51 && maxang<=PI/180 && maxrpm<=.5f)
                outcome=q[QUALIFIED]==2 ? 1 : 4;
        } else if (leg==0 || leg==4) {
            bool slow=true;
            for (int k=0;k<4;++k) slow &= fabsf(p[7+k])<=.5f;
            q[DWELL] = slow && dist <= (leg ? .008f : .03f) && fabsf(err)<=(leg ? PI/60 : PI/120)
                       ? q[DWELL]+1 : 0;
            bool truth = maxrpm<=.5f &&
                         hypotf(q[X]-scene[2*leg],q[Y]-scene[2*leg+1])<=(leg ? .05f : .03f) &&
                         fabsf(wrap(heading(scene,leg)-q[H]))<=(leg ? PI/60 : PI/120);
            q[TRUTH_DWELL] = truth ? q[TRUTH_DWELL]+1 : 0;
            if (q[DWELL]>=26) {
                q[QUALIFIED] += q[TRUTH_DWELL]>=26;
                if (!leg) q[LEG]=1;
                else q[EXITING]=1;
                q[DWELL]=q[TRUTH_DWELL]=0;
            }
        } else if (dist<=.03f) {
            ++q[LEG];
        }
        if (outcome || (!q[EXITING] && (q[LEG]!=first_leg ||
            (action==6 ? q[STILL]>=10 && q[CLOCK]-start>=10 :
             rotation ? (active>=150 || (active>0 && fabsf(err)<PI/60)) : active>=75)))) break;
    } while (q[CLOCK]-start<225);
    const float tau=DT*(q[CLOCK]-start);
    const float shaping=(outcome ? 0.f : powf(.99f,tau)*phi(scene,q))-before;
    result[0]=-tau+shaping+15.f*(first_leg==0&&q[LEG]>0&&q[QUALIFIED])+
              (outcome==1 ? 40.f : outcome==2 ? -20.f : outcome==3 ? -50.f : 0.f);
    result[1]=tau; result[2]=float(outcome); result[3]=minimum; result[4]=shaping;
    result[5]=float(q[CLOCK]-start);
    return outcome;
}

INLINE void step_lane(float* state,const float* scene,const float* map,const long long* action,float* output,int i) {
    float* row = output+i*RESULT;
    if (action[i] < 0) {
        for (int k=0;k<RESULT;++k) row[k]=0.f;
        return;
    }
    advance(state+i*STATE, scene, map, int(action[i]), row);
}
#ifdef __CUDACC__
extern "C" __global__ void batch_step(float* state,const float* scene,const float* map,
                                      const long long* action,float* output,int n,int) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) step_lane(state,scene,map,action,output,i);
}
#else
extern "C" void batch_step(float* state,const float* scene,const float* map,
                           const long long* action,float* output,int n,int threads) {
    #pragma omp parallel for num_threads(threads)
    for (int i=0;i<n;++i) step_lane(state,scene,map,action,output,i);
}
#endif
