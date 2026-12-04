#ifdef __CUDACC__
#define FN __device__ __forceinline__
#define KERNEL extern "C" __global__
#else
#include <cmath>
#define FN inline
#define KERNEL extern "C"
#endif

// V3 corridor dynamics use the 20 ms planar 4WIS surrogate. Private episode
// truth, delayed public feedback, and the command FIFO have separate channels.
constexpr float PI=3.141592653589793f, DT=.02f, RPM=.0535f*2*PI/60, ANG=100*PI/180;
constexpr int STATE=136, FRAME=15, FEEDBACK=32, WIRE=107, GAIN=132, GOAL_MODE=133;
constexpr int OBS=213, LIVE=225, DENSE=20;

enum { X,Y,H,OX,OY,OH,U,V,R,DU,DV,DW,A,RATE=16,MODE=20,CLOCK,HEAD,MU,STEER,DELAY,
       CURSOR,TRUE_CURSOR,DWELL,EXIT,SWITCH,STILL };

struct Route {
    const float* row;
    int n;
    float length;
    bool cap;
    FN float ds() const { return length/(n-1); }
};

FN float clip(float x,float low,float high) { return fminf(high,fmaxf(x,low)); }
FN int min_i(int a,int b) { return a<b?a:b; }
FN int max_i(int a,int b) { return a>b?a:b; }
FN float wrap(float x) {
    while (x>PI) x-=2*PI;
    while (x< -PI) x+=2*PI;
    return x;
}
FN float sign(float x) { return x>=0?1.f:-1.f; }

FN Route route(const float* geometry,const float* meta,int stride,int which) {
    return {geometry+which*stride*6,int(meta[which*3]),meta[which*3+1],meta[which*3+2]>0};
}
FN void sample(const Route& r,float s,float* out) {
    const float x=clip(s/r.ds(),0.f,float(r.n-1));
    const int i=min_i(int(x),r.n-2);
    const float t=x-i;
    for (int j=0;j<6;j++) out[j]=(1-t)*r.row[6*i+j]+t*r.row[6*(i+1)+j];
}
FN float project(const Route& r,const float* p,float cursor) {
    const int lo=max_i(0,int((cursor-.30f)/r.ds()));
    const int hi=min_i(r.n-1,int((cursor+.85f)/r.ds())+1);
    float best=1.e20f, station=cursor;
    for (int i=lo;i<hi;i++) {
        const float* a=r.row+6*i;
        const float x=a[6]-a[0],y=a[7]-a[1],dx=p[0]-a[0],dy=p[1]-a[1];
        const float t=clip((dx*x+dy*y)/fmaxf(1.e-12f,x*x+y*y),0.f,1.f);
        const float e=(dx-t*x)*(dx-t*x)+(dy-t*y)*(dy-t*y);
        if (e<best) { best=e; station=(i+t)*r.ds(); }
    }
    return fminf(r.length,station);
}
FN float clearance(const Route& r,const float* p,float s,bool survey,float* lateral) {
    float ref[6]; sample(r,s,ref);
    const float dx=p[0]-ref[0],dy=p[1]-ref[1];
    const float y=-sinf(ref[2])*dx+cosf(ref[2])*dy;
    const float h=wrap(p[2]-ref[2]);
    const float support=.20f*fabsf(cosf(h))+.25f*fabsf(sinf(h));
    float gap=fminf(ref[4]-y,ref[5]+y)-support;
    if (r.cap) {
        const float* last=r.row+6*(r.n-1);
        const float along=(last[0]-p[0])*cosf(last[2])+(last[1]-p[1])*sinf(last[2]);
        const float err=wrap(p[2]-last[2]);
        gap=fminf(gap,.44f+along-.25f*fabsf(cosf(err))-.20f*fabsf(sinf(err)));
    }
    if (lateral) *lateral=y;
    // The planar examiner subtracts the footprint interpolation error on a
    // curved section. Native acceptance uses the independent wall examiner.
    return gap - (survey?.020f:fminf(.045f,.038f*fabsf(ref[3])));
}
FN void local(float x,float y,float h,float& f,float& l) {
    const float c=cosf(h),s=sinf(h);
    f=c*x+s*y; l=c*y-s*x;
}
FN void goal(const Route& r,const float* p,float station,float* target) {
    float target_pose[6],heading[6];
    const float speed=hypotf(p[3],p[4]);
    sample(r,station+clip(.28f+.40f*speed,.28f,.55f),target_pose);
    sample(r,station+.20f,heading);
    local(target_pose[0]-p[0],target_pose[1]-p[1],p[2],target[0],target[1]);
    target[2]=wrap(heading[2]-p[2]);
    target[3]=target_pose[3];
}
FN bool stationary(const float* p) {
    for (int k=0;k<4;k++) if (fabsf(p[10+k])>.5f) return false;
    return true;
}
FN void motion(const Route& r,const float* p,float station,int action,float* out) {
    for (int k=0;k<5;k++) out[k]=0.f;
    if (action==6) return;
    float loc[4]; goal(r,p,station,loc);
    const float range=hypotf(loc[0],loc[1]);
    const float gap=clearance(r,p,station,true,nullptr);
    const float speed=hypotf(p[3],p[4]);
    const float remain=fmaxf(0.f,r.length-station);
    if (remain<.025f && range<.014f && fabsf(loc[2])<PI/60) return;
    float cap=fminf(.62f, sqrtf(.60f*.30f*9.81f/fmaxf(.001f,fabsf(loc[3]))));
    cap=fminf(cap, (25*2*PI/60)/fmaxf(.001f,fabsf(loc[3])));
    cap=fminf(cap,clip(2.8f*(gap-.055f),0.f,.62f));
    cap=fminf(cap,sqrtf(2*.38f*fmaxf(0.f,range-.005f)));
    if (remain<.25f) cap=fminf(cap,.18f);
    if (action==0) {
        const float bearing=atan2f(loc[1],loc[0]);
        const float curve=2*sinf(bearing)/fmaxf(.12f,range);
        if (fabsf(bearing)<.72f)
            out[0]=fminf(fminf(cap,2.6f*range),.30f/fmaxf(.001f,fabsf(curve)));
        out[2]=out[0]>0.f?out[0]*curve:clip(1.6f*bearing,-.30f,.30f);
    } else if (action==1 || action==5) {
        const float gain=fminf(2.6f,cap/fmaxf(.001f,range));
        out[0]=gain*loc[0]; out[1]=gain*loc[1];
        if (action==5) out[2]=clip(1.6f*loc[2],-.30f,.30f);
    } else {
        out[2]=clip(1.6f*loc[2],-.30f,.30f);
        if (action==3 || action==4) {
            out[3]=sign(out[2]);
            out[4]=(action==3?1.f:-1.f)*out[3];
        }
    }
    const float time=.18f+fminf(.52f,speed/(2*.38f));
    const float vx=out[0]+.13f*out[4]*out[2],vy=out[1]-.185f*out[3]*out[2];
    const float c=cosf(p[2]),s=sinf(p[2]);
    const float test[3]={p[0]+time*(c*vx-s*vy),p[1]+time*(s*vx+c*vy),wrap(p[2]+time*out[2])};
    if (clearance(r,test,project(r,test,station),true,nullptr)<.055f) {
        for (int k=0;k<3;k++) out[k]=0.f;
    }
}
FN void masks(const Route& r,const float* p,float station,float* out) {
    const float gap=clearance(r,p,station,true,nullptr);
    float loc[4]; goal(r,p,station,loc);
    const bool moving=fabsf(loc[2])>=PI/60;
    const bool available=gap>=.057f;
    out[0]=available && (r.length-station>.045f || loc[0]>.022f);
    out[1]=out[5]=available;
    out[2]=available && moving && gap>.088f;
    out[3]=out[4]=available && moving && gap>.155f;
    out[6]=!stationary(p)||!available;
}
FN const float* reading(const float* q) {
    return q+FEEDBACK+((int(q[HEAD])+5-int(q[DELAY]))%5)*FRAME;
}
FN void record(float* q) {
    float* p=q+FEEDBACK+int(q[HEAD])*FRAME;
    for (int k=0;k<3;k++) { p[k]=q[OX+k]; p[3+k]=q[DU+k]; }
    for (int k=0;k<8;k++) p[6+k]=q[A+k];
    p[14]=q[MODE];
}
FN void history(const float* first,const float* last,float tau,float* out) {
    for (int j=0;j<4;j++) { out[j]=(last[6+j]-first[6+j])/(2*ANG); out[4+j]=(last[10+j]-first[10+j])/900; }
    for (int j=0;j<7;j++) out[8+j]=int(last[14])==1+j;
    out[15]=tau/135;
}

FN void view(const Route& r,const float* p,float station,const float* h,float* x,float* legal,float* old) {
    float section[6]; sample(r,station,section);
    float lateral;
    const float gap=clearance(r,p,station,true,&lateral);
    x[0]=lateral; x[1]=wrap(section[2]-p[2])/PI;
    x[2]=p[3]/2.52f; x[3]=p[4]/2.52f; x[4]=p[5]/.30f;
    x[5]=(r.length-station)/r.length; x[6]=0.f; x[7]=gap; x[8]=1.f;
    for (int k=0;k<12;k++) {
        const float s=station+(k+1)*(3.5f/12);
        float look[6]; sample(r,s,look);
        float* a=x+9+9*k;
        local(look[0]-p[0],look[1]-p[1],p[2],a[0],a[1]);
        a[0]/=3.5f; a[1]/=3.5f; a[2]=wrap(look[2]-p[2])/PI; a[3]=look[3]/3.f;
        const bool valid=s<=r.length;
        a[4]=valid?look[4]-.22f:0.f; a[5]=valid?look[5]-.22f:0.f;
        a[6]=a[7]=a[8]=valid;
        if (valid) x[6]=fmaxf(x[6],fabsf(a[3]));
    }
    for (int k=0;k<96;k++) x[117+k]=h[k];
    for (int k=0;k<OBS;k++) x[k]=clip(x[k],-1,1);
    masks(r,p,station,legal);

    // V2 B3/B4 compatibility, supplied only to the fixed public baselines.
    if (!old) return;
    for (int j=0;j<100;j++) old[j]=0;
    for (int j=0;j<4;j++) {
        old[j]=p[6+j]/ANG; old[4+j]=1-fabsf(old[j]); old[8+j]=p[10+j]/450;
    }
    old[11+int(p[14])]=1;
    old[19]=stationary(p); old[20]=!stationary(p);
    old[21]=1; old[22]=x[2]; old[23]=x[3]; old[24]=x[4]; old[27]=1;
    float loc[4]; goal(r,p,station,loc);
    old[34]=loc[0]/8; old[35]=loc[1]/8;
    float next[6]; sample(r,station+1.10f,next);
    local(next[0]-p[0],next[1]-p[1],p[2],old[36],old[37]);
    old[36]/=8; old[37]/=8;
    if (r.length-station<.29f) { old[36]=old[34]; old[37]=old[35]; }
    old[38]=sinf(loc[2]); old[39]=cosf(loc[2]);
    old[40]=hypotf(loc[0],loc[1])/8;
    old[41]=sinf(next[2]-section[2]); old[42]=cosf(next[2]-section[2]);
    for (int j=43;j<51;j++) old[j]=clip(gap/5,0,1);
    old[51]=1;
    for (int k=0;k<48;k++) old[52+k]=h[48+k];
}

// A 10 Hz surveyed fiducial returns quantized body-frame translation and
// relative yaw. Only the causally corrected odometer goes into the delay FIFO.
FN void tag_correction(const Route& r,const float* truth,float station,float noise,float* odom) {
    float tag[6];
    sample(r,fminf(r.length,roundf(station/.9f)*.9f),tag);
    float forward,left;
    local(tag[0]-truth[0],tag[1]-truth[1],truth[2],forward,left);
    if (!(fabsf(forward)<1.35f && fabsf(left)<.55f)) return;
    forward=roundf((forward+.003f*noise)/.005f)*.005f;
    left=roundf((left-.002f*noise)/.005f)*.005f;
    const float relative=roundf((wrap(tag[2]-truth[2])+.001f*noise)/.0035f)*.0035f;
    const float yaw=wrap(tag[2]-relative);
    odom[0]+=.65f*(tag[0]-cosf(yaw)*forward+sinf(yaw)*left-odom[0]);
    odom[1]+=.65f*(tag[1]-sinf(yaw)*forward-cosf(yaw)*left-odom[1]);
    odom[2]=wrap(odom[2]+.65f*wrap(yaw-odom[2]));
}

FN void integrate(float* q,const float* cmd,bool center,float* steer_rate) {
    float u=0,v=0,r=0,maxrpm=0;
    *steer_rate=0.f;
    const float steering_step=q[STEER]*2*PI/60*DT;
    for (int k=0;k<4;k++) {
        const float x=k<2?.185f:-.185f, y=k%2?-.130f:.130f;
        const float ax=cmd[0]+(.13f*cmd[4]-y)*cmd[2], ay=cmd[1]+(x-.185f*cmd[3])*cmd[2];
        const float speed=hypotf(ax,ay);
        float angle=q[A+k],rpm=q[RATE+k],steer=angle,ref=0;
        if (center) steer=0;
        else if (speed>1.e-6f) {
            steer=atan2f(ay,ax);
            const float opposite=wrap(steer+PI);
            ref=speed/RPM;
            if (fabsf(steer)>ANG || (fabsf(opposite)<=ANG && fabsf(opposite-angle)<fabsf(steer-angle))) {
                steer=opposite; ref=-ref;
            }
        }
        const float bound=center?.5f*DT:steering_step;
        const float da=steer-angle;
        if (fabsf(da)>bound+1.e-5f || ref*rpm<0) ref=0;
        if (fabsf(rpm)<=.5f || fabsf(da)<=bound) {
            const float step=clip(da,-bound,bound);
            angle+=step; *steer_rate=fmaxf(*steer_rate,fabsf(step)/DT);
        }
        const float rate=fabsf(ref)<=fabsf(rpm)?180.f:125.f;
        rpm+=clip(ref-rpm,-rate*DT,rate*DT);
        q[A+k]=angle; q[RATE+k]=rpm;
        maxrpm=fmaxf(maxrpm,fabsf(rpm));
        const float wx=RPM*rpm*cosf(angle),wy=RPM*rpm*sinf(angle);
        u+=wx*.25f; v+=wy*.25f; r+=(x*wy-y*wx)/(4*(.185f*.185f+.130f*.130f));
    }
    q[STILL]=maxrpm<=.5f?q[STILL]+1:0;
    const float slip=clip(q[GAIN]-.045f*(1-q[MU])*hypotf(u,v)/.22f,.75f,1.05f);
    const float du=slip*u-q[U],dv=slip*v-q[V];
    const float traction=fminf(1.f,9.81f*q[MU]*DT/fmaxf(1.e-6f,hypotf(du,dv)));
    q[U]+=traction*du; q[V]+=traction*dv; q[R]=r*slip;
    q[DU]=u; q[DV]=v; q[DW]=q[R]+.003f*(1-q[MU])*u;
    q[H]=wrap(q[H]+DT*q[R]); q[OH]=wrap(q[OH]+DT*q[DW]);
    const float c=cosf(q[H]),s=sinf(q[H]),oc=cosf(q[OH]),os=sinf(q[OH]);
    q[X]+=DT*(c*q[U]-s*q[V]); q[Y]+=DT*(s*q[U]+c*q[V]);
    q[OX]+=DT*(oc*u-os*v); q[OY]+=DT*(os*u+oc*v);
}

FN void advance(const Route& r,float* q,int action,float* h,float* out,float* dense) {
    for (int j=0;j<7;j++) out[j]=0.f;
    if (action<0) return;
    float first[FRAME]; for (int j=0;j<FRAME;j++) first[j]=reading(q)[j];
    const float began=q[CLOCK], before=q[TRUE_CURSOR], saved_mode=q[MODE];
    const int request=action==6?int(q[MODE]):(action==2?3:(action==3||action==4?4:(action==5?5:action+1)));
    const bool rotate=action>=2 && action<=4;
    const int duration=action==6?10:rotate?150:75;
    int active=0, ticks=0, outcome=0;
    float minimum=100.f, penalty=0.f;
    while (ticks<LIVE) {
        const float* p=reading(q);
        float cmd[5]; motion(r,p,q[CURSOR],action,cmd);
        if (request!=int(q[MODE]) && request!=int(q[GOAL_MODE])) {
            q[GOAL_MODE]=request;
            q[SWITCH]=q[STILL]>=10?1:15;
        }
        if (q[SWITCH]>0) {
            for (int j=0;j<5;j++) cmd[j]=0;
            if (q[SWITCH]>1 || q[STILL]>=10) --q[SWITCH];
            if (!q[SWITCH]) q[MODE]=q[GOAL_MODE];
        } else ++active;
        if (q[EXIT]>0) for (int j=0;j<5;j++) cmd[j]=0;
        const int current=int(q[HEAD]), old=(current+5-int(q[DELAY]))%5;
        for (int j=0;j<5;j++) q[WIRE+5*current+j]=cmd[j];
        float rate;
        integrate(q,q+WIRE+5*old,q[EXIT]>0,&rate);
        q[HEAD]=(current+1)%5; ++q[CLOCK]; ++ticks;
        q[TRUE_CURSOR]=project(r,q,q[TRUE_CURSOR]);
        if (int(q[CLOCK])%5==0)
            tag_correction(r,q,q[TRUE_CURSOR],sinf(q[CLOCK]+100*q[GAIN]),q+OX);
        record(q);
        p=reading(q);
        q[CURSOR]=project(r,p,q[CURSOR]);
        const float gap=clearance(r,q,q[TRUE_CURSOR],false,nullptr);
        minimum=fminf(minimum,gap);
        const float margin=clip((.080f-gap)/.030f,0.f,1.f);
        penalty+=DT*margin*margin;
        if (dense) {
            float* frame=dense+(ticks-1)*DENSE;
            history(first,p,ticks*DT,frame);
            frame[16]=q[U]/.62f; frame[17]=q[V]/.62f;
            frame[18]=hypotf(q[U]-q[DU],q[V]-q[DV])/.62f;
            frame[19]=rate/(50*2*PI/60);
        }
        const float* end=r.row+6*(r.n-1);
        const float d=hypotf(end[0]-p[0],end[1]-p[1]);
        if (gap<.053f) outcome=gap<.050f?4:3;
        else if (q[CLOCK]>=6750) outcome=2;
        else if (q[EXIT]>0) {
            float max_steer=0.f;
            for (int j=0;j<4;j++) max_steer=fmaxf(max_steer,fabsf(p[6+j]));
            if (++q[EXIT]>=51 && q[STILL]>=10 && max_steer<=PI/180)
                outcome=hypotf(end[0]-q[X],end[1]-q[Y])<=.05f && fabsf(wrap(end[2]-q[H]))<=PI/60 ? 1:5;
        } else {
            bool dock=(stationary(p) && d<=.016f && fabsf(wrap(end[2]-p[2]))<=PI/60);
            q[DWELL]=dock?q[DWELL]+1:0;
            if (q[DWELL]>=26) q[EXIT]=1;
        }
        if (outcome || (q[EXIT]<=0 && (active>=duration ||
            (rotate && active>0 && fabsf(wrap(p[2]-r.row[6*min_i(r.n-1,int(q[CURSOR]/r.ds())+5)+2]))<PI/60)))) break;
    }
    const float tau=(q[CLOCK]-began)*DT;
    for (int j=0;j<80;j++) h[j]=h[j+16];
    history(first,reading(q),tau,h+80);
    out[0]=5.f*(q[TRUE_CURSOR]-before)-tau-penalty-.04f*(q[MODE]!=saved_mode);
    if (outcome) out[0]+=outcome==1?40.f:outcome==3||outcome==4?-50.f:-20.f;
    out[1]=tau; out[2]=float(outcome); out[3]=minimum; out[4]=float(ticks);
    out[5]=q[MODE]!=saved_mode; out[6]=q[TRUE_CURSOR]/r.length;
}

#ifdef __CUDACC__
#define BEGIN const int i=blockIdx.x*blockDim.x+threadIdx.x; if (i>=batch) return;
#define END
#else
#define BEGIN _Pragma("omp parallel for num_threads(threads)") for (int i=0;i<batch;i++) {
#define END }
#endif
KERNEL void v3_reset(float* state,const float* choices,const float* geometry,const float* meta,
                     float* h,const float* selected,int batch,int stride,int threads) {
    BEGIN
    if (selected[i]>0) {
        float* q=state+i*STATE;
        const float* select=choices+i*8;
        const Route r=route(geometry,meta,stride,int(select[0]));
        for (int j=0;j<STATE;j++) q[j]=0.f;
        q[X]=r.row[0]+select[4]; q[Y]=r.row[1]+select[5]; q[H]=r.row[2]+select[6];
        q[OX]=r.row[0]; q[OY]=r.row[1]; q[OH]=r.row[2];
        q[MU]=select[1]; q[STEER]=select[2]; q[DELAY]=select[3]; q[GAIN]=select[7];
        q[MODE]=q[GOAL_MODE]=5; q[STILL]=10;
        for (int k=0;k<5;k++) { q[HEAD]=k; record(q); }
        q[HEAD]=0;
        for (int j=0;j<96;j++) h[i*96+j]=0.f;
    }
    END
}
KERNEL void v3_view(float* state,const float* choices,const float* geometry,const float* meta,
                    const float* h,float* public_obs,float* legal,float* privileged,float* old,
                    int batch,int stride,int threads,int baseline) {
    BEGIN
    const float* q=state+i*STATE;
    const Route r=route(geometry,meta,stride,int(choices[i*8]));
    view(r,reading(q),q[CURSOR],h+i*96,public_obs+i*OBS,legal+i*7,baseline?old+i*100:nullptr);
    const float real=clearance(r,q,q[TRUE_CURSOR],false,nullptr);
    privileged[4*i]=q[MU]/2; privileged[4*i+1]=q[STEER]/75;
    privileged[4*i+2]=q[DELAY]*.04f; privileged[4*i+3]=real;
    if (baseline) old[i*100+51]=1-q[CLOCK]/6750;
    END
}
KERNEL void v3_step(float* state,const float* choices,const float* geometry,const float* meta,
                    float* h,const float* actions,float* out,float* dense,
                    int batch,int stride,int threads,int auxiliary) {
    BEGIN
    const Route r=route(geometry,meta,stride,int(choices[i*8]));
    advance(r,state+i*STATE,int(actions[i]),h+i*96,out+i*7,auxiliary?dense+i*LIVE*DENSE:nullptr);
    END
}
#ifndef __CUDACC__
extern "C" void v3_tag(const float* geometry,const float* meta,const float* truth,
                       float station,float noise,float* odom) {
    tag_correction({geometry,int(meta[0]),meta[1],meta[2]>0},truth,station,noise,odom);
}
extern "C" void v3_command(const float* geometry,const float* meta,const float* public_frame,
                           float station,int action,float* out) {
    motion({geometry,int(meta[0]),meta[1],meta[2]>0},public_frame,station,action,out);
}
extern "C" void v3_legacy(const float* geometry,const float* meta,const float* public_frame,
                          float station,const float* h,float* out,float* bits) {
    float discarded[OBS];
    view({geometry,int(meta[0]),meta[1],meta[2]>0},public_frame,station,h,discarded,bits,out);
}
#endif

#ifndef __CUDACC__
#include "../../gate_b/exam_geometry.h"
extern "C" double v3_wall_min(const double* walls,int n,const double* poses,int count) {
    double value=1.e9, corners[8];
    for (int j=0;j<count;j++)
        value=fmin(value,wing_exam_clearance(poses+6*j,1.e8,1.e8,0.,walls,n,corners));
    return value;
}
#endif
