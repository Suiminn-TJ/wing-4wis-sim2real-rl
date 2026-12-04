/* Private evaluation geometry, in metres. No control or sensor data are produced. */
#ifndef WING_EXAM_GEOMETRY_H
#define WING_EXAM_GEOMETRY_H
#include <math.h>
#define WING_EXAM_FLOOR_M .050
#define WING_EXAM_CORNER_STEP_M .003

static inline double wing_exam_signed_box(double dx, double dy, double c, double s,
                                          double hx, double hy) {
    const double fx=fabs(c*dx+s*dy)-hx, fy=fabs(-s*dx+c*dy)-hy;
    return hypot(fmax(fx,0.),fmax(fy,0.))+fmin(fmax(fx,fy),0.);
}

/* center must begin on valid support. Edges use the registered scorer's raster
   points, expanded by their half-diagonal. Every transition is re-audited
   against WingSurface's original triangle support by the independent scorer. */
static inline double wing_exam_clearance_with_pad(const double pose[6], double post_x,
        double post_y, double post_r, const double *boundary_xy, int n,
        double corners_xy[8], double pad) {
    const double sr=sin(pose[3]), cr=cos(pose[3]), sp=sin(pose[4]), cp=cos(pose[4]);
    const double c=cos(pose[5]), s=sin(pose[5]);
    const double ox=sp*cr*.0425, oy=-sr*.0425;
    const double x=pose[0]+c*ox-s*oy, y=pose[1]+s*ox+c*oy;
    const double hx=fabs(cp)*.25+fabs(sp*sr)*.20+fabs(sp*cr)*.096;
    const double hy=fabs(cr)*.20+fabs(sr)*.096;
    double best=wing_exam_signed_box(post_x-x,post_y-y,c,s,hx,hy)-post_r;
    for (int i=0;i<4;i++) {
        const double u=(i&1)?hx:-hx, v=(i&2)?hy:-hy;
        corners_xy[2*i]=x+c*u-s*v;
        corners_xy[2*i+1]=y+s*u+c*v;
    }
    const double radius=hypot(hx,hy);
    for (int i=0;i<n;i++) {
        const double dx=boundary_xy[2*i]-x, dy=boundary_xy[2*i+1]-y;
        const double limit=radius+best+pad;
        if (limit>0 && dx*dx+dy*dy>limit*limit) continue;
        best=fmin(best,wing_exam_signed_box(dx,dy,c,s,hx,hy)-pad);
    }
    return best;
}

static inline double wing_exam_clearance(const double pose[6], double post_x,
        double post_y, double post_r, const double *boundary_xy, int n,
        double corners_xy[8]) {
    return wing_exam_clearance_with_pad(pose,post_x,post_y,post_r,boundary_xy,n,
                                       corners_xy,.05/sqrt(2.));
}

static inline double wing_exam_corner_delta(const double prev[8], const double cur[8]) {
    double delta=0;
    for (int i=0;i<4;i++)
        delta=fmax(delta,hypot(prev[2*i]-cur[2*i],prev[2*i+1]-cur[2*i+1]));
    return delta;
}
#endif
