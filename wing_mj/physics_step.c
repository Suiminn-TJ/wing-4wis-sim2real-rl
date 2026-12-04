#include <mujoco/mujoco.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "../gate_b/exam_geometry.h"

typedef struct {
  double post[3];
  const double *edge;
  int n;
  double corners[8], clearance, peak;
  int stop;
  double boundary_pad, window_minimum;
} Exam;

void wing_mj_exam_arm(Exam *exam, const double *pose) {
  exam->clearance = wing_exam_clearance_with_pad(pose, exam->post[0], exam->post[1],
    exam->post[2], exam->edge, exam->n, exam->corners, exam->boundary_pad);
  exam->window_minimum = exam->clearance;
  exam->peak = 0.;
  exam->stop = !isfinite(exam->clearance) || exam->clearance <= WING_EXAM_FLOOR_M + WING_EXAM_CORNER_STEP_M;
}

// Layout: steer qpos and qvel addresses, wheel geom IDs, floor, flex, post, hull.
int advance(mjModel *m, mjData *d, const int *id, const double *target,
             const double *wheel_radps, double rate, uint8_t *mask, double *poses,
             uint8_t *hits, double *samples, int tow_probe, double *tire, Exam *exam) {
  const double dt=m->opt.timestep;
  hits[0]=hits[1]=0;
  if (exam) exam->window_minimum = exam->clearance;
  for (int k=0; k<20; k++) {
    // ODE SetParam(vel,fmax) is a bounded velocity constraint. MuJoCo DOF
    // friction rows implement the same box on torque. Set their desired
    // relative velocity after kinematics and before the coupled contact solve.
    mj_step1(m,d);
    mju_zero(d->qfrc_applied,m->nv);
    double peak_slip[4]={0}, normal[4]={0}, shear[4][3]={{0}}, torque[4][3]={{0}}, extra_torque[4]={0}, sum_slip[4]={0};
    int count[4]={0};
    double slip_by_contact[d->ncon+1], loaded_slip[4]={0}, traction[4]={0};
    for (int r=0;r<d->ncon;r++) {
      const mjContact *c=&d->contact[r];
      if (c->efc_address<0) continue;
      int w=-1,side=0;
      for (int i=0;i<4;i++) for (int j=0;j<2;j++)
        if (c->geom[j]==id[8+i]) {w=i;side=j;}
      if (w<0) continue;
      int other=c->geom[1-side], flex=c->flex[1-side];
      if (!(other>=0 && other==id[12]) && !(flex>=0 && flex==id[13])) continue;
      int body=m->geom_bodyid[id[8+w]];
      double velocity[6], lever[3], linear[3];
      mj_objectVelocity(m,d,mjOBJ_XBODY,body,velocity,0);
      mju_sub3(lever,c->pos,d->xpos+3*body);
      // The normal penetrates elastically; the non-extensible tread still
      // transports its undeformed circumference per revolution. MuJoCo places
      // the contact halfway through penetration, so update only the wheel
      // spin's tangential moment arm, including its conjugate friction torque.
      int dof=id[4+w]+1;
      const double *axis=d->xaxis+3*m->dof_jntid[dof];
      double radial_velocity[3], belt[3];
      mju_cross(radial_velocity,axis,lever);
      double arm=mju_norm3(radial_velocity);
      double ratio=arm>.025 ? .0535/arm : 1.;
      mju_scl3(belt,radial_velocity,ratio-1.);
      if (c->dim==3) for (int t=1;t<3;t++)
        d->efc_J[(c->efc_address+t)*m->nv+dof]*=ratio;
      mju_cross(linear,velocity,lever);
      mju_addTo3(linear,velocity+3);
      mju_addToScl3(linear,belt,d->qvel[dof]);
      mju_addToScl3(linear,c->frame,-mju_dot3(linear,c->frame));
      double slip=mju_norm3(linear);
      slip_by_contact[r]=slip;
      if (slip>peak_slip[w]) peak_slip[w]=slip;
      if (tire[4+w] && slip>1e-9) {
        mju_addToScl3(shear[w],linear,-1./slip);
        extra_torque[w]-=mju_dot3(belt,linear)/slip;
        double moment[3];
        mju_cross(moment,lever,linear);
        mju_addToScl3(torque[w],moment,-1./slip);
        sum_slip[w]+=slip;
        count[w]++;
      }
    }
    // At gross slip, use non-associated Coulomb traction under the measured
    // preceding normal load. The native soft normal remains unilateral and
    // fully coupled to chassis dynamics. Native elliptic stick/roll runs
    // below the slip threshold. This prevents tangent damping from creating
    // spurious upward normal force at speed.
    // Dense Newton uses the current J for both primal and conjugate forces.
    // Rebuild velocity/reference after changing J; this model has no dual
    // factors and does not enable exact-diagonal regularization.
    mj_projectConstraint(m,d);
    mj_referenceConstraint(m,d);
    double *metric=tire+8+k*8;
    mju_zero(metric,8);
    for (int w=0;w<4;w++) metric[0]=fmax(metric[0],peak_slip[w]);
    for (int w=0;w<4;w++) if (count[w]) {
      double mu=m->geom_friction[3*id[8+w]];
      mju_scl3(shear[w],shear[w],mu*tire[w]/count[w]);
      mju_scl3(torque[w],torque[w],mu*tire[w]/count[w]);
      int body=m->geom_bodyid[id[8+w]];
      mj_applyFT(m,d,shear[w],torque[w],d->xpos+3*body,body,d->qfrc_applied);
      metric[1]++;
      metric[2]+=mju_norm3(shear[w]);
      metric[3]+=mu*tire[w];
      if (tire[w]>0) metric[4]=fmax(metric[4],mju_norm3(shear[w])/(mu*tire[w]));
      metric[6]-=sum_slip[w]*mu*tire[w]/count[w];
      d->qfrc_applied[id[4+w]+1]+=extra_torque[w]*mu*tire[w]/count[w];
    }

    metric[5]=mju_dot(d->qfrc_applied,d->qvel,m->nv);
    for (int r=0;r<d->nefc;r++) {
      if (d->efc_type[r]!=mjCNSTR_FRICTION_DOF) continue;
      int dof=d->efc_id[r];
      for (int i=0;i<4;i++) {
        double speed;
        if (dof==id[4+i]) {
          double err=target[i]-d->qpos[id[i]];
          speed=fmax(-rate,fmin(rate,200*err));
        } else if (dof==id[4+i]+1) {
          speed=wheel_radps[i];
        } else continue;
        d->efc_aref[r]=(speed-d->qvel[dof])/dt;
        break;
      }
    }
    // The lateral load probe exists solely on the independent flat pad.
    if (tow_probe) {
      int tick=(int)llround(d->time/dt);
      double accel=(tick>=2000 && tick<2250)?13.5:0.;
      for (int b=1;b<m->nbody;b++) {
        double fy=accel*m->body_mass[b];
        d->xfrc_applied[6*b+1]=fy;
        d->xfrc_applied[6*b+3]=fy*d->xipos[3*b+2]*.5;
      }
      mj_subtreeVel(m,d);
    }
    mj_step2(m,d);
    double *sample=samples+12*k;
    for (int j=0;j<3;j++) sample[j]=d->qvel[3+j];
    for (int w=0;w<4;w++) {
      sample[3+w]=d->qpos[id[w]];
      sample[7+w]=d->qvel[id[4+w]];
    }
    sample[11]=tow_probe?d->subtree_linvel[3+1]:0.;

    mask[k]=0;
    for (int i=0;i<d->ncon;i++) {
      const mjContact *c=&d->contact[i];
      if (c->efc_address<0 || d->efc_force[c->efc_address]<=0) continue;
      for (int j=0;j<2;j++) {
        int g=c->geom[j], opposite=c->geom[1-j], f=c->flex[1-j];
        if (opposite>=0 && opposite==id[14]) hits[0]=1;
        if (!(opposite>=0 && opposite==id[12]) && !(f>=0 && f==id[13])) continue;
        if (g>=0 && g==id[15]) hits[1]=1;
        for (int w=0;w<4;w++) if (g==id[8+w]) {
          mask[k]|=1<<w;
          double fn=d->efc_force[c->efc_address];
          normal[w]+=fn;
          loaded_slip[w]+=fn*slip_by_contact[i];
          if (c->dim==3) traction[w]+=hypot(d->efc_force[c->efc_address+1],
                                           d->efc_force[c->efc_address+2]);
        }
      }
    }
    for (int w=0;w<4;w++) {
      tire[w]=normal[w];
      double mu=m->geom_friction[3*id[8+w]];
      int saturated=tire[4+w] || traction[w]>=.90*mu*normal[w];
      tire[4+w]=(saturated && normal[w]>0 && loaded_slip[w]/normal[w]>(tire[4+w]?.035:.08));
      m->geom_condim[id[8+w]]=tire[4+w]?1:3;
    }
    const double *q=d->qpos;
    double *p=poses+6*k;
    p[0]=q[0];p[1]=q[1];p[2]=q[2];
    double w=q[3],x=q[4],y=q[5],z=q[6];
    p[3]=atan2(2*(w*x+y*z),1-2*(x*x+y*y));
    p[4]=asin(fmax(-1.0,fmin(1.0,2*(w*y-z*x))));
    p[5]=atan2(2*(w*z+x*y),1-2*(y*y+z*z));
    if (exam) {
      double corners[8];
      exam->clearance = wing_exam_clearance_with_pad(p, exam->post[0], exam->post[1],
        exam->post[2], exam->edge, exam->n, corners, exam->boundary_pad);
      exam->window_minimum = fmin(exam->window_minimum, exam->clearance);
      double movement = wing_exam_corner_delta(exam->corners, corners);
      memcpy(exam->corners, corners, sizeof(corners));
      exam->peak = fmax(exam->peak, movement);
      if (!isfinite(exam->clearance) || !isfinite(movement) || movement > WING_EXAM_CORNER_STEP_M)
        exam->stop = 2;
      else if (exam->clearance <= WING_EXAM_FLOOR_M + WING_EXAM_CORNER_STEP_M)
        exam->stop = 1;
      if (exam->stop) return k+1;
    }
  }
  return 20;
}
