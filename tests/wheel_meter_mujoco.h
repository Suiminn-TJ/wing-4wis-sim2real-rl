/* Included only by the opt-in bench compiler. Underlying solver and references
   remain the production sources. Forces from the custom gross-slip branch are
   included separately from native MuJoCo contact constraints. */
#include <mujoco/mujoco.h>
#include <stdio.h>
#include <math.h>
static FILE *trace;
static long long origin;
int begin_wheel_meter(const char *path, double t) {
    trace=fopen(path,"wx");
    if (!trace) return 0;
    origin=llround(t*1e9);
    fputs("time_ns,wheel,rpm,steer_rad,steer_rad_s,drive_limit_nm,drive_reaction_nm,points,normal_n,tangent_n,contact_spin_nm,slip_mps,cop_x,cop_y,cop_z\n",trace);
    return 1;
}
void end_wheel_meter(void) { if(trace){ fclose(trace); trace=NULL; } }

static void meter_step(const mjModel *m,mjData *d,const int *id,const double *slip,
                       const double shear[4][3],const int count[4]) {
    mj_step2(m,d);
    if (!trace) return;
    const char *wheels[4]={"fl","fr","rl","rr"};
    for(int w=0;w<4;w++) {
        int spin=id[4+w]+1, n=0;
        double motor=0,fn=0,ft=0,lever_torque=0,v=0,point[3]={0,0,0};
        for(int i=0;i<d->nefc;i++)
            if(d->efc_type[i]==mjCNSTR_FRICTION_DOF && d->efc_id[i]==spin) motor=d->efc_force[i];
        for(int i=0;i<d->ncon;i++) {
            const mjContact *c=d->contact+i;
            if(c->efc_address<0 || (c->geom[0]!=id[8+w] && c->geom[1]!=id[8+w])) continue;
            int other=c->geom[c->geom[0]==id[8+w] ? 1 : 0];
            int flex=c->flex[c->geom[0]==id[8+w] ? 1 : 0];
            if (!(other>=0 && other==id[12]) && !(flex>=0 && flex==id[13])) continue;
            double f[6];
            mj_contactForce(m,d,i,f);
            if(f[0]<=0)continue;
            ++n;fn+=f[0];ft+=hypot(f[1],f[2]);v+=f[0]*slip[i];
            for(int j=0;j<3;j++)point[j]+=f[0]*c->pos[j];
            // Generalized wheel moment J' f includes the belt moment-arm
            // correction used by the production contact Jacobian.
            int rows=(m->opt.cone==mjCONE_PYRAMIDAL && c->dim>1)?2*(c->dim-1):c->dim;
            for(int j=0;j<rows;j++)
                lever_torque+=d->efc_J[(c->efc_address+j)*m->nv+spin]*d->efc_force[c->efc_address+j];
        }
        if(count[w]) { ft+=mju_norm3(shear[w]);lever_torque+=d->qfrc_applied[spin]; }
        fprintf(trace,"%lld,%s,%.16g,%.16g,%.16g,%.16g,%.16g,%d,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g,%.16g\n",
                llround(d->time*1e9)-origin,wheels[w],d->qvel[spin]*60/(2*3.141592653589793),
                d->qpos[id[w]],d->qvel[id[4+w]],m->dof_frictionloss[spin],motor,n,fn,ft,lever_torque,
                fn?v/fn:0,fn?point[0]/fn:0,fn?point[1]/fn:0,fn?point[2]/fn:0);
    }
}
#define mj_step2(model, data) meter_step(model,data,id,slip_by_contact,shear,count)
