/* Isolated native MuJoCo experiment. In the orthonormal ODE tangent basis
   (p,q), rotate by 45 degrees so the MuJoCo L1 pyramid is the ODE box. */
static void ode_pyramid_rows(mjModel *m,mjData *d,const int *id) {
  for (int i=0;i<d->ncon;i++) {
    mjContact *c=d->contact+i;
    if (c->dim!=3) continue;
    int wheel=-1;
    for (int w=0;w<4;w++)
      if (c->geom[0]==id[8+w] || c->geom[1]==id[8+w]) wheel=w;
    if (wheel<0) continue;
    const double *n=c->frame;
    double p[3]={0},q[3];
    if (fabs(n[2])>sqrt(.5)) {p[1]=-n[2];p[2]=n[1];}
    else {p[0]=-n[1];p[1]=n[0];}
    mju_normalize3(p);
    mju_cross(q,n,p);
    for (int j=0;j<3;j++) {
      c->frame[3+j]=(p[j]+q[j])*sqrt(.5);
      c->frame[6+j]=(q[j]-p[j])*sqrt(.5);
    }
    c->friction[0]=c->friction[1]=sqrt(2.)*m->geom_friction[3*id[8+wheel]];
  }
  mj_makeConstraint(m,d);
}
