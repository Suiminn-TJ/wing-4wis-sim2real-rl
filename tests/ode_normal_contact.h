/* Bench-only conversion of the ODE soft normal row from impulse to force.
   Target and normal are recomputed for each native contact at this pose. */
static void apply_ode_normal(mjModel *m,mjData *d,const int *id) {
  const double h=m->opt.timestep;
  const double stiffness=1./(1./4050.+1./1.e12);
  const double damping=550.+1.;
  const double cfm=1./(h*stiffness+damping);
  for(int i=0;i<d->ncon;i++) {
    mjContact *c=&d->contact[i];
    const int row=c->efc_address;
    if(row<0)continue;
    int w=-1;
    for(int j=0;j<4;j++)
      if(c->geom[0]==id[8+j] || c->geom[1]==id[8+j])w=j;
    if(w<0)continue;
    const double depth=fmax(0.,-c->dist-.0001);
    const double push=fmin(.1,stiffness*cfm*depth);
    if(m->opt.cone==mjCONE_PYRAMIDAL && c->dim==3) {
      // One normal force is the sum of four nonnegative ray forces. Rray
      // equals 4*Rn so the pure-normal symmetric branch has the ODE Rn.
      // Other tangent loads necessarily change the effective compliance.
      for(int j=row;j<row+4;j++) {
        d->efc_R[j]=4*cfm/h;
        d->efc_D[j]=1/d->efc_R[j];
        d->efc_aref[j]=(push-d->efc_vel[j])/h;
        if(d->nisland) {
          int ir=d->map_efc2iefc[j];
          d->iefc_R[ir]=d->efc_R[j];
          d->iefc_D[ir]=d->efc_D[j];
          d->iefc_aref[ir]=d->efc_aref[j];
        }
      }
      continue;
    }
    d->efc_R[row]=cfm/h;
    d->efc_D[row]=h/cfm;
    d->efc_aref[row]=(push-d->efc_vel[row])/h;
    // Newton solves the island's materialized copy. Preserve its tangential
    // compliance and update the regularized elliptic cone consistently.
    if(c->dim==3) c->mu=c->friction[0]*sqrt(d->efc_R[row+1]/d->efc_R[row]);
    if(d->nisland) {
      int ir=d->map_efc2iefc[row];
      d->iefc_R[ir]=d->efc_R[row];
      d->iefc_D[ir]=d->efc_D[row];
      d->iefc_aref[ir]=d->efc_aref[row];
    }
  }
}
