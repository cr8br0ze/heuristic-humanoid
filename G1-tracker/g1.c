/* Unitree G1 | 50 Hz whole-body tracking for simulation
 * Read g1_step() and policy() first. One Memory object per world.
 * 763 inputs, 29 target angles in radians. Model constants and gains included.
 * Source modules merged by dependency. No simulator headers or runtime data.
 * Frozen reference build SHA-256 7a785fcedf55af9e04d130941f4b0bef0381694cf76c0f0f0437e506df8776d3
 */
#include <math.h>
#include <stdint.h>
#include <string.h>
#ifdef _WIN32
#define G1_API __declspec(dllexport)
#else
#define G1_API
#endif

/* VECTOR -------------------------------------------------------------- */
#define DO(i,n) for(int i=0;i<(n);i++)
#define D3(i) DO(i,3)
#define NJ 29
#define NV 35
#define NQ 36
#define B 14
#define DT .02
#define G 9.81
#define HORIZON 46
static const int links[B]={1,3,5,7,9,11,13,16,18,20,23,25,27,30};
static inline double sq(double x){return x*x;}
static inline double lo(double a,double b){return a<b?a:b;}
static inline double hi(double a,double b){return a>b?a:b;}
static inline double clip(double x,double l,double u){return lo(hi(x,l),u);}
static inline double sym(double x,double b){return clip(x,-b,b);}
static inline double ramp(double x,double a,double b){return clip((x-a)/(b-a),0,1);}
static inline double hypot2(const double*x){return sqrt(sq(x[0])+sq(x[1]));}
static inline double norm2(const double* x){return sq(x[0])+sq(x[1])+sq(x[2]);}
static inline double dot3(const double* x,const double* y){return x[0]*y[0]+x[1]*y[1]+x[2]*y[2];}
static inline double dist2(const double* x,const double* y){return sq(x[0]-y[0])+sq(x[1]-y[1])+sq(x[2]-y[2]);}
static inline void rot(double* y,const double* R,const double* x){
    D3(i) y[i]=dot3(R+3*i,x);
}
static inline void unrot(double* y,const double* R,const double* x){
    D3(i)y[i]=R[i]*x[0]+R[3+i]*x[1]+R[6+i]*x[2];
}
static inline void plus(double*y,const double*a,const double*b){D3(i)y[i]=a[i]+b[i];}
static inline void minus(double*y,const double*a,const double*b){D3(i)y[i]=a[i]-b[i];}
static inline void cross(double*y,const double*a,const double*b){
    double p=a[1]*b[2]-a[2]*b[1],q=a[2]*b[0]-a[0]*b[2],r=a[0]*b[1]-a[1]*b[0];
    y[0]=p;y[1]=q;y[2]=r;
}
static inline void yawrot(double*y,double c,double s,const double*x){
    double a=c*x[0]-s*x[1],b=s*x[0]+c*x[1];y[0]=a;y[1]=b;y[2]=x[2];
}
static inline void copy3(double*x,const double*y){memcpy(x,y,3*sizeof(double));}
typedef struct {
    double p[3],R[9],v[3],w[3];
} Link;
typedef struct {
    Link bodies[B];
    double com[3],cv[3],moment[3];
    const double*q,*v;
} Frame;
typedef struct {
    double kp[NJ],kd[NJ],limit[NJ],neutral[NJ],scale[NJ];
} Motor;
typedef struct {double a[256];} Params;

/* SUPPORT ------------------------------------------------------------- */
// Static geometry and quantities derived from measured pose and velocity, all in world axes.
typedef struct {
    const double*q,*v,*axis,*anchor;
    Link base,foot[2];
    double com[3],cv[3],moment[3],bias[NV];
    double mass;
} Reading;

static inline void sole(const Link*ankle,double*p,double*v,double*z){
    double offset[]={.039,0,-.035},r[3];
    rot(r,ankle->R,offset);plus(p,ankle->p,r);
    cross(v,ankle->w,r);plus(v,v,ankle->v);
    *z=p[2]-.092*fabs(ankle->R[6])-.022*fabs(ankle->R[7]);
}
// Moment of one point force about the measured joint axis.
static inline double lever(const Reading*d,int i,const double*p,const double*force){
    double h[3],t[3];minus(h,p,d->anchor+3*(i+1));cross(t,h,force);return dot3(t,d->axis+3*(i+1));
}
static inline const Frame*future(const Frame*r,int n,int steps){return r+(steps>n?n:steps);}
static inline double cfg(const Params*p,int j,double def){return p->a[j]==0?def:p->a[j];}
#define P(i,d) cfg(par,i,d)
static inline double yaw_error(const double*R,const double*S){
    return atan2(dot3(R+3,S),dot3(R,S));
}
static inline void orient_error(double*y,const double*R,const double*S){
    D3(i){
        int j=(i+1)%3,k=(i+2)%3;
        y[i]=.5*(dot3(R+3*k,S+3*j)-dot3(R+3*j,S+3*k));
    }
}

/* BODY ---------------------------------------------------------------- */
// Public G1 description, copied once from the nominal model, never from a rollout.
typedef struct {
    int parent,axis;
    double mass,offset[3],fixed[9],center[3],inertia[9],armature,range[2];
} Part;
typedef struct {
    Motor motor;
    Part part[31];
    double mass;
} Robot;
typedef struct {double pos[NJ],vel[NJ],dp[3],rot[6];} Goal;
typedef struct {
    double q[NJ],v[NJ],omega[3],gravity[3],last[NJ];
    Goal goal[10];
} Observation;
_Static_assert(sizeof(Observation)==(93+670)*sizeof(double),"actor width");
static inline void mult(double*y,const double*A,const double*Bmat){
    D3(i) D3(j)y[i*3+j]=A[3*i]*Bmat[j]+A[3*i+1]*Bmat[j+3]+A[3*i+2]*Bmat[j+6];
}
static inline void transmult(double*y,const double*A,const double*R){
    D3(i) D3(j)y[i*3+j]=dot3(A+3*i,R+3*j);
}
static inline void lefttrans(double*y,const double*A,const double*R){
    D3(i) D3(j)y[i*3+j]=A[i]*R[j]+A[i+3]*R[j+3]+A[i+6]*R[j+6];
}
static inline double unit(double*x){
    double n=sqrt(norm2(x));if(n>1.e-12){D3(i)x[i]/=n;}return n;
}
static inline void addscale(double*y,const double*x,double k){D3(j)y[j]+=k*x[j];}
static inline void scale3(double*y,const double*x,double k){D3(j)y[j]=k*x[j];}
static inline void column(double*x,const double*R,int j){D3(i)x[i]=R[3*i+j];}
static inline void exp3(double*R,const double*x){
    double a=sqrt(norm2(x)),s=1,c=.5;
    if(a>1.e-6){s=sin(a)/a;c=(1-cos(a))/(a*a);}
    D3(i){int j=(i+1)%3,k=(i+2)%3;
        R[i*3+i]=1-c*(sq(x[j])+sq(x[k]));
        R[i*3+j]=c*x[i]*x[j]-s*x[k];
        R[j*3+i]=c*x[i]*x[j]+s*x[k];
    }
}
static inline void rolljoint(double*dst,const double*A,int i,double q){
    double c=cos(q),s=sin(q);
    int j=(i+1)%3,k=(i+2)%3;
    D3(t){
        const double*x=A+3*t;double*y=dst+3*t;
        y[i]=x[i];y[j]=c*x[j]+s*x[k];y[k]=c*x[k]-s*x[j];
    }
}
static inline void point_motion(const Link*l,const double*offset,double*p,double*v){
    double r[3];rot(r,l->R,offset);plus(p,l->p,r);cross(v,l->w,r);plus(v,l->v,v);
}
typedef struct {
    Link a[31];  // root 1, left foot 7, right foot 13
    double axis[30][3],anchor[30][3];
    double rc[31][3],vc[31][3],J[31][9],acc[31][3],alpha[31][3];
    double com[3],cv[3],moment[3],bias[NV];
} Body;
// Forward kinematics, velocity and mechanical loads. Linear acceleration uses zero joint accelerations.
static void pose(const Robot*g,Body*b,const Link*base,const double*q,const double*v,int dynamics){
    b->a[1]=*base;
    memset(b->com,0,24);memset(b->cv,0,24);memset(b->moment,0,24);
    memset(b->acc[1],0,24);memset(b->alpha[1],0,24);memset(b->bias,0,NV*8);
    double L0[3]={0};
    for(int i=1;i<=30;i++){
        const Part*u=g->part+i; Link*l=b->a+i;
        if(i>1){
            int j=u->parent;Link*up=b->a+j;
            double A[9],av[3];
            point_motion(up,u->offset,l->p,l->v);
            mult(A,up->R,u->fixed);rolljoint(l->R,A,u->axis,q[i-2]);
            column(b->axis[i-1],A,u->axis);copy3(b->anchor[i-1],l->p);
            scale3(av,b->axis[i-1],v[i-2]);plus(l->w,up->w,av);
            if(dynamics){
                double dv[3],r[3],da[3];minus(dv,l->v,up->v);minus(r,l->p,up->p);
                cross(b->alpha[i],up->w,av);plus(b->alpha[i],b->alpha[i],b->alpha[j]);
                cross(da,b->alpha[j],r);cross(b->acc[i],up->w,dv);
                plus(b->acc[i],b->acc[i],da);plus(b->acc[i],b->acc[i],b->acc[j]);
            }
        }
        double*pos=b->rc[i],*vel=b->vc[i],*I=b->J[i];
        point_motion(l,u->center,pos,vel);
        addscale(b->com,pos,u->mass);addscale(b->cv,vel,u->mass);
        double H[9],iw[3],rxv[3];
        mult(H,l->R,u->inertia);transmult(I,H,l->R);
        rot(iw,I,l->w);cross(rxv,pos,vel);addscale(L0,rxv,u->mass);plus(L0,L0,iw);
        if(!dynamics)continue;
        double force[3],torque[3],r[3],dv[3],x[3],y[3];
        minus(dv,vel,l->v);minus(r,pos,l->p);
        cross(x,b->alpha[i],r);cross(y,l->w,dv);
        plus(force,x,y);plus(force,force,b->acc[i]);force[2]+=G;scale3(force,force,u->mass);
        rot(torque,I,b->alpha[i]);cross(x,l->w,iw);plus(torque,torque,x);
        plus(b->bias,b->bias,force);
        minus(r,pos,base->p);cross(x,r,force);plus(x,x,torque);plus(b->bias+3,b->bias+3,x);
        // Sum the moments acting on each hinge that carries this part.
        for(int k=i;k>1;k=g->part[k].parent){
            minus(r,pos,b->a[k].p);cross(x,r,force);plus(x,x,torque);
            b->bias[k+4]+=dot3(b->axis[k-1],x);
        }
    }
    scale3(b->com,b->com,1/g->mass);scale3(b->cv,b->cv,1/g->mass);
    cross(b->moment,b->com,b->cv);scale3(b->moment,b->moment,-g->mass);plus(b->moment,b->moment,L0);
}
static void link_features(Frame*ref,const Robot*g,Body*b,const Link*base,double*q,double*v){
    pose(g,b,base,q+7,v+6,0);
    ref->q=q;ref->v=v;
    DO(j,B)ref->bodies[j]=b->a[links[j]];
    copy3(ref->com,b->com);copy3(ref->cv,b->cv);copy3(ref->moment,b->moment);
}
static void offset_frame(Frame*f,const double*p,const double*v){
    DO(j,B){Link*l=f->bodies+j;plus(l->p,l->p,p);plus(l->v,l->v,v);}
    plus(f->com,f->com,p);plus(f->cv,f->cv,v);
}

/* OBSERVER ------------------------------------------------------------ */
typedef struct {double v[NJ];double jac[11][18];} History;
// Maintained in an arbitrary level frame. XY translations and absolute heading are unobservable.
typedef struct {
    int tick,fold_time;
    double R[9],gyro[3];
    double refR[9],lastq[NJ],lastv[NJ];
    double deltas[5][3],spins[5][3];
    double cmdVel[3],cmdOmega[3],refz,drift[3];
    double height,velocity[3],footSpeed[2],last_force[3];
    double qcmd[NJ];
    int catch_leg,age,cool,steps;
    double lean[2],dest[2],lift0,urgent,compression;
    double odomError[2],previousError[2];
    Goal archive[5];
    double fast,react;
    History prior;
    double aux[112];  // online filter state, zero at the start of every motion
} Memory;
typedef struct {
    Body body;
    Reading d;
    double q[NQ],v[NV];
    Frame f[11]; // reference at this instant (last command), then t+1, t+6, ..., t+46
    double rq[11][NQ],rv[11][NV];
    double confidence[2],pivot[2][3],duck;
    double shortQ[7][NJ],shortV[7][NJ];
} Percept;

static void level(Memory*h,const Observation*obs,double*R){
    double up[3],first[3]={1,0,0},y[3];scale3(up,obs->gravity,-1);unit(up);
    if(h->tick){
        double da[3],D[9],S[9];
        plus(da,h->gyro,obs->omega);scale3(da,da,.5*DT);
        exp3(D,da);mult(S,h->R,D);copy3(first,S);
    }else if(fabs(up[0])>.9){first[0]=0;first[1]=1;}
    cross(y,up,first);unit(y);cross(R,y,up);copy3(R+3,y);copy3(R+6,up);
    memcpy(h->R,R,72);copy3(h->gyro,obs->omega);
}
static void unpack_orientation(double*R,const double*base,const double*w){
    double rel[9],x[3],y[3],z[3];
    D3(j){x[j]=w[2*j];y[j]=w[2*j+1];}
    unit(x);cross(z,x,y);unit(z);cross(y,z,x);
    D3(j){rel[3*j]=x[j];rel[3*j+1]=y[j];rel[3*j+2]=z[j];}
    mult(R,base,rel);
}
static inline void omega_between(double*w,const double*A,const double*Bmat,double dt){
    orient_error(w,Bmat,A);
    double theta=sqrt(norm2(w));
    double c=0;DO(k,9)c+=A[k]*Bmat[k];
    double f=theta>1e-6?atan2(theta,(c-1)*.5)/theta:1;
    scale3(w,w,f/dt);
}
// Estimate reference travel from differences in the public preview. Windows overlap every 5 steps.
static void command(Percept*e,Memory*h,const Robot*g,const Observation*obs,int nf){
    Link base[11]={0};
    int t=h->tick;
    for(int j=1;j<=nf;j++){
        const Goal*r=obs->goal+j-1;
        unpack_orientation(base[j].R,e->d.base.R,r->rot);
        rot(base[j].p,base[1].R,r->dp);
        memcpy(e->rq[j]+7,r->pos,8*NJ);memcpy(e->rv[j]+6,r->vel,8*NJ);
    }
    double u[3],spin[3],previous[3],oldw[3];
    scale3(u,base[2].p,10);
    omega_between(spin,base[1].R,base[2].R,.1);
    double*past=h->deltas[t%5],*pr=h->spins[t%5];
    copy3(previous,t>=5?past:u);copy3(oldw,t>=5?pr:spin);
    copy3(past,u);copy3(pr,spin);
    D3(j){
        base[1].v[j]=.5*(previous[j]+u[j]);
        base[1].w[j]=.5*(oldw[j]+spin[j]);
    }
    if(t){
        memcpy(base[0].R,h->refR,72);
        copy3(base[0].v,h->cmdVel);copy3(base[0].w,h->cmdOmega);
        memcpy(e->rq[0]+7,h->lastq,8*NJ);memcpy(e->rv[0]+6,h->lastv,8*NJ);
    }else{
        base[0]=base[1];
        double D[9],rv[3];scale3(rv,base[1].w,-DT);
        exp3(D,rv);mult(base[0].R,D,base[1].R);
        DO(k,NJ){e->rq[0][7+k]=e->rq[1][7+k]-DT*e->rv[1][6+k];e->rv[0][6+k]=e->rv[1][6+k];}
    }
    memcpy(h->refR,base[1].R,72);memcpy(h->lastq,e->rq[1]+7,8*NJ);memcpy(h->lastv,e->rv[1]+6,8*NJ);
    copy3(h->cmdVel,base[1].v);copy3(h->cmdOmega,base[1].w);
    for(int k=2;k<=nf;k++){
        int j=k<nf?k+1:k;double dt=.1*(j+1-k);
        minus(base[k].v,base[j].p,base[k-1].p);scale3(base[k].v,base[k].v,1/dt);
        omega_between(base[k].w,base[k-1].R,base[j].R,dt);
    }
    D3(j)base[0].p[j]=-DT*.5*(base[0].v[j]+base[1].v[j]);
    Body temp;
    for(int i=0;i<=nf;i++){
        copy3(e->rv[i],base[i].v);unrot(e->rv[i]+3,base[i].R,base[i].w);
        link_features(e->f+i,g,&temp,base+i,e->rq[i],e->rv[i]);
    }
}
static inline double foot_floor(const Link*a,double*point,double*v){
    double z;sole(a,point,v,&z);return z;
}
static inline double reach(const Frame*f){
    double p[3],v[3],h=0;
    DO(j,2)h=hi(h,f->bodies[0].p[2]-foot_floor(&f->bodies[3*(j+1)],p,v));
    return h;
}
static inline void contact_point(const Link*a,double*pt,double*v,double*z){
    double r[3]={.039-.09*sym(a->R[6]/.13,1),-.023*sym(a->R[7]/.09,1),-.035};
    point_motion(a,r,pt,v);
    double q[3],w[3];*z=foot_floor(a,q,w);
}
// The observer has no contact flag or world velocity. Predict ballistic flight, correct on likely stance.
static void odometry(Percept*e,Memory*h,const Params*par,int nf,int mode){
    Reading*d=&e->d;
    int t=h->tick;
    double floorz[2],fp[2][3],fv[2][3],guess[3];
    DO(j,2)contact_point(d->foot+j,fp[j],fv[j],floorz+j);
    double reach0=-lo(floorz[0],floorz[1]);
    double refreach=reach(e->f);
    const Link*ref=e->f->bodies;
    if(!t){
        h->refz=refreach;
        h->height=reach0;
        copy3(h->velocity,e->f->cv);
        h->last_force[2]=G;
    }
    D3(j)guess[j]=h->velocity[j]+DT*(h->last_force[j]-(j==2?G:0));
    double pred=hi(reach0,h->height);
    double W=0,avg[3]={0};
    DO(j,2){
        double x[3],r[3],u[3],z;
        minus(x,d->cv,fv[j]);minus(u,x,guess);
        double p[3];z=foot_floor(ref+3+3*j,p,r)+h->refz-ref->p[2];
        double gap=hi(0,floorz[j]+pred-.002);
        double w=exp(-lo(30.,gap/P(20,.009)+hi(0,z-.008)/.032+lo(3,norm2(u)/P(21,.32))));
        e->confidence[j]=w;W+=w;addscale(avg,x,w);
    }
    double blend=P(22,.68)*clip(W*2,0,1);
    if(W>1.e-8)scale3(avg,avg,1/W);
    D3(j){
        double update=blend*sym(avg[j]-guess[j],.70);
        h->velocity[j]=guess[j]+update;
        e->v[j]=h->velocity[j]-d->cv[j];
    }
    double height=hi(reach0,pred-blend*(pred-reach0));
    if(height>reach0+.5)height=reach0+.5;
    e->q[2]=height;
    copy3(d->base.p,e->q);copy3(d->base.v,e->v);
    plus(d->com,d->com,e->q);copy3(d->cv,h->velocity);
    DO(j,2){
        plus(d->foot[j].p,d->foot[j].p,e->q);
        plus(d->foot[j].v,d->foot[j].v,e->v);
        plus(e->pivot[j],fp[j],e->q);
    }
    for(int k=1;k<30;k++)e->body.anchor[k][2]+=height;
    double heightR=hi(refreach,h->refz);
    double sink=.1;
    heightR-=sink*hi(0,heightR-refreach-.005);
    double shift[3]={h->drift[0]-ref->p[0],h->drift[1]-ref->p[1],heightR-ref->p[2]},zero[3]={0};
    for(int j=0;j<=nf;j++){
        offset_frame(e->f+j,shift,zero);
        copy3(e->rq[j],e->f[j].bodies->p);
    }
    DO(j,2)h->drift[j]=sym((1-DT*P(23,.4))*h->drift[j]+DT*(e->f->cv[j]-h->velocity[j]),.30);
    h->height=height+DT*e->v[2];
    h->refz=heightR+DT*.5*(ref->v[2]+e->f[1].bodies->v[2]);
}
// Yesterday's sixth frame is today's fifth. Cache only the short-term public goals.
static void densify(Percept*e,Memory*h,const Observation*obs){
    h->archive[h->tick%5]=obs->goal[1];
    DO(k,7){
        if(k<2){
            memcpy(e->shortQ[k],e->rq[k]+7,8*NJ);memcpy(e->shortV[k],e->rv[k]+6,8*NJ);
        }else if(h->tick>=6-k){
            const Goal*u=h->archive+(h->tick-6+k)%5;
            memcpy(e->shortQ[k],u->pos,8*NJ);memcpy(e->shortV[k],u->vel,8*NJ);
        }else{
            double t=(k-1)*.2;
            DO(i,NJ){
                double p=e->rq[1][7+i],q=e->rq[2][7+i],v=e->rv[1][6+i],w=e->rv[2][6+i];
                double a=3*(q-p)-.1*(w+2*v),b=-2*(q-p)+.1*(w+v);
                e->shortQ[k][i]=p+t*(.1*v+t*(a+b*t));
                e->shortV[k][i]=v+10*t*(2*a+3*b*t);
            }
        }
    }
}

/* DYNAMICS ------------------------------------------------------------ */
// All twists and moments in the level frame, including the free base's angular part.
typedef struct {
    double mass[NV][NV];
} Dynamics;
typedef struct {
    double p[3],v[3],w[3],bias[6],jac[6][NV];
    double ca,sa,z,gap,low,press,conf,cap[3],yaw;
} Sole;
static inline void basis_cross(double*y,int k,const double*x){
    int i=(k+1)%3,j=(k+2)%3;
    y[k]=0;y[i]=-x[j];y[j]=x[i];
}
static void inertias(const Robot*g,const Body*b,Dynamics*d){
    memset(d,0,sizeof(*d));
    DO(k,3)d->mass[k][k]=g->mass;
    for(int i=1;i<=30;i++){
        const Part*u=g->part+i;
        const double*p=b->rc[i];const double*I=b->J[i];
        int col[16]={3,4,5},n=3;
        double jv[16][3],jw[16][3]={0};
        D3(j){basis_cross(jv[j],j,p);jw[j][j]=1;}
        for(int k=i;k>1;k=g->part[k].parent){
            double r[3];minus(r,p,b->a[k].p);
            copy3(jw[n],b->axis[k-1]);cross(jv[n],jw[n],r);col[n++]=4+k;
        }
        DO(j,n){
            double m[3],a[3];scale3(m,jv[j],u->mass);rot(a,I,jw[j]);
            int x=col[j];
            D3(k){d->mass[k][x]+=m[k];d->mass[x][k]+=m[k];}
            for(int k=0;k<=j;k++){
                int y=col[k];
                double z=dot3(m,jv[k])+dot3(a,jw[k]);
                d->mass[x][y]+=z;if(x!=y)d->mass[y][x]+=z;
            }
        }
        if(i>1)d->mass[i+4][i+4]+=u->armature;
    }
}
static void contact_geometry(Sole*f,const Robot*g,const Percept*e,int s,const double*local){
    int id=7+6*s;
    const Body*b=&e->body;
    const Link*l=e->d.foot+s;
    point_motion(l,local,f->p,f->v);
    copy3(f->w,l->w);double r[3],v[3],x[3],m[3],dp[3];
    minus(r,f->p,l->p);minus(v,f->v,l->v);
    cross(x,b->alpha[id],r);cross(m,l->w,v);
    plus(f->bias,b->acc[id],x);plus(f->bias,f->bias,m);copy3(f->bias+3,b->alpha[id]);
    memset(f->jac,0,sizeof f->jac);
    minus(dp,f->p,e->d.base.p);
    D3(k){
        f->jac[k][k]=1;f->jac[k+3][k+3]=1;
        basis_cross(x,k,dp);D3(j)f->jac[j][3+k]=x[j];
    }
    for(int k=id;k>1;k=g->part[k].parent){
        minus(r,dp,b->a[k].p);cross(x,b->axis[k-1],r);
        D3(j){f->jac[j][k+4]=x[j];f->jac[3+j][k+4]=b->axis[k-1][j];}
    }
    double den=sqrt(hi(1.e-24,sq(l->R[0])+sq(l->R[3])));
    f->ca=l->R[0]/den;f->sa=l->R[3]/den;
}

/* LINEAR -------------------------------------------------------------- */
// A small linear system for 35 accelerations and the two support wrenches.
// The last 12 columns of the inverse let us pin infeasible loads to physical stops.
#define NX 47
typedef struct {double A[NX][NX],b[NX];} Equations;
typedef struct {double x[NX],Y[NX][12];} Solution;
static inline void prefer(Equations*e,int j,double y,double w){
    e->A[j][j]+=w;e->b[j]+=w*y;
}
static inline void combine(Equations*e,const double*r,int n,double y,double w){
    DO(i,n)if(r[i]!=0){
        double d=w*r[i];double*row=e->A[i];
        for(int j=0;j<=i;j++)row[j]+=d*r[j];
        e->b[i]+=d*y;
    }
}
// Direct triangular elimination, no trajectory derivatives or optimization loop.
static void resolve(Equations*e,Solution*s){
    double q[NX];
    DO(i,NX){
        double*row=e->A[i];double v=e->b[i];
        memset(s->Y[i],0,12*sizeof(double));
        if(i>=NV)s->Y[i][i-NV]=1;
        DO(j,i){
            double z=row[j];
            if(z==0)continue;
            z*=q[j];row[j]=z;
            for(int k=j+1;k<=i;k++)row[k]-=z*e->A[j][k];
            v-=z*s->x[j];
            if(j>=NV){DO(k,12)s->Y[i][k]-=z*s->Y[j][k];}
        }
        s->x[i]=v;q[i]=1/hi(row[i],1e-14);
        for(int k=i+1;k<NX;k++){
            double a=e->A[k][i];
            DO(j,i)a-=row[j]*e->A[j][k];
            e->A[i][k]=a;
        }
    }
    for(int i=NX-1;i>=0;i--){
        double z=s->x[i]*q[i];
        DO(k,12)s->Y[i][k]*=q[i];
        for(int j=i+1;j<NX;j++){
            double a=e->A[j][i];z-=a*s->x[j];
            DO(k,12)s->Y[i][k]-=a*s->Y[j][k];
        }
        s->x[i]=z;
    }
}
// Impose a*x[i] + b*x[j] + c*x[z] == 0. All indices here refer to wrench components.
static inline void pin(Solution*s,int i,double a,int j,double b,int z,double c){
    double col[NX];
    DO(r,NX)col[r]=a*s->Y[r][i]+b*s->Y[r][j]+c*s->Y[r][z];
    double d=a*col[NV+i]+b*col[NV+j]+c*col[NV+z];if(d<1e-12)return;
    double v=(a*s->x[NV+i]+b*s->x[NV+j]+c*s->x[NV+z])/d;
    DO(r,NX){
        s->x[r]-=v*col[r];double t=col[r]/d;
        DO(k,12)s->Y[r][k]-=t*col[NV+k];
    }
}

/* SWING --------------------------------------------------------------- */
typedef struct {
    double swing, travel, clear, raise, forward, falling, land[2],dc[2],dcm[2],time,prec;
} Step;
static void swing_plan(Step*step,const Percept*e,int side,const Params*par,int mode){
    const Reading*d=&e->d;
    int idx=3+3*side;
    const Link*l=d->foot+side;
    const Frame*r=e->f;
    double z[6],p[6][3],v[6][3],speed[6],sc[6],x[3],u[3];
    double h=foot_floor(l,x,u),best=-1,arrival=.5;
    DO(k,6){
        z[k]=foot_floor(r[k].bodies+idx,p[k],v[k]);
        speed[k]=hypot2(v[k]);
        sc[k]=lo(1,exp(-hi(0,z[k]-.015)/.028-sq(speed[k]/.62)));
    }
    double dx[3],dir[3];
    minus(dx,p[2],p[0]);minus(dir,p[3],p[0]);
    double speedNow=speed[0],speedSoon=hypot2(dx)/.12;
    double travel=ramp(hi(speedNow,.62*speedSoon),P(80,.18),P(81,1.05));
    double slow=sc[0];
    double raised=ramp(hi(z[0],z[1]),.005,.036);
    double wantSwing=hi(travel,raised);
    double stopped=ramp(speedNow,.12,.50);
    double inair=ramp(h,.002,.016);
    double weight=clip(1.5*inair+.9*stopped+.65*raised,0,1);
    step->travel=travel;step->swing=wantSwing;
    step->clear=P(82,.036)*travel;
    step->forward=weight;
    step->raise=hi(0,step->clear-z[0]);
    step->falling=clip(.5-.7*v[0][2],0,1);
    step->prec=slow;
    step->time=arrival;
    for(int k=2;k<=5;k++){
        double w=sc[k]*exp(-.42*(k-2));
        if(w>best){
            best=w;step->time=.02+.1*(k-1);
            DO(j,2)step->land[j]=p[k][j];
        }
    }
    double hz=hi(.45,d->com[2]),omega=sqrt(G/hz);
    DO(j,2){
        double dp=sym(d->com[j]-r->com[j],.16),dv=sym(d->cv[j]-r->cv[j],1);
        double mom=(j?-1:1)*(d->moment[1-j]-r->moment[1-j])/(d->mass*hz);
        double shift=dp+(dv+P(86,.75)*mom)/omega;
        step->dcm[j]=shift;
        step->dc[j]=P(87,1.)*dp+P(88,.24)*sym(dv+P(89,.58)*mom,1.);
        step->land[j]+=P(90,1.18)*sym(shift,.22);
    }
    step->prec=best;
}
static void protect_swing(Equations*A,const Percept*e,const Sole*f,const Step*step,int side,const Params*par,int mode){
    const Link*l=e->d.foot+side,*a=e->f[0].bodies+3*(side+1);
    double p[3],v[3],pt[3],vt[3],rot_err[3];
    double z=foot_floor(l,p,v),zr=foot_floor(a,pt,vt);
    orient_error(rot_err,a->R,l->R);
    double barrier=sym(P(83,380)*(step->clear-z)-P(84,32)*v[2],P(85,30));
    double blend=step->travel*ramp(.10-z,0,.065);
    if(barrier>0&&blend>.001){
        combine(A,f->jac[2],NV,barrier-f->bias[2],P(91,.65)*blend);
    }
    if(mode<7)return;
    double t=step->time,lead=1./hi(.10,t);
    DO(j,2){
        double dx=step->land[j]-p[j];
        double aa=sym(5.5*sq(lead)*dx-3.6*lead*v[j],42);
        double w=step->forward*ramp(step->prec,.05,.55)*ramp(.39-t,0,.22);
        combine(A,f->jac[j],NV,aa-f->bias[j],P(92,.10)*w);
        double flat=j?-l->R[2]:l->R[5];
        double af=sym(P(93,220)*flat-P(94,21)*l->w[j],125);
        double weight=step->falling*step->travel*ramp(.14-z,0,.10);
        combine(A,f->jac[3+j],NV,af-f->bias[3+j],P(95,.0025)*weight);
    }
}

/* PREVIEW ------------------------------------------------------------- */
// Discount the future shortage of usable pressure around the command trajectory.
// Positive x 'spin' = rotation about +y. This augments horizontal capture velocity.
typedef struct {
    double offset[2],vel[2],spin[2],acc[2],raw[2],dcm[2],lead[2],height;
    double left[9],center[9][2],normal[9],mobility;
} Preview;
static inline double spin2(const Frame*f,int j,double m){
    return (j?-1:1)*f->moment[1-j]/(m*hi(.46,f->com[2]));
}
static void pressure_path(Preview*w,const Percept*e,const Params*par){
    const Frame*r=e->f;
    const Reading*d=&e->d;
    double H=clip(d->com[2],.49,.87),omega=sqrt(G/H),mass=d->mass;
    double discount=P(101,1.0)*omega;
    double z0[2]={0},speed0=0;
    DO(j,2){
        double u=sym(d->cv[j]-r->cv[j],1.2);
        w->spin[j]=sym((j?-1:1)*d->moment[1-j]/(mass*H)-spin2(r,j,mass),.7);
        w->vel[j]=u+w->spin[j]*P(102,.85);
        w->dcm[j]=(d->com[j]-r->com[j])+w->vel[j]/omega;
    }
    for(int l=1;l<10;l++){
        const Frame*a=r+l,*b=r+l+1,*c=r+l-1;
        double width=l==1?.12:.20,when=.02+.1*(l-1);
        double vertical=clip(G+(b->cv[2]-c->cv[2])/width,1,22),z=clip(a->com[2],.48,.89);
        double p[2][3],v[2][3],h[2],load[2],wanted[2],wt[2],axis[2][2];
        DO(s,2){
            const Link*foot=a->bodies+3+3*s;
            h[s]=foot_floor(foot,p[s],v[s]);
            double den=hi(.0001,hypot(foot->R[0],foot->R[3]));
            axis[s][0]=foot->R[0]/den;axis[s][1]=foot->R[3]/den;
            double tilt=.078*sym(foot->R[6]/.25,1);
            DO(j,2)p[s][j]-=tilt*axis[s][j];
            double sp=hypot2(v[s]);
            wt[s]=exp(-lo(15,hi(0,h[s]-.010)/.014+sq(sp/.76)+sq(v[s][2]/.8)));
            if(l<5)speed0=hi(speed0,sp);
        }
        DO(j,2){
            double dv=(b->cv[j]-c->cv[j])/width;
            double L=(spin2(b,j,mass)-spin2(c,j,mass))/width;
            double desired_acc=sym(dv+P(103,.83)*L,14);
            wanted[j]=a->com[j]-z/vertical*desired_acc;
            if(l==1)w->acc[j]=dv;
        }
        double sep[2],dl=0,ds=1e-6;
        DO(j,2){sep[j]=p[0][j]-p[1][j];dl+=sep[j]*(wanted[j]-p[1][j]);ds+=sq(sep[j]);}
        double fr=clip(dl/ds,0,1),w0=wt[0]/(wt[0]+wt[1]);
        fr=clip(fr,hi(0,1-2.2*(1-w0)),lo(1,w0*2.2));
        load[0]=fr;load[1]=1-fr;
        double center[2],off[2];
        DO(j,2){center[j]=p[1][j]+fr*sep[j];off[j]=wanted[j]-center[j];}
        DO(s,2){
            double a0=axis[s][0],a1=axis[s][1];
            double forward=sym(a0*off[0]+a1*off[1],P(104,.053));
            double lateral=sym(a0*off[1]-a1*off[0],P(105,.014));
            center[0]+=load[s]*(a0*forward-a1*lateral);center[1]+=load[s]*(a1*forward+a0*lateral);
        }
        w->left[l-1]=fr;w->normal[l-1]=vertical;
        double moving=clip((wt[0]+wt[1])*2,0,1);
        double alpha=(1-exp(-.1*discount))*exp(-discount*lo(2,when))*moving*vertical/G;
        DO(j,2){
            double deficit=sym(center[j]-wanted[j],.32);
            w->center[l-1][j]=center[j];
            w->offset[j]+=alpha*deficit;
            if(l>=2)w->lead[j]+=alpha*deficit;
        }
    }
    w->mobility=ramp(speed0,.12,.82);
    DO(j,2){w->offset[j]=sym(w->offset[j],.17);w->lead[j]=sym(w->lead[j],.14);}
}
static void aim_tasks(Preview*w,Step*step,const Percept*e,const Params*par,int mode){
    double act=w->mobility;
    DO(s,2){
        Step*t=step+s;
        DO(j,2){
            double defl=sym(w->offset[j]*act,.13);
            double center=e->d.com[j]-e->f->com[j];
            double correction=P(106,1.35)*center+P(107,.31)*w->vel[j]-P(108,.76)*defl;
            t->land[j]+=sym(correction,.28)-P(90,1.18)*sym(t->dcm[j],.22);
            t->dc[j]=sym(correction,.28);
        }
    }
}

/* FORECAST ------------------------------------------------------------ */
// A support foot already on the ground cannot teleport to the next reference.
// Predict the pressure error that will remain until each foot is free, and
// distribute recovery between the ankles now and the next available foothold.
typedef struct {
    double error[2],next[2],swing[2],pc[2],gap[2],early[2],stable[2],activity,confidence;
} Forecast;
static inline double min_dist(const double p[2][2],const double*x){
    return lo(sq(p[0][0]-x[0])+sq(p[0][1]-x[1]),sq(p[1][0]-x[0])+sq(p[1][1]-x[1]));
}
static inline double feet_fraction(const double p[2][2],const double*x,double left,double right){
    double a=p[0][0]-p[1][0],b=p[0][1]-p[1][1];
    double r=clip(((x[0]-p[1][0])*a+(x[1]-p[1][1])*b)/(a*a+b*b+.00001),0,1);
    double u=left/(left+right+.000001);
    return clip(r,hi(0,1-2.6*(1-u)),lo(1,2.6*u));
}
static void predict(Forecast*y,const Percept*e,const Sole*f,const Params*par){
    const Frame*r=e->f;
    const Reading*d=&e->d;
    double omega=sqrt(G/clip(d->com[2],.48,.83)),mass=d->mass;
    double dc[2],current[2][2],fixed[2];
    DO(j,2){
        dc[j]=sym(d->com[j]-r->com[j],.16);
        double c=(j?-1:1)*d->moment[1-j]/(mass*hi(.46,d->com[2]))-spin2(r,j,mass);
        y->error[j]=(sym(d->cv[j]-r->cv[j],1.4)+P(128,.85)*sym(c,.75))/omega+P(129,.58)*dc[j];
    }
    DO(s,2){
        double u[3],v[3];foot_floor(d->foot+s,u,v);
        fixed[s]=ramp(.032-f[s].z,0,.029);
        DO(j,2)current[s][j]=u[j];
    }
    double future=0;
    for(int k=1;k<=9;k++){
        const Frame*a=r+k,*b=a+1;
        double p[2][2],virt[2],wt[2],cap[2][2],baseP[2],footBasis[2][2];
        double z=clip(a->com[2],.4,.91);
        double normal=clip(G+(b->cv[2]-a->cv[2])/.1,1,22);
        double df=exp(-P(130,1.)*.1*omega);
        double decay=(1.-df)*exp(-P(130,1.)*.1*omega*(k-1));
        DO(j,2){
            double u=(b->cv[j]-a->cv[j])/.1;
            double momentum=(spin2(b,j,mass)-spin2(a,j,mass))/.1;
            virt[j]=.5*(a->com[j]+b->com[j])-z/normal*sym(u+P(131,.78)*momentum,14);
        }
        DO(s,2){
            int id=3*(s+1);
            const Link*ank=a->bodies+id;
            double p0[3],p1[3],v0[3],v1[3],dist[3];
            double z0=foot_floor(ank,p0,v0),z1=foot_floor(b->bodies+id,p1,v1);
            minus(dist,p1,p0);
            double height=lo(z0,z1);
            double speed=lo(hypot2(v0),hypot2(v1)),walk=hypot2(dist);
            wt[s]=exp(-lo(14,hi(0,height-.011)/P(132,.015)+sq(speed/.50)+sq(walk/.13)));
            if(k<5)y->activity=hi(y->activity,ramp(walk,.02,.115));
            fixed[s]*=1.-ramp(walk,.032,.128);
            fixed[s]*=1.-ramp(z0,.012,.043);
            if(k==1){
                y->stable[s]=fixed[s];
                y->early[s]=clip(wt[s],0,1);
            }
            double den=hi(1e-6,hypot(ank->R[0],ank->R[3]));
            double tx=sym(ank->R[6]/.28,1);
            DO(j,2){
                footBasis[s][j]=ank->R[3*j]/den;
                double mid=.5*(p0[j]+p1[j]);
                double bias=current[s][j]-mid-dc[j];
                double pivot=-.072*tx*footBasis[s][j];
                p[s][j]=mid+pivot+fixed[s]*sym(bias,.35)*P(133,1.);
            }
            cap[s][0]=P(134,.059)*(1-.75*fabs(tx));
            cap[s][1]=P(135,.016);
        }
        double load=feet_fraction(p,virt,wt[0],wt[1]);
        double off[2];
        DO(j,2){baseP[j]=load*p[0][j]+(1-load)*p[1][j];off[j]=virt[j]-baseP[j];}
        DO(s,2){
            double c=footBasis[s][0],sn=footBasis[s][1];
            double x=sym(c*off[0]+sn*off[1],cap[s][0]),q=sym(-sn*off[0]+c*off[1],cap[s][1]);
            double frac=s?1-load:load;
            baseP[0]+=frac*(c*x-sn*q);baseP[1]+=frac*(sn*x+c*q);
        }
        double alpha=decay*clip((wt[0]+wt[1])*2.5,0,1)*normal/G;
        DO(j,2){
            double err=alpha*sym(baseP[j]-virt[j],.32);
            y->error[j]-=P(136,.86)*err;
            y->gap[j]+=err;
            if(k==1)y->pc[j]=baseP[j]+dc[j];
        }
        y->swing[0]+=alpha*load*(1-fixed[0]);y->swing[1]+=alpha*(1-load)*(1-fixed[1]);
    }
    y->confidence=y->swing[0]+y->swing[1];
    DO(j,2){
        double x=clip(y->confidence,.26,.85);
        y->next[j]=sym(P(137,1.0)*dc[j]+P(138,.86)*y->error[j]/x,.28);
        y->error[j]=sym(y->error[j],.22);
    }
}
static void forecast(Equations*A,const Forecast*y,Step*t,const Percept*e,const Sole*f,const Params*par,int mode){
    if(mode!=17){
        DO(s,2){
            double amount=P(139,.78)*(.35+.65*y->activity);
            DO(j,2){
                double delta=y->next[j]-t[s].dc[j];
                t[s].land[j]+=amount*P(140,.95)*delta;
                t[s].dc[j]+=amount*delta;
            }
        }
    }
    if(mode!=16){
        DO(j,2){
            double base=y->pc[j]+P(141,1.55)*y->error[j];
            double out=e->d.com[j]+sym(base-e->d.com[j],.39);
            double row[NX]={0};
            DO(s,2){
                row[NV+6*s+2]=f[s].p[j]-out;
                row[NV+6*s+(j?3:4)]=(j?1:-1);
            }
            combine(A,row,NX,0.,P(142,1.3)*(.35+.65*y->activity));
        }
    }
}

/* RECOVERY ------------------------------------------------------------ */
// A stumble is often visible in momentum while the pelvis is still upright.
// Allow one bounded corrective step if the projected motion leaves the usable support.
static void intercept(Equations*A,const Percept*e,const Forecast*y,Sole*f,Step*step,Memory*h,const Params*par,int mode){
    const Frame*r=e->f;
    const Reading*d=&e->d;
    double vgoal[2],speed[2],p[2][2],v[2][2],xi[2],delta[2],p0[3],v0[3],risk[2],can[2];
    double z=hi(.41,d->com[2]),w=sqrt(G/z),W=0;
    DO(s,2){
        foot_floor(d->foot+s,p0,v0);
        DO(j,2){p[s][j]=p0[j];v[s][j]=v0[j];}
        can[s]=ramp(.024-f[s].z,0,.024);W+=can[s];
    }
    DO(j,2){
        vgoal[j]=.64*r->cv[j]+.36*r[2].cv[j];
        double spin=(j?-1:1)*d->moment[1-j]/(d->mass*z);
        double u=d->cv[j]-vgoal[j]+P(143,.76)*(spin-spin2(r,j,d->mass));
        speed[j]=d->cv[j]+P(143,.76)*spin;
        xi[j]=d->com[j]+speed[j]/w;
        double a=P(144,.5);h->lean[j]=(1-a)*h->lean[j]+a*u;
        risk[j]=(1-P(145,.35))*h->lean[j]+P(145,.35)*w*y->error[j];
    }
    double a=feet_fraction(p,xi,hi(.03,can[0]),hi(.03,can[1]));
    DO(j,2)delta[j]=xi[j]-(p[0][j]*a+p[1][j]*(1-a));
    double mag=hypot2(risk),det=hypot2(delta),along=delta[0]*risk[0]+delta[1]*risk[1];
    double refspeed=hypot2(vgoal);
    double danger=mag+.4*hi(0,along/(mag+.03)-.06);
    double urgency=P(146,.26)+P(147,.108)*lo(refspeed,2.);
    if(h->cool>0)h->cool--;
    if(h->catch_leg&&((h->age>5&&f[h->catch_leg-1].z<.003&&h->age>=(int)P(148,8))
                      ||h->age>=(int)P(149,14))){
        h->catch_leg=0;h->cool=(int)P(150,3);
    }
    if(!h->catch_leg&&!h->cool&&W>.52&&d->com[2]>.45-.16*e->duck&&r->com[2]>.49-.17*e->duck&&fabs(r->cv[2])<1.6
       &&danger>urgency&&det>P(151,.055)&&along>-.01){
        double rank[2];
        DO(s,2){
            double dist=0;DO(j,2)dist+=(p[s][j]-d->com[j])*risk[j]/(mag+.04);
            double side=(s?-1:1)*(risk[0]*d->base.R[1]+risk[1]*d->base.R[4])/(mag+.04);
            rank[s]=1.8*(1-can[s])+.85*step[s].swing+P(152,.65)*side+P(153,.68)*dist
                    -1.25*(1-can[1-s])-f[s].press*.4+.25*(1-y->early[s]);
        }
        int s=rank[1]>rank[0];h->catch_leg=1+s;h->steps++;h->age=0;
        h->lift0=f[s].z;h->urgent=mag;
    }
    if(!h->catch_leg)return;
    int s=h->catch_leg-1;
    double age=h->age*DT;h->age++;
    double duration=P(154,.178)-.052*ramp(h->lift0,.002,.084);
    double remaining=hi(.025,duration-age),level=clip(age/duration,0,1);
    double lift=sin(3.14159265*level);
    double norm=sqrt(sq(d->base.R[1])+sq(d->base.R[4])+.001);
    double dest[2],lim[2],reach=0;
    DO(j,2){
        double side=(s?-1:1)*d->base.R[3*j+1]/norm;
        double ref=P(155,.105)*vgoal[j]+P(156,.102)*side;
        double offset=P(157,.35)*h->lean[j];
        double space=ref+offset;
        dest[j]=d->com[j]+space;
        lim[j]=side;
        reach+=space*side;
    }
    DO(j,2){
        dest[j]+=lim[j]*hi(0,.052-reach);
        double pos=sym(dest[j]-d->com[j],P(158,.34));
        double target=d->com[j]+pos;
        h->dest[j]=h->age==1?target+remaining*d->cv[j]:h->dest[j]-DT*e->v[j];
        dest[j]=(1-P(159,.25))*(target+remaining*d->cv[j])+P(159,.25)*h->dest[j];
    }
    double air=1-ramp(level,.68,1.);
    int swing=level<.93;
    if(swing){
        f[s].press*=1.-.999*air;step[s].swing=hi(air,step[s].swing);
        step[s].travel*=1-air;
        if(mode>=20){f[1-s].press=hi(f[1-s].press,.8*f[1-s].conf);step[1-s].swing*=1-air;}
    }
    double aGain=P(160,430),vGain=P(161,33);
    double zcmd=P(162,.045)*lift-.006*level+lo(.12,h->lift0)*(1-level);
    double vz=P(162,.045)*3.14159265/duration*cos(3.14159265*level);
    double az=sym(P(163,620)*(zcmd-f[s].z)+P(164,32)*(vz-f[s].v[2]),28);
    double influence=clip((1.44-level)*1.7,0.,1.);
    if(f[s].z<.005&&level>=1)influence=0;
    combine(A,f[s].jac[2],NV,az-f[s].bias[2],P(165,1.6)*influence);
    DO(j,2){
        double aa=sym(aGain*(dest[j]-p[s][j])-vGain*v[s][j],P(166,46));
        combine(A,f[s].jac[j],NV,aa-f[s].bias[j],P(167,.54)*influence);
        double flat=(j?-d->foot[s].R[2]:d->foot[s].R[5]);
        combine(A,f[s].jac[3+j],NV,270*flat-25*f[s].w[j]-f[s].bias[3+j],.004*influence);
    }
    if(mode>=20){
        double q=hi(.45,lo(e->rq[0][2],.73));
        prefer(A,2,sym(P(168,245)*(q-d->base.p[2])-24*d->base.v[2],5.),P(169,1.6)*influence);
    }
}

/* GROUND -------------------------------------------------------------- */
// Use the lowest reachable limb as a posture cue. All points are computed relative to the robot.
static inline double bottom(const Link*l,double x,double y,double z,double radius){
    return l->p[2]+x*l->R[6]+y*l->R[7]+z*l->R[8]-radius;
}
typedef struct {double low,flat,kneel[2],crouch,deep,hand,kneeHeight[2],fold[2];} Ground;
static void posture(Ground*pose,const Frame*r,const Params*par){
    const Link*base=r->bodies;double z=base->p[2];
    double a[2],k[2],hand[2],lowest[2];
    DO(s,2){
        const Link*kn=base+2+3*s,*foot=kn+1,*wrist=base+10+s*3;
        double p[3],v[3];
        a[s]=foot_floor(foot,p,v);
        k[s]=bottom(kn,.01,0,0,.045);
        hand[s]=bottom(wrist,.15,s?.02:-.02,0,.035);
        lowest[s]=lo(k[s],a[s]);
        pose->fold[s]=r->q[7+6*s+3];
    }
    double floor=lo(lowest[0],lowest[1]);
    pose->low=z-floor;
    pose->hand=lo(hand[0],hand[1])-floor;
    double lying=hi(ramp(.43-pose->low,.02,.19),ramp(.68-base->R[8],0,.4));
    pose->flat=ramp(.53-pose->low,.01,.17)*lying;
    DO(s,2){
        pose->kneeHeight[s]=k[s]-floor;
        pose->kneel[s]=ramp(P(170,.16)-pose->kneeHeight[s],0,.11)*ramp(pose->fold[s],1.32,1.80)*ramp(base->R[8],.40,.84);
    }
    double both=lo(pose->kneel[0],pose->kneel[1]);
    pose->deep=both;
    pose->crouch=ramp(.70-pose->low,.01,.13)*(1-hi(pose->kneel[0],pose->kneel[1]))*(1-pose->flat);
}

/* BALANCE ------------------------------------------------------------- */
// Compute the loads and accelerations of one rigid body tree at one instant.
// A load is expressed per kilogram, so each force component has acceleration units.
static void footprint(Sole*f,const Robot*g,const Percept*e,int s,const Params*par){
    const Link*l=e->d.foot+s;
    double tx=sym(l->R[6]/P(41,.18),1),ty=sym(l->R[7]/.16,1);
    double at[3]={.039-P(42,.083)*tx,-.019*ty,-.035};
    contact_geometry(f,g,e,s,at);
    double p[3],v[3],u[3],w[3],z;
    f->z=foot_floor(l,p,v);
    const Link*r=e->f[0].bodies+3*(s+1);
    f->low=foot_floor(r,u,w);
    z=foot_floor(e->f[1].bodies+3*(s+1),p,v);
    f->gap=hi(0,f->z-.002+.008*sym(f->v[2],.6));
    f->conf=exp(-lo(18,f->gap/P(43,.006)));
    f->press=f->conf*exp(-lo(7,hi(0,.5*(f->low+z)-.009)/P(44,.025)+.1*lo(3,norm2(w))));
    f->cap[0]=P(45,.022)*(1-.82*fabs(ty)); // max roll moment per normal force
    f->cap[1]=P(46,.083)*(1-.88*fabs(tx));
    f->cap[2]=P(47,.044)*(1-.5*fabs(tx));
}
// Connect generalized acceleration and sole loads to an unactuated base or a motor.
static inline void wrench_row(double*row,const Dynamics*d,const Sole*f,int i,double mass){
    memcpy(row,d->mass[i],sizeof(double)*NV);
    DO(s,2)DO(k,6)row[NV+6*s+k]=-mass*f[s].jac[k][i];
}
static void physical(Equations*A,const Dynamics*dyn,const Sole*f,const Reading*d,const Params*par){
    DO(i,6){
        double row[NX];wrench_row(row,dyn,f,i,d->mass);
        combine(A,row,NX,-d->bias[i],i<3?P(58,8):P(59,20));
    }
    DO(s,2){
        int j=NV+6*s;
        double w=lo(1e4,1/sq(hi(.0001,f[s].press)));
        DO(k,3)prefer(A,j+k,0,(k==2?P(48,.003):P(49,.012))*w);
        DO(k,3)prefer(A,j+3+k,0,(k==2?.8:.32)*w);
    }
}
static void balance_tasks(Equations*A,const Dynamics*dyn,const Sole*f,const Percept*e,const Params*par){
    const Reading*d=&e->d;
    const Frame*r=e->f;
    const Link*a=&d->base,*b=r->bodies,*next=r[2].bodies;
    double tilt[3];orient_error(tilt,b->R,a->R);
    D3(j){
        int z=j==2;
        double ep=sym(b->p[j]-a->p[j],.15);
        double ev=sym(b->v[j]-a->v[j],1.5);
        double acc=sym((next->v[j]-b->v[j])/.12,12)*P(34,.70);
        double ap=acc+(z?P(30,175):P(31,36))*ep+(z?P(32,23):P(33,9))*ev;
        prefer(A,j,ap,z?P(35,.8):P(36,.12));
        double wp=P(37,220)*sym(tilt[j],.45)+P(38,26)*sym(b->w[j]-a->w[j],5)
                  +P(39,.6)*sym((next->w[j]-b->w[j])/.12,50);
        prefer(A,j+3,wp,(z?.6:1)*P(40,.012));
        double cp=sym(r->com[j]-d->com[j],.12),cv=sym(r->cv[j]-d->cv[j],1.8);
        double ca=P(26,.88)*sym((r[2].cv[j]-r->cv[j])/.12,14);
        double cmd=ca+(z?P(28,135):P(24,26))*cp+(z?P(29,17):P(25,8))*cv;
        double row[NX]={0};row[NV+j]=row[NV+6+j]=1;
        combine(A,row,NX,cmd+(z?G:0),z?.5:P(27,1.25));
    }
}
static void pose_tasks(Equations*A,const Percept*e,const Robot*g,const Params*par,double*desired,int mode){
    const Reading*d=&e->d;const Frame*r=e->f;
    DO(i,NJ){
        int l=i+6,arm=i>=15,ankle=i<12&&(i%6>=4);
        double p=d->q[7+i],v=d->v[l],p0=r->q[7+i],v0=r->v[l];
        const Part*z=g->part+i+2;
        double mid=.5*(z->range[0]+z->range[1]),rad=.45*(z->range[1]-z->range[0]);
        p0=clip(p0,mid-rad,mid+rad);
        double ff=.7*(r[1].v[l]-v0)/.02+.3*(r[2].v[l]-v0)/.12;
        if(mode>=30){
            double factor=arm?P(215,.75):P(216,.7);
            double acc=(e->shortV[3][i]-e->shortV[0][i])/.06;
            ff+=factor*(acc-ff);
            double anticip=arm?P(217,.012):P(218,.005);
            v0+=anticip*sym(acc,120);
        }
        double k=arm?P(53,22):P(50,19),w=arm?P(54,.002):P(51,.0016);
        double cmd=sq(k)*sym(p0-p,.55)+P(52,1.65)*k*sym(v0-v,9)+P(55,.68)*sym(ff,130);
        desired[i]=sym(cmd,arm?350:280);
        if(ankle)w*=P(56,.42);
        if(i>=12&&i<15)w*=P(57,2.5);
        prefer(A,l,desired[i],w);
    }
}
static void foot_tasks(Equations*A,const Percept*e,const Sole*f,int side,const Params*par,const Step*step,int mode){
    const Reading*d=&e->d;const Frame*r=e->f;
    const Link*l=d->foot+side;
    int idx=3*(side+1);
    const Link*a=r->bodies+idx,*b=r[2].bodies+idx;
    double u[3],v[3],p[3],vel[3],err[3],rot_err[3],dp[3];
    double center[]={.039,0,-.035};
    point_motion(a,center,p,vel);point_motion(l,center,u,v);point_motion(b,center,err,dp);
    orient_error(rot_err,a->R,l->R);
    double on=f->conf;
    double s=on*(.3+.7*f->press);
    if(mode>=6)s*=1-P(96,.90)*step->swing;
    // Horizontal placement during swing. When falling to one side, move that foot out to catch it.
    D3(j){
        int z=j==2;
        double rel=p[j]-u[j],dv=vel[j]-v[j];
        if(!z){
            rel+=mode>=7?step->dc[j]:P(60,1.2)*(d->com[j]-r->com[j])+P(61,.20)*sym(d->cv[j]-r->cv[j],.9);
            dv+=P(62,.75)*(d->cv[j]-r->cv[j]);
        }
        double free=sym(P(63,230)*rel+P(64,24)*dv+.65*sym((dp[j]-vel[j])/.12,18),50);
        double fixed=sym(-P(65,29)*f->v[j]-(z?400*f->z:0),z?8:3);
        double blend=clip(s*1.12,0,1);
        double goal=blend*fixed+(1-blend)*free;
        combine(A,f->jac[j],NV,goal-f->bias[j],P(66,.048)+(z?P(67,1.8):P(68,.9))*s);
        double afree=sym(220*rot_err[j]+22*(a->w[j]-l->w[j]),150);
        double afixed=sym(-24*l->w[j],80);
        if(!z){
            afixed+=150*(j?l->R[2]*-1:l->R[5]);
        }
        double mix=blend*(z?.9:clip(1-2.8*sqrt(sq(l->R[6])+sq(l->R[7])),0,1));
        combine(A,f->jac[j+3],NV,(1-mix)*afree+mix*afixed-f->bias[j+3],P(69,.00045)+P(70,.002)*mix);
    }
}
// Saturate unsupported loads, friction, centre of pressure and torsion while maintaining the balance equations.
static void stops(Solution*s,const Sole*f,const Params*par){
    int locked[2]={0};
    DO(pass,4){
        int changed=0;
        DO(i,2){
            int k=6*i,z=k+2;const double*q=s->x+NV+k;
            if(locked[i]==63)continue;
            if(q[2]<-1.e-5||f[i].conf<.0001){
                DO(j,6)pin(s,k+j,1,k,0,z,0);
                locked[i]=63;changed=1;continue;
            }
            double ca=f[i].ca,sa=f[i].sa;
            DO(h,5){
                if(locked[i]&(1<<h))continue;
                double lim=h<3?f[i].cap[h]:P(71,.63);
                int a=h<3?k+3:k,b=a+1;
                double u=ca,v=sa;
                if(h==2){a=k+5;u=1;v=0;}
                if(h==1||h==4){u=-sa;v=ca;}
                double m=u*s->x[NV+a]+v*s->x[NV+b];
                if(fabs(m)>lim*hi(0,q[2])+1e-6){
                    pin(s,a,u,b,v,z,m>0?-lim:lim);
                    locked[i]|=1<<h;changed=1;
                }
            }
        }
        if(!changed)break;
    }
}
static inline double servo(const Motor*u,const Reading*d,int i,double tau,double acc,const Params*par){
    double v=d->v[i+6],p=d->q[i+7],kp=u->kp[i],kd=u->kd[i];
    double val=p+P(75,.0075)*v+(sym(tau,1.04*u->limit[i])+kd*(v+P(76,.0125)*acc))/kp+.0000625*acc;
    return val;
}
static void motor_cost(Equations*A,const Robot*g,const Percept*e,const Sole*f,const Dynamics*dyn,const Params*par,const Memory*h){
    if(!h->tick)return;
    const Motor*u=&g->motor;const Reading*d=&e->d;
    DO(i,NJ){
        double row[NX];wrench_row(row,dyn,f,6+i,g->mass);
        double kp=u->kp[i],kd=u->kd[i];
        row[6+i]+=kp*.0000625+kd*P(76,.0125);
        double b=kp*(h->qcmd[i]-d->q[7+i])-(kp*P(75,.0075)+kd)*d->v[6+i]-d->bias[i+6];
        double strength=i<12?P(115,.40):i<15?P(116,.15):P(117,.10);
        combine(A,row,i<12?NX:NV,b,strength/sq(.25*u->limit[i]));
    }
}

/* KNEEL --------------------------------------------------------------- */
// Contact geometry for folded legs. Each side has two support points instead
// of an assumed flat sole wrench. Candidate points never come from the simulation.
typedef struct {int id;double p[3],v[3],bias[3],J[3][NV],z,refz,active;} Patch;
static inline double floor_piece(const Link*l,const double*offset,double rad){
    return l->p[2]+dot3(l->R+6,offset)-rad;
}
static void surface(Patch*h,int link,const double*offset,double radius,const Robot*g,const Percept*e){
    const Body*b=&e->body;
    const Link*l=b->a+links[link],*ref=e->f->bodies+link;
    int id=links[link];h->id=id;
    double q[3],x[3],v[3],r[3],u[3],w[3];
    point_motion(l,offset,q,v);
    q[2]-=radius;
    minus(r,q,l->p);
    cross(x,l->w,r);plus(h->v,l->v,x);
    h->z=q[2];h->refz=floor_piece(ref,offset,radius)-e->f->bodies->p[2];
    copy3(h->p,q);
    cross(u,l->w,x);cross(w,b->alpha[id],r);plus(h->bias,b->acc[id],w);plus(h->bias,h->bias,u);
    memset(h->J,0,sizeof h->J);
    D3(k){
        h->J[k][k]=1;
        basis_cross(x,k,q);D3(j)h->J[j][3+k]=x[j];
    }
    for(int k=id;k>1;k=g->part[k].parent){
        minus(r,q,b->a[k].p);cross(x,b->axis[k-1],r);
        D3(j)h->J[j][k+4]=x[j];
    }
}
static void limb_contacts(Patch*h,const Robot*g,const Percept*e,int s,int mode,const Params*par){
    int link=3+3*s;
    const Link*foot=e->body.a+links[link];
    double toe[3]={.039-.09*sym(foot->R[6]/.100,1),-.020*sym(foot->R[7]/.14,1),-.025};
    const Link*knee=e->body.a+links[link-1];
    double tip[3]={.01,0,0},shin[3]={.01,0,-.15},brace[3]={.01,0,-.28};
    double fore[3]={.119,0,-.025},rear[3]={-.044,0,-.025};
    double low=lo(floor_piece(knee,tip,.045),floor_piece(knee,shin,.045));
    if(low>floor_piece(foot,toe,.01)+.08&&e->q[7+6*s+3]<2.22){
        surface(h,link,fore,.01,g,e);surface(h+1,link,rear,.01,g,e);
    }else{
        surface(h,link,toe,.01,g,e);
        if(floor_piece(knee,brace,.030)<low)
            surface(h+1,link-1,brace,.030,g,e);
        else surface(h+1,link-1,knee->R[8]>.04?shin:tip,.045,g,e);
    }
    if(mode>=44){
        int wrist=s?13:10;
        double hand[3]={.15,s?.02:-.02,0};
        double z=floor_piece(e->body.a+links[wrist],hand,.035);
        int hi=h[0].z>h[1].z?0:1;
        if(z<h[hi].z-.015)surface(h+hi,wrist,hand,.035,g,e);
    }
}
static void choose_support(Patch*h,const Percept*e,const Params*par,double*base){
    const Reading*d=&e->d;
    double low=5,rlo=5;
    DO(i,4){low=lo(low,h[i].z);rlo=lo(rlo,h[i].refz);}
    double k=0,v[3]={0};
    DO(i,4){
        Patch*u=h+i;
        u->z-=low;u->refz-=rlo;
        double speed[3];plus(speed,u->v,e->v);
        u->active=exp(-lo(16,hi(0,u->z-.003)/P(170,.012)+hi(0,u->refz-.014)/P(171,.08)));
        double w=u->active*exp(-lo(6,(sq(speed[0])+sq(speed[1]))/.6));k+=w;
        addscale(v,u->v,-w);
    }
    base[0]=-low;base[1]=-rlo;
    D3(j)base[j+2]=k>.05?v[j]/k:e->v[j];
}
static void row4(double*row,const Dynamics*dyn,const Patch*h,int j,double mass){
    memcpy(row,dyn->mass[j],NV*8);
    DO(s,4)D3(k)row[NV+3*s+k]=-mass*h[s].J[k][j];
}
static void bound4(Solution*s,const Params*par){
    int fixed[4]={0};double mu=P(172,.65);
    DO(pass,3){
        int changed=0;
        DO(k,4){
            if(fixed[k]==7)continue;
            int i=3*k;double*x=s->x+NV+i;
            if(x[2]<-1.e-7){
                D3(j)pin(s,i+j,1,i,0,i,0);fixed[k]=7;changed=1;
            }else DO(j,2)if(!(fixed[k]&(1<<j))&&fabs(x[j])>hi(0,mu*x[2])+1.e-6){
                pin(s,i+j,1,i+j,0,i+2,x[j]>0?-mu:mu);fixed[k]|=1<<j;changed=1;
            }
        }
        if(!changed)break;
    }
}
static void kneeling(const Robot*g,const Percept*e,const Dynamics*dyn,Memory*h,const Params*par,int mode,double*out,double blend){
    const Reading*d=&e->d;const Frame*r=e->f;
    const Motor*u=&g->motor;
    Patch p[4]={0};
    DO(s,2)limb_contacts(p+2*s,g,e,s,mode,par);
    double base[5];choose_support(p,e,par,base);
    Equations a={0};Solution z;
    double diff[3],row[NX],desired[NJ];
    orient_error(diff,r->bodies->R,d->base.R);
    DO(j,6){row4(row,dyn,p,j,d->mass);combine(&a,row,NX,-d->bias[j],j<3?8:20);}
    DO(s,4){
        Patch*f=p+s;
        double confidence=f->active;
        D3(j){
            int k=NV+3*s+j;
            double vel=f->v[j]+base[2+j];
            double target=-P(173,31)*sym(vel,2.);
            double forceWeight=(j==2?P(174,.003):P(175,.008))/hi(.00004,sq(confidence));
            prefer(&a,k,0,forceWeight);
            double weight=(j==2?P(176,1.05):P(177,.43))*confidence;
            combine(&a,f->J[j],NV,target-f->bias[j],weight);
        }
    }
    D3(j){
        int vert=j==2;double vel=base[2+j];
        double dx=vert?base[1]-base[0]:r->bodies->p[j];
        double dv=r->bodies->v[j]-vel;
        double accel=(vert?P(178,192):P(179,17))*sym(dx,.13)+(vert?P(180,27):P(181,13))*sym(dv,1.5);
        double turn=P(182,184)*sym(diff[j],.60)+P(183,27)*sym(r->bodies->w[j]-d->base.w[j],3.);
        prefer(&a,j,sym(accel,12.),vert?P(184,.68):P(185,.6));
        prefer(&a,j+3,turn,(vert?.5:1)*P(186,.06));
        double w[NX]={0};
        DO(k,4)w[NV+3*k+j]=1.;
        double comvel=vel+d->cv[j]-d->base.v[j];
        double goal=sym(P(187,9.2)*(r->cv[j]-comvel),6.)+(vert?G:0);
        combine(&a,w,NX,goal,vert?.4:P(188,.8));
    }
    pose_tasks(&a,e,g,par,desired,mode);
    DO(i,NJ){
        row4(row,dyn,p,6+i,g->mass);
        double kp=u->kp[i],kd=u->kd[i],scaled=.25*u->limit[i];
        row[6+i]+=kp*.0000625+kd*P(76,.0125);
        double b=kp*(h->qcmd[i]-d->q[7+i])-(kp*P(75,.0075)+kd)*d->v[6+i]-d->bias[i+6];
        if(h->tick)combine(&a,row,NX,b,(i<12?P(189,.31):P(190,.28))/sq(scaled));
        // A folded knee has little room before the physical stop.
        if(i==3||i==9){
            double q=lo(2.69,r->q[7+i]);double v=r->v[6+i];
            prefer(&a,i+6,P(191,290)*sym(q-d->q[7+i],.55)+P(192,35)*(v-d->v[6+i]),P(193,.003));
        }
    }
    resolve(&a,&z);bound4(&z,par);
    DO(i,NJ){
        row4(row,dyn,p,6+i,g->mass);
        double tau=d->bias[i+6];DO(j,NX)tau+=row[j]*z.x[j];
        double val=servo(u,d,i,tau,z.x[6+i],par);
        double count=i>=15?P(194,.19):P(195,.03);
        val+=count*(r[1].q[i+7]+.055*r[1].v[6+i]-val);
        if(h->tick)val=h->qcmd[i]+u->scale[i]*sym((val-h->qcmd[i])/u->scale[i],P(196,1.45));
        double mix=i>=15?P(197,.38):1.;
        out[i]+=blend*mix*(val-out[i]);
    }
    D3(j){
        double val=0;DO(k,4)val+=z.x[NV+k*3+j];
        h->last_force[j]+=blend*(sym(val,30.)-h->last_force[j]);
    }
}
static void low_mode(const Robot*g,const Percept*e,const Dynamics*dyn,Memory*h,const Params*par,int mode,double*out){
    const Frame*r=e->f;
    Ground state={0};
    // This branch uses its own thresholds. Separate the optional tuning keys.
    Params empty={0};posture(&state,r,&empty);
    double near=hi(state.kneel[0],state.kneel[1]);
    double blend=ramp(near,.07,.78);
    if(mode>=44)blend=hi(blend,state.flat);
    if(mode>=45)blend=hi(blend,ramp(P(198,.58)-state.low,.0,.15));
    if(blend<.001)return;
    kneeling(g,e,dyn,h,par,mode,out,blend*P(199,.98));
}

/* GUARD --------------------------------------------------------------- */
// A limited preview of commanded velocity can remove overcorrection at a
// mechanical stop while retaining a torque reserve for supporting weight.
static void guard_output(double*out,const Percept*e,const Robot*g,const Params*par){
    const Motor*u=&g->motor;
    DO(i,NJ){
        const Part*z=g->part+i+2;
        double mid=.5*(z->range[0]+z->range[1]),rad=.45*(z->range[1]-z->range[0]);
        double x=e->d.q[7+i]-mid,v=e->d.v[6+i];
        double a=out[i]-mid,k=u->kp[i],d=u->kd[i];
        double side=x+P(239,.062)*v>=0?1.:-1.;
        double dist=rad-side*x;
        double w=ramp(P(238,.01)-dist+.048*hi(0,side*v),-.018,.055);
        if(w<.001)continue;
        double torque=e->d.bias[i+6];
        double safe=side*(rad-P(238,.01))+torque/k-d/k*side*hi(0,side*v)*P(247,.34);
        double change=side*(safe-a);
        if(change<0)out[i]+=side*w*hi(-u->scale[i],change)*(i>=15?P(248,.87):i>=12?P(249,.46):P(250,.25));
    }
}

/* ROUTE --------------------------------------------------------------- */
// Integrate travel in the local level frame using gyro/foot odometry. The
// commanded motion is known only up to a translation. Correct a route error
// by small changes of the pressure distribution and swing-foot destination.
// Leave instantaneous reference positions and velocity history untouched.
static void steer(Equations*A,const Percept*e,const Forecast*y,Sole*f,Step*t,Memory*h,const Params*par,int mode){
    const Frame*r=e->f;
    const Reading*d=&e->d;
    double gap[2],u[2],pace=hypot2(r->cv);
    double active=clip(P(200,.2)+y->activity,0,1)*ramp(d->com[2],.40,.63);
    double tilt[3];orient_error(tilt,r->bodies->R,d->base.R);
    active*=1.-P(201,.83)*ramp(hypot2(tilt)+.7*hypot2(y->error),.10,.36);
    DO(j,2){
        double dx=r->bodies->v[j]-e->v[j];
        double a=h->odomError[j]*(1.-P(202,.105)*DT)+.5*DT*(dx+h->previousError[j]);
        h->previousError[j]=dx;
        h->odomError[j]=gap[j]=sym(a,.61);
    }
    double k=P(203,.56),v=P(204,.154);
    double scale=k*active/hi(1.,hypot2(gap)*k/v);
    DO(j,2){
        u[j]=scale*gap[j];
        if(mode==54||mode==57||mode==58||mode==60){
            double row[NX]={0};
            DO(s,2){
                row[NV+6*s+2]=f[s].p[j]-d->com[j];
                row[NV+6*s+(j?3:4)]=(j?1:-1);
            }
            // Bias existing CoP objective RHS. A forward error calls for a
            // smaller forward CoP relative to the measured centre of mass.
            double a=-u[j]*P(205,.22)*G*P(142,1.3)*(.35+.65*y->activity);
            for(int i=NV;i<NX;i++)A->b[i]+=a*row[i];
        }
        if(mode==55||mode==57||mode==59||mode==60){
            DO(s,2){
                double d=-u[j]*P(206,.19);
                t[s].dc[j]+=d;t[s].land[j]+=P(207,1.)*d;
            }
        }
        if(mode==56||mode==58||mode==59||mode==60){
            double boost=P(208,.72)*P(27,1.25)*P(25,8)*u[j];
            DO(s,2)A->b[NV+6*s+j]+=boost;
            A->b[j]+=P(209,1.)*P(36,.12)*P(33,9)*u[j];
        }
    }
}

/* CRADLE -------------------------------------------------------------- */
// Settle on both knees and toes. Choose a triangle containing the nominal
// centre of mass and give each motor a bounded target about that posture.
static double fold_shape(const Frame*r,const Params*par){
    const Link*base=r->bodies;
    double k[2],a[2],foot[3],speed[3],width=1.;
    DO(s,2){
        k[s]=bottom(base+2+3*s,.01,0,0,.045);
        a[s]=foot_floor(base+3+3*s,foot,speed);
        width=lo(width,ramp(r->q[7+s*6+3],1.13,1.80));
    }
    double floor=lo(lo(k[0],k[1]),lo(a[0],a[1]));
    double peak=hi(k[0],k[1])-floor;
    double b=ramp(P(219,.195)-peak,0,.105)*ramp(base->R[8],.55,.83);
    return b*width;
}

/* FOLD ---------------------------------------------------------------- */
// A visible fold of both knees activates a three-part landing, settling, and
// weight-bearing maneuver. The clock follows the posture, not the clip id.
static int fold_program(const Robot*g,const Percept*e,Memory*h,const Params*par,double*out){
    const Frame*r=e->f;
    const Motor*u=&g->motor;const Reading*d=&e->d;
    double blend=fold_shape(r,par);
    if(blend<.005){h->fold_time=0;return 0;}
    double t=h->fold_time*DT;
    if(blend>.50)h->fold_time++;
    double one=1.-ramp(t,P(1,.055),P(1,.055)+.085);
    double late=ramp(t,P(2,.17),P(2,.17)+P(3,.15)),mid=1.-one-late;
    double pitch=-asin(sym(d->base.R[6],.99)),ref=-asin(sym(r->bodies->R[6],.99));
    double roll=asin(sym(d->base.R[7],.99));
    double rate=d->base.w[0]*d->base.R[1]+d->base.w[1]*d->base.R[4];
    double stab=sym(pitch-ref+P(4,.12)*rate,.66);
    double theta=P(5,-.34)+P(6,-.65)*ref;
    double hi0=one*P(7,-.15)+mid*P(8,-.36)+late*theta;
    double knee=one*P(9,1.97)+mid*P(10,2.17)+late*P(11,2.04);
    double ankle=one*P(12,.005)+mid*P(13,-.46)+late*P(14,-.44);
    double spine=one*P(15,.19)+mid*P(16,-.08)+late*P(17,-.16);
    double shoulder=one*P(18,.56)+mid*P(19,.22)+late*P(220,.13);
    double aim[15],du[15]={0};
    DO(s,2){
        int i=s*6;double dir=s?-1:1;
        aim[i]=hi0+P(221,.20)*stab;
        aim[i+1]=dir*P(222,-.13)+P(223,-.26)*roll;
        aim[i+2]=dir*P(224,.02);
        aim[i+3]=knee+P(225,.21)*stab;
        aim[i+4]=ankle+P(226,.24)*stab;
        aim[i+5]=dir*P(227,.01);
    }
    aim[12]=r->q[19];aim[13]=r->q[20]+P(228,-.32)*roll;
    aim[14]=spine+P(238,-.51)*stab+P(239,.61)*r->q[21];
    DO(i,15){
        double q=d->q[7+i],v=d->v[6+i];
        double kp=i>=12?P(240,2.):i%6==0?P(241,2.4):i%6==3?P(242,1.6):P(243,1.2);
        double k=i>=12?P(244,.034):P(245,.023);
        double y=q+sym(kp*(aim[i]-q)-k*v,3.66*u->scale[i]);
        if(h->tick)y=h->qcmd[i]+sym(y-h->qcmd[i],P(246,1.7)*u->scale[i]);
        out[i]+=blend*(y-out[i]);
    }
    DO(i,14){
        int j=i+15;
        if(i%7>=5)continue;
        double y=r[1].q[7+j]+P(247,.053)*r[1].v[6+j]+d->bias[j+6]/u->kp[j];
        if(i%7==0)y+=shoulder+P(248,.39)*stab;
        if(i%7==3)y+=P(249,-.12)+one*P(250,.24);
        if(h->tick)y=h->qcmd[j]+sym(y-h->qcmd[j],P(251,1.45)*u->scale[j]);
        out[j]+=blend*P(252,.82)*(y-out[j]);
    }
    return blend>.998;
}

/* KNEEL GAINS --------------------------------------------------------- */
static const Params kneel_gains={{
    0, 0.01517281, 0.1999136085, 0.1417908, 0.1094886, -0.39755525, -0.7956117, -0.3682282,
    -0.5639587, 1.777953, 1.54740039, 1.7361281725, 0.1853038, -0.6826187, -0.5197694158749999, 0.2952929,
    0.05212838, -0.1062409575, 1.036845724, 0.289159, 0.015679, 0.687914, 0.526234, 8.556583,
    7.357689, 9.676297, 0.818963, 0.492907, 195.786058, 21.243335, 176.319466, 24.708196,
    23.909894, 4.657076, 0.55994, 0.210136, 0.094294, 56.46905, 25.856586, 1.157161,
    0.10763, 0.071129, 0.069198, 0.010135, 0.034196, 0.028514, 0.157884, 0.073474,
    0.002289, 0.007218, 14.405839, 0.002206, 2.505536, 18.943196, 0.007713, 1.050629,
    0.286963, 2.362529, 0, 0, 0, 0, 0.524351, 198.322663,
    31.298732, 42.904293, 0.064361, 0.668598, 1.686581, 0.000359, 0.000734, 0.742179,
    2.713888, 0.219728, 0.903077, 0.006946, 0.025448, 0, 0, 0,
    0.194535, 1.63237, 0.014565, 556.699801, 39.905866, 33.287039, 0.636162, 2.081238,
    0.086331, 0.437128, 0.784602, 1.113405, 0.581637, 145.620714, 18.095998, 0.005908,
    0.794525, 0.995556, 0.365447, 0, 0, 0.356047, 0.327514, 0.306551,
    0.017637, 0.017395, 1.184205, 0.29256, 1.463547, 0, 0, 0,
    0, 0, 0, 0.208427, 1.314222, 0.23217, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    1.5, 0.300248, 1.393866, 0.807738, 0.001746, 1.036004, 0.019958, 0.010393,
    2.188743, 0.819955, 1.229127, 0.201128, 0.425241, 2.698235, 1.258712, 1.094786,
    0.724617, 0.06, 0.100366, 0.565511, 12.792757, 9.378151, 1.380732, 0.056357,
    0.967347, 0.382512, 0.107424, 0.192411, 0.05199, 0.284091, 0.382432, 0.04227,
    555.530169, 47.097324, 0.025265, 337.421589, 38.475878, 1.204186, 58.645937, 0.460332,
    139.999745, 1.647959, 0.028112, 0.2258, 0.505091, 14.831173, 0.000417, 0.005139,
    0.612727, 0.206609, 121.749335, 10.817392, 20.032162, 28.185924, 152.08629, 30.940561,
    0.861799, 0.553067, 0.035897, 8.932963, 1.147583, 0.261091, 0.20571, 346.701894,
    36.156993, 0.001531, 0.214041, 0.038749, 1.593962, 0.643259, 0.58979, 0.925701,
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0.035207, 0.205325, 0.045219, 0.814418, 0.052275,
    0.528623, 0.00383, 0.004549, 0, -0.5103227, 1.295975, 0.3079574, -0.3009739,
    0.1142772, 0.07468682, -0.08020354, -0.1673215, -0.4343152, 0, 0, 0,
    0.65, 0.68, 1.75, 0.5, 0.04, 0, -0.2810534, 0.5232611,
    5.808486, 0.7688366, 3.210128, 0.7914025, 0.12, 0.01211545, 1.7560855, 0.0245057798905,
    -0.555994351, 0.01355241, 0.60811925, 0.9749012, 0.7326258825, 0, 0, 0,
}};

/* EFFORT -------------------------------------------------------------- */
// Apply the inverse of the constrained quadratic form to any one motor row.
// First solve the acceleration block with loads held fixed. The final 12
// coordinates are then the remaining RHS, whose constrained inverse columns
// are already available after handling unilateral contact and friction.
static inline void response(double*x,const Equations*A,const Solution*z,const double*r){
    memcpy(x,r,NX*sizeof(double));
    DO(i,NX){
        double v=x[i];DO(j,(i<NV?i:NV))v-=A->A[i][j]*x[j];
        x[i]=v;
    }
    for(int i=NV-1;i>=0;i--){
        double v=x[i]/hi(A->A[i][i],1.e-14);
        for(int j=i+1;j<NV;j++)v-=A->A[j][i]*x[j];
        x[i]=v;
    }
    double f[12];memcpy(f,x+NV,sizeof(f));memset(x+NV,0,sizeof(f));
    DO(i,NX){double b=x[i];DO(j,12)b+=z->Y[i][j]*f[j];x[i]=b;}
}
typedef struct { double y[NX],d; } ActiveMotor;
// Cap prospective average or instantaneous effort. Also optionally impose
// the per-step target change limit in the planning problem before decoding.
static void efforts(const Equations*A,Solution*z,const Robot*g,const Percept*e,const Sole*f,const Dynamics*dyn,const Memory*h,const Params*par,int mode){
    const Motor*u=&g->motor;const Reading*d=&e->d;
    ActiveMotor active[10];int n=0;
    int reaches=(mode==80||mode==82||mode==84);
    int slew_only=mode==81, slew=mode>=81&&mode<=84;
    int max_i=mode==83||mode==84?NJ:15;
    for(int i=0;i<max_i;i++){
        if(n>=9)break;
        if(i==20||i==21||i==27||i==28)continue;
        double row[NX];wrench_row(row,dyn,f,i+6,g->mass);
        double kp=u->kp[i],kd=u->kd[i],lim=u->limit[i],q=d->q[7+i],v=d->v[6+i];
        double off=d->bias[i+6],clipA=.0000625*kp+kd*P(76,.0125);
        for(int p=0;p<=slew;p++){
            if(p&&!h->tick)continue;
            if(!p&&slew_only)continue;
            double cap=lim*(i<12?P(1,.966):i<15?P(2,.94):P(3,.95));
            double a=off;
            if(p){
                cap=.25*lim*P(72,1.7)*P(4,.94);
                a-=kp*(h->qcmd[i]-q)-(kp*P(75,.0075)+kd)*v;
                if(!reaches)row[i+6]+=clipA;
            }else if(reaches){
                row[i+6]+=clipA;
                a+=kp*P(75,.0075)*v;
            }
            DO(j,NX)a+=row[j]*z->x[j];
            double violation=a-sym(a,cap);
            if(fabs(violation)<.0001)continue;
            ActiveMotor*b=active+n;
            response(b->y,A,z,row);
            DO(k,n){
                const ActiveMotor*c=active+k;double v=0;
                DO(j,NX)v+=row[j]*c->y[j];
                v/=c->d;
                DO(j,NX)b->y[j]-=v*c->y[j];
            }
            double den=sq(.25*lim)/(p?P(5,3.4):P(6,11.));
            DO(j,NX)den+=b->y[j]*row[j];
            if(!(den>1.e-8))continue;
            b->d=den;n++;
            DO(j,NX){
                double scale=b->y[j]/den;
                z->x[j]-=violation*scale;
            }
        }
    }
    if(n){
        DO(k,n){
            const ActiveMotor*b=active+k;
            DO(j,NX){double a=b->y[j]/b->d;DO(i,12)z->Y[j][i]-=a*b->y[NV+i];}
        }
        stops(z,f,par);
    }
}

/* AIR ----------------------------------------------------------------- */
// A feet-off-the-floor preview makes it possible to build momentum while
// there is still room to extend the knees. Only relative heights appear.
typedef struct {double up,stage,weight,launch,desired,zmax,contact;} Hop;
static double airtime_gap(const Frame*r){
    double u[3],v[3];
    return lo(foot_floor(r->bodies+3,u,v),foot_floor(r->bodies+6,u,v));
}
static void preparation(Hop*t,const Percept*e,const Sole*f,const Params*par){
    const Frame*r=e->f;const Reading*d=&e->d;
    double vz=0.,floor=0.,apex=r->com[2],top=r->bodies->p[2];
    for(int j=1;j<=5;j++){
        double g=airtime_gap(r+j);
        floor=hi(floor,g);
        vz=hi(vz,r[j].cv[2]);
        top=hi(top,r[j].bodies->p[2]);
        apex=hi(apex,r[j].com[2]);
    }
    // Treat a deep squat, step down or one-leg kick separately from a jump.
    t->up=vz;t->zmax=top;
    double fast=ramp(vz,P(7,.74),P(7,.74)+.55);
    double high=ramp(top,P(8,.87),P(8,.87)+.092);
    t->weight=fast*hi(high,ramp(floor,.047,.136));
    if(t->weight<.001||d->com[2]<.38){t->weight=0;return;}
    double now=r->cv[2],next=r[2].cv[2];
    t->stage=ramp(now+P(9,.59)*next,P(10,.15),P(10,.15)+P(11,.66))*ramp(next+.20,.05,.9);
    double clearance=hi(0.,apex-P(12,.86));
    double vout=hi(vz,sqrt(2*G*clearance))*P(13,1.03);
    double time=clip(P(14,.155)-P(15,.076)*hi(0,now),.045,.19);
    double acc=sym((vout-d->cv[2])/time,P(16,18.));
    t->desired=G+hi(0,acc);
    t->contact=ramp(.026-lo(f[0].z,f[1].z),0,.019);
    t->launch=t->weight*t->stage*t->contact;
}
static void takeoff(Hop*t,Equations*A,const Percept*e,Sole*f,Step*st,const Params*par,int mode){
    if(t->launch<.0005)return;
    double a=t->launch;
    double row[NX]={0};row[NV+2]=row[NV+8]=1.;
    combine(A,row,NX,t->desired,a*P(17,3.7));
    prefer(A,2,t->desired-G,a*P(18,1.45));
    if(mode==91)return;
    DO(i,2){
        double contact=f[i].conf;
        f[i].press=hi(f[i].press,a*P(19,.92)*contact);
        st[i].swing*=1-a*contact;
        st[i].travel*=1-a*contact;
        combine(A,f[i].jac[2],NV,-f[i].bias[2]-27*f[i].v[2],a*contact*P(219,.95));
    }
}

/* ALIGN --------------------------------------------------------------- */
// Integrate a turn as a moving local task. Do not force a yaw error to be
// undone through both knees when the feet are planted in a different heading.
static void swivel(double R[9],double c,double s){
    D3(i){
        double x=R[i],y=R[3+i];
        R[i]=c*x-s*y;R[i+3]=s*x+c*y;
    }
}
static void align_task(Percept*e,const Params*par,int mode){
    Link*anchor=e->f->bodies;
    double ang=atan2(dot3(e->d.base.R+3,anchor->R),dot3(e->d.base.R,anchor->R));
    double t=P(229,.63)*sym(ang,P(230,.50));
    double c=cos(t),s=sin(t),dir=t*(mode==35?1.:P(231,.25)),cp=cos(dir),sp=sin(dir);
    DO(k,11){
        Frame*f=e->f+k;
        double p0[3],v0[3],p1[3],v1[3];
        copy3(p0,f->bodies->p);copy3(v0,f->bodies->v);
        yawrot(p1,cp,sp,p0);yawrot(v1,cp,sp,v0);
        DO(j,B){
            Link*l=f->bodies+j;
            minus(l->p,l->p,p0);yawrot(l->p,c,s,l->p);plus(l->p,l->p,p1);
            minus(l->v,l->v,v0);yawrot(l->v,c,s,l->v);plus(l->v,l->v,v1);
            if(j!=0 || mode==36)swivel(l->R,c,s);
            yawrot(l->w,c,s,l->w);
        }
        minus(f->com,f->com,p0);yawrot(f->com,c,s,f->com);plus(f->com,f->com,p1);
        minus(f->cv,f->cv,v0);yawrot(f->cv,c,s,f->cv);plus(f->cv,f->cv,v1);
        yawrot(f->moment,c,s,f->moment);
    }
}

/* URGENT -------------------------------------------------------------- */
// Change task priorities if the observed divergent velocity is much larger
// than the velocity implied by the command. Accommodate genuine fast turns
// and takeoff; only lower the gain again after several quieter readings.
static double concern(Memory*h,const Percept*e,const Params*par){
    const Reading*d=&e->d;const Frame*r=e->f;
    double v[2],tilt[3];
    orient_error(tilt,r->bodies->R,d->base.R);
    double speed=hypot2(r->cv);
    DO(j,2){
        double spin=(j?-1:1)*d->moment[1-j]/(d->mass*hi(.45,d->com[2]));
        v[j]=d->cv[j]-r->cv[j]+.78*(spin-spin2(r,j,d->mass));
    }
    double u=.57*hypot2(h->lean)+.43*hypot2(v);
    double lo0=P(220,.22)+P(221,.055)*lo(2.1,speed);
    double a=ramp(u+.36*hypot2(tilt),lo0,lo0+P(222,.45));
    double hgt=ramp(r->com[2],.44-.18*e->duck,.61-.18*e->duck)*(1.-.85*ramp(fabs(r->cv[2]),.88,1.58));
    h->compression+=((a>h->compression)?.78:P(223,.17))*(a-h->compression);
    return hgt*h->compression;
}
// Contain falling momentum now. In a support change do not keep driving a
// reference swing after the recovery swing is ready to put weight down.
static void urgent_step(Equations*A,const Percept*e,Sole*f,Step*s,Memory*h,const Params*par,int opt,double a){
    const Frame*r=e->f;const Reading*d=&e->d;
    if(opt&8){
        double tau=P(242,.21);
        DO(j,2){
            double c=sym(tau*h->lean[j],.27);
            double p=d->com[j]+c;
            double q[NX]={0};
            DO(i,2){
                int k=NV+6*i;
                q[k+2]=f[i].p[j]-p;q[k+3+(j?0:1)]=j?1.:-1.;
            }
            combine(A,q,NX,0.,P(243,3.75)*a);
        }
        double z=hi(.5,lo(.78,r->bodies->p[2]))-d->base.p[2];
        double up=clip(G+138*z-15*d->cv[2],3.,17.);
        double q[NX]={0};q[NV+2]=q[NV+8]=1.;
        combine(A,q,NX,up,P(244,.51)*a);
    }
    if(!(opt&16)||!h->catch_leg)return;
    int k=h->catch_leg-1;
    double time=DT*(h->age-.5);
    double duration=P(154,.178)-.052*ramp(h->lift0,.002,.084);
    int drop=opt>>6;
    double landing=ramp(time/duration,drop?P(224,.55):.55,drop?P(225,1.):1.);
    DO(i,2){
        double keep=a*(i==k?landing:1.-(drop?P(226,.65):.65)*landing);
        double touch=f[i].conf*keep;
        if(!(drop&1)){
            f[i].press=hi(f[i].press,touch);
            s[i].swing*=1-touch;s[i].travel*=1-keep;
        }
        if(!(drop&2)&&i==k&&landing>.001){
            double floor=lo(.14,hi(.0,f[i].z));
            double acc=sym(-P(251,576.)*floor-P(252,38.)*(f[i].v[2]+(drop?P(228,.11):.11)),32.);
            combine(A,f[i].jac[2],NV,acc-f[i].bias[2],P(245,2.7)*keep*(1.-.7*f[i].conf));
        }
        if(!(drop&4))DO(j,2){
            double flat=j?-d->foot[i].R[2]:d->foot[i].R[5];
            combine(A,f[i].jac[3+j],NV,P(242,246)*flat-P(243,20)*f[i].w[j]-f[i].bias[3+j],P(253,.005)*keep);
        }
    }
}
static inline double timed_landing(Memory*h,const Percept*e,const Params*par,int mode){
    double a=concern(h,e,par);
    if(mode>=182){
        double k=ramp(h->fast,P(240,.12),P(241,.73));
        a*=1.-P(244,.92)*k;
    }
    return a;
}

/* TRACKLINKS ---------------------------------------------------------- */
// The scoring task is defined on moving links. Several joint errors can add
// or cancel along a chain. Allocate corrections together in the existing
// instantaneous balance solve using the kinematics of the public model.
// Applies to accelerations only. No trajectory rollout or model fitting here.
static inline void link_rows(Equations*A,const Robot*g,const Body*body,int id,const double*acc,const double*alpha,double weight,double spin,double base,double yaw){
    const double*point=body->a[id].p;
    int col[18],n=0;
    double jv[18][3],jw[18][3];
    for(int i=id;i>1;i=g->part[i].parent){
        const double*ax=body->axis[i-1];
        double r[3];
        minus(r,point,body->a[i].p);cross(jv[n],ax,r);copy3(jw[n],ax);
        col[n++]=i+4;
    }
    for(int j=2;j>=0;j--){
        col[n]=j+3;double gain=j==2?yaw:base;
        D3(k)jw[n][k]=j==k?gain:0.;
        cross(jv[n],jw[n],point);n++;
    }
    for(int j=2;j>=0;j--){
        col[n]=j;D3(k){jw[n][k]=0.;jv[n][k]=j==k?base:0.;}n++;
    }
    DO(i,n){
        double t[3],u[3];scale3(t,jv[i],weight);scale3(u,jw[i],spin);
        int j=col[i];A->b[j]+=dot3(t,acc)+dot3(u,alpha);
        // Columns run from the distal joint back to the unactuated root.
        for(int k=i;k<n;k++)A->A[j][col[k]]+=dot3(t,jv[k])+dot3(u,jw[k]);
    }
}
static void shape_links(Equations*A,const Robot*g,const Percept*e,const Memory*h,const Params*par){
    const Body*b=&e->body;const Reading*d=&e->d;
    const Frame*r=e->f;const Link*ref=r->bodies;
    double upright=ramp(ref->R[8],P(1,.57),P(1,.57)+.23);
    double near=ramp(ref->p[2],P(2,.425),P(2,.425)+.168);
    double event=1.-P(3,.80)*clip(h->react,0,1);
    double run=1.+par->a[4]*h->fast;
    double gain=upright*near*event*run;
    if(gain<=.001)return;
    double y=atan2(dot3(d->base.R+3,ref->R),dot3(d->base.R,ref->R));
    double yaw=sym(y*P(5,.82),P(6,.55)),c=cos(yaw),s=sin(yaw);
    double delta[3],bias[3],error[3];
    orient_error(error,ref->R,d->base.R);
    double danger=ramp(hypot2(error),P(7,.15),P(7,.15)+P(8,.29));
    gain*=1.-P(9,.72)*danger;
    // Target velocity gains use rad/s and m/s in the same level frame.
    double kv=P(10,18.),kp=P(11,166.),ka=P(12,.78);
    double kw=P(13,21.),kr=P(14,240.),kf=P(15,.73);
    double base=P(16,.39),yawbase=P(17,.11);
    for(int link=1;link<B;link++){
        int group=link==7?3:link<7?(link-1)%3:4+(link-8)%3;
        double wp=gain*par->a[18+group],wr=gain*par->a[25+group];
        if(wp<=0.&&wr<=0.)continue;
        int id=links[link];
        const Link*actual=b->a+id,*u=ref+link,*v=r[1].bodies+link,*p=r[2].bodies+link;
        double R[9];memcpy(R,u->R,72);swivel(R,c,s);
        double ep[3],ev[3],ea[3],er[3],ew[3],ef[3],acc[3],alpha[3];
        minus(delta,u->p,ref->p);yawrot(ep,c,s,delta);minus(ep,ep,actual->p);
        ep[2]+=P(32,.85)*(ref->p[2]-d->base.p[2]);
        yawrot(ev,c,s,u->v);minus(ev,ev,actual->v);minus(ev,ev,d->base.v);
        orient_error(er,R,actual->R);yawrot(ew,c,s,u->w);minus(ew,ew,actual->w);
        double mix=P(33,.47);
        D3(j){
            delta[j]=(1.-mix)*(p->v[j]-u->v[j])/.12+mix*(v->v[j]-u->v[j])/.02;
            bias[j]=(1.-mix)*(p->w[j]-u->w[j])/.12+mix*(v->w[j]-u->w[j])/.02;
        }
        yawrot(ea,c,s,delta);yawrot(ef,c,s,bias);
        D3(j){
            acc[j]=kp*sym(ep[j],.24)+kv*sym(ev[j],2.)+ka*sym(ea[j],42.)-b->acc[id][j];
            alpha[j]=kr*sym(er[j],.61)+kw*sym(ew[j],7.)+kf*sym(ef[j],166.)-b->alpha[id][j];
        }
        double relax=1./(1.+P(34,.21)*norm2(ev)+P(35,.023)*norm2(ew));
        link_rows(A,g,b,id,acc,alpha,wp*relax,wr*relax,base,yawbase);
    }
}

/* TOUCH --------------------------------------------------------------- */
static void touchdown(Equations*A,const Percept*e,Sole*f,Step*t,const Params*par){
    const Frame*r=e->f;const Reading*d=&e->d;
    double incoming=ramp(-d->cv[2],P(77,.24),P(77,.24)+P(78,1.18))*ramp(-r->cv[2]+P(210,.16),.0,.8);
    double down=incoming*ramp(hi(r->bodies->p[2],d->base.p[2]),P(79,.815),P(79,.815)+.155);
    if(down<=.0001)return;
    DO(i,2){
        double w=down*ramp(P(99,.27)-f[i].z,.0,P(99,.27)-.025);
        double goal=clip(-P(100,250.)*f[i].z-P(109,24.)*(f[i].v[2]-d->cv[2]+P(110,.24)),-35.,26.);
        combine(A,f[i].jac[2],NV,goal-f[i].bias[2],P(111,.48)*w*(1.-f[i].conf));
        f[i].press=hi(f[i].press,f[i].conf*w);t[i].travel*=1.-w;
    }
}

/* BALANCE ------------------------------------------------------------- */
static void whole(const Robot*g,const Percept*e,const Observation*obs,const Params*par,int mode,double*out,double*info,Memory*h,const Params*links_trial){
    const Motor*u=&g->motor;
    const Reading*d=&e->d;
    const Frame*r=e->f;
    Dynamics dyn;inertias(g,&e->body,&dyn);
    Sole feet[2]={0};
    Step step[2]={0};
    DO(s,2){
        footprint(feet+s,g,e,s,par);
        if(mode>=6){
            swing_plan(step+s,e,s,par,mode);
            feet[s].press*=1-P(97,.98)*step[s].swing;
        }
    }
    Equations mat={0};Solution z;double desired[NJ];
    Hop hop={0};
    preparation(&hop,e,feet,par);
    Preview w={0};
    pressure_path(&w,e,par);
    aim_tasks(&w,step,e,par,mode);

    Forecast y={0};
    predict(&y,e,feet,par);
    forecast(&mat,&y,step,e,feet,par,mode);
    steer(&mat,e,&y,feet,step,h,par,60);
    intercept(&mat,e,&y,feet,step,h,par,mode);
    if(hop.launch>.0005)takeoff(&hop,&mat,e,feet,step,par,mode);
    if(h->react>.001)urgent_step(&mat,e,feet,step,h,par,528,h->react);
    touchdown(&mat,e,feet,step,par);

    physical(&mat,&dyn,feet,d,par);
    balance_tasks(&mat,&dyn,feet,e,par);
    pose_tasks(&mat,e,g,par,desired,mode);
    shape_links(&mat,g,e,h,links_trial);
    DO(s,2){
        foot_tasks(&mat,e,feet+s,s,par,step+s,mode);
        if(mode>=6)protect_swing(&mat,e,feet+s,step+s,s,par,mode);
    }
    motor_cost(&mat,g,e,feet,&dyn,par,h);
    resolve(&mat,&z);
    stops(&z,feet,par);
    efforts(&mat,&z,g,e,feet,&dyn,h,par,84);
    double*x=z.x;
    DO(i,NJ){
        double row[NX];wrench_row(row,&dyn,feet,6+i,g->mass);
        double tau=d->bias[i+6];DO(j,NX)tau+=row[j]*x[j];
        double y=servo(u,d,i,tau,x[i+6],par);
        if(i>=15){
            double nominal=r[1].q[i+7]+u->kd[i]/u->kp[i]*r[1].v[i+6]+d->bias[i+6]/u->kp[i];
            double a=(i==20||i==21||i==27||i==28)?P(74,.85):P(73,.25);
            y=(1-a)*y+a*nominal;
        }
        if(h->tick)y=h->qcmd[i]+u->scale[i]*sym((y-h->qcmd[i])/u->scale[i],P(72,1.7));
        if(mode>=6 && h->tick && (i==20||i==21||i==27||i==28))
            y=h->qcmd[i]+P(98,.34)*sym(y-h->qcmd[i],.11);
        if(mode>=29 && (i==20||i==21||i==27||i==28)){
            double p=0,vv=0;
            DO(k,5){p+=.2*e->shortQ[k+1][i];vv+=.2*e->shortV[k+1][i];}
            const Part*z=g->part+i+2;
            double m=.5*(z->range[1]+z->range[0]),rad=.415*(z->range[1]-z->range[0]);
            double goal=clip(p+P(211,.042)*vv,m-rad,m+rad)+P(214,.7)*d->bias[6+i]/u->kp[i];
            double old=h->tick?h->qcmd[i]:u->neutral[i];
            double a=h->tick?P(212,.15):P(213,.15);
            y=old+a*sym(goal-old,h->tick?.24:1.);
        }
        out[i]=y;
    }
    D3(j)h->last_force[j]=sym(x[NV+j]+x[NV+6+j],32);
    low_mode(g,e,&dyn,h,par,mode,out);
    guard_output(out,e,g,par);
    double now=fold_shape(r,&kneel_gains);
    if(h->fold_time>0||(h->tick==0&&now>.70&&fold_shape(r+3,&kneel_gains)>.70))
        fold_program(g,e,h,&kneel_gains,out);
    DO(i,2){info[i]=feet[i].z;info[2+i]=feet[i].press;info[4+i]=x[NV+6*i+2];}
    copy3(info+6,h->last_force);copy3(info+9,x);copy3(info+12,x+3);
    copy3(info+15,d->com);copy3(info+18,r->com);copy3(info+21,d->cv);copy3(info+24,r->cv);
    info[27]=e->q[2];info[28]=e->rq[0][2];copy3(info+29,e->v);
}

/* FAST168 ------------------------------------------------------------- */
static const Params fast168={{
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.023836, 0.704104, 0.534085, 14.581502,
    3.733831, 19.0, 1.449525, 0.1814789, 95.73969, 19.41968, 408.1952, 33.950265856,
    15.1527, 10.54636, 0.7380818, 0.11471407449999999, 0.09132999250000001, 65.0, 27.842370392, 1.4,
    0.0792345796, 0.08944983327342002, 0.058224093000000005, 0.02399633, 0.07936304174148248, 0.0581231, 0.067, 0.0545537121,
    0.0018683045393999998, 0.008491867, 13.94085, 0.001896702, 1.46030272, 16.34482, 0.003206083, 1.094488385,
    0.4258058, 3.654825135, 0.0, 0.0, 0.0, 0.0, 0.818425611, 117.756771,
    13.227172, 48.0, 0.187240448, 1.635043, 3.21454898205, 0.000558982784, 0.0005617022523949999, 0.96,
    3.4848707233, 0.1810743, 0.49242938049999996, 0.0040050127324999995, 0.0327415, 0.0, 0.0, 0.0,
    0.19022056418549999, 2.4, 0.01246599, 365.8607, 44.89617, 53.0, 0.09961458, 2.291339,
    0.09293981, 0.3586802, 0.6796682, 1.1120835599999999, 0.1439079, 244.68670408, 18.90335687, 0.007898037,
    0.638621, 0.9861962, 0.330264418, 0.0, 0.0, 0.35, 0.431203, 0.254714621895,
    0.017305607225000002, 0.02343157, 0.667308885, 0.238831695, 2.733236, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.3763376365, 2.5715105, 1.7702556975, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    1.5, 0.14826791524, 1.3122321545609723, 1.259626, 0.004109775, 0.5628825, 0.08070657815, 0.008824355,
    1.71362885, 1.049921, 0.486747135875, 0.1043086, 0.25, 2.847439, 1.41642, 0.341089176,
    0.59996975, 0.1141331, 0.4543617, 0.49369915, 10.08164, 10.0, 1.00176, 0.164320496,
    0.2757277, 0.179918831, 0.1578181, 0.09900481, 0.048821952012, 0.2563651, 0.34386679, 0.07609623,
    714.6484310000001, 44.115230000000004, 0.02256801, 180.0, 36.99723, 0.25952955, 42.39419, 0.85,
    157.64490800000002, 0.372292227, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.069129, 0.183702, 0.021895, 0.137878, 0.357877505,
    0.953685203, 0.003045205, 0.003100644, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.46529, 0.543685, 0.923708,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
}};

/* TRANSITIONS --------------------------------------------------------- */
// Smoothly schedule the same physical terms over speed. Running usually has
// shorter stance phases, a larger flight impulse and higher yaw uncertainty.
static void schedule(Params*dst,const Params*par,Percept*e,Memory*h,int mode){
    *dst=*par;
    double speed=0,mean=0,weights=0;
    DO(j,5){
        double x=hypot2(e->f[j].cv);
        double w=1./(1+.32*j);
        mean+=w*x;weights+=w;speed=hi(speed,x);
    }
    double peak=P(232,.36);
    double v=(1.-peak)*mean/weights+peak*speed;
    double r=ramp(v,P(233,.9),P(234,1.60));
    r=r*r*(3-2*r);
    double f=h->fast;
    f+=(!h->tick?1.:r>f?P(235,.27):P(236,.08))*(r-f);
    h->fast=f;
    double mix=clip(P(237,1.)*f,0,1);
    if(mix>.0005){
        const Params*end=&fast168;
        for(int j=20;j<=218;j++){
            if(j>=170&&j<=210)continue;
            if(end->a[j]!=0.&&par->a[j]!=0.)dst->a[j]+=mix*(end->a[j]-par->a[j]);
        }
        dst->a[229]=mix*P(229,end->a[229]);
        dst->a[230]=P(230,end->a[230]);
        dst->a[231]=P(231,end->a[231]);
        align_task(e,dst,mode);
    }
}

/* CROUCH -------------------------------------------------------------- */
// The same pelvis height occurs in two very different poses: the legs may
// be folded into a squat, or a knee may actually be supplying support.
// Decide from reference geometry. The actual floor, contacts and base height
// are not actor inputs.
static double squat_amount(const Frame*r,const Params*par){
    Ground z={0};Params p={0};posture(&z,r,&p);
    double k=lo(z.kneeHeight[0],z.kneeHeight[1]);
    double support=ramp(k,P(118,.032),P(118,.032)+P(119,.108));
    double x=ramp(P(120,.612)-z.low,0,P(121,.15));
    double up=ramp(r->bodies->R[8],.46,.76);
    return support*x*up;
}
// Shorten the flexion envelope by re-distributing part of the knee angle to
// hip and ankle. Recompute the reference body and centroidal motion with the
// same lowest sole height. No simulator calls, no access to absolute position.
static void adjust_squat(Percept*e,const Robot*g,const Params*par,int k,double weight,int flags){
    Frame*r=e->f+k;
    double*q=e->rq[k],*v=e->rv[k];
    if(weight<.002)return;
    double x[3],y[3],floor0=lo(foot_floor(r->bodies+3,x,y),foot_floor(r->bodies+6,x,y));
    Link base=r->bodies[0];
    double l=0,amp=weight*P(122,.37),side=P(123,.5);
    DO(s,2){
        int j=7+s*6;
        double change=amp*ramp(q[j+3],.72,1.88);
        if(flags&4){
            double d=change*side;
            q[j]+=d;
            q[j+3]-=change;
            q[j+4]+=change-d;
            l+=.5*change;
        }
    }
    if(flags&8){
        double pitch=-asin(sym(base.R[6],1.));
        double w=weight*P(124,.37)*sym(pitch-P(125,.09),.66);
        double axis[3]={0,-w,0},D[9];
        exp3(D,axis);mult(base.R,r->bodies->R,D);
        DO(s,2)q[7+6*s]+=w;
        q[21]-=weight*P(126,.26)*sym(q[21],.56);
    }
    if(!(flags&8)&&l==0)return;
    Body temp;
    link_features(r,g,&temp,&base,q,v);
    double floor1=lo(foot_floor(r->bodies+3,x,y),foot_floor(r->bodies+6,x,y));
    double lift=clip(floor0-floor1,-.08,.145);
    double delta[3]={0,0,lift},zero[3]={0};
    offset_frame(r,delta,zero);
    q[2]+=lift;
}
static double squat_program(Params*z,Percept*e,Memory*h,const Robot*g,const Params*par,int flags){
    *z=*par;
    double w=squat_amount(e->f,par);
    if(flags&1){
        double a=clip(P(127,1.)*w,0.,1.);
        z->a[199]=(1.-a)*P(199,.98)+a*1.e-7;
    }
    if(flags&12){
        for(int i=0;i<11;i++)
            adjust_squat(e,g,par,i,i?squat_amount(e->f+i,par):w,flags);
    }
    if(flags&2)e->duck=w;
    return w;
}

/* FRONTLINE ----------------------------------------------------------- */
// Kinematic precursors of failed support. Use the level frame and nominal
// robot only. These are summary statistics, independent of catalogue data.
static void risk_readout(const Percept*e,const Memory*h,double*x){
    const Reading*d=&e->d;
    const Frame*r=e->f;const Link*b=r->bodies;
    double tilt[3],spin[3],dv[3],com[3],pos[3],pre[2],longer[2];
    orient_error(tilt,b->R,d->base.R);minus(spin,b->w,d->base.w);
    minus(dv,d->cv,r->cv);minus(pos,d->com,r->com);minus(com,d->base.v,b->v);
    DO(j,2){pre[j]=tilt[j]+.092*spin[j];longer[j]=dv[j]+3.6*pos[j];}
    double loaded=0,slip=0,contact=0,spread=0;
    double p0[2][3],v0[2][3],height[2];
    DO(s,2){
        height[s]=foot_floor(d->foot+s,p0[s],v0[s]);
        double weight=1.-ramp(height[s],.003,.032);
        loaded+=weight;slip+=weight*hypot2(v0[s]);contact+=e->confidence[s];
    }
    double carrier[2],gap[2],balance[2],elbow[2];
    double inv=sqrt(hi(.48,d->com[2])/G);
    double weight=ramp(height[1]-height[0],-.033,.033);
    DO(j,2){
        carrier[j]=d->cv[j]+(j?-1:1)*d->moment[1-j]/(d->mass*hi(.41,d->com[2]));
        gap[j]=d->com[j]-weight*p0[0][j]-(1.-weight)*p0[1][j];
        balance[j]=gap[j]+inv*carrier[j];
        elbow[j]=dv[j]+(j?-1:1)*(d->moment[1-j]-r->moment[1-j])/(d->mass*hi(.41,d->com[2]));
        spread+=sq(p0[0][j]-p0[1][j]);
    }
    double kd=0,angle=0,ank=0,knee=0;
    DO(i,12){
        double delta=d->q[7+i]-r->q[7+i];
        kd+=sq(delta);angle=hi(angle,fabs(delta));
        if(i%6>=4)ank+=sq(delta);
        if(i%6==3)knee+=delta;
    }
    x[0]=hypot2(tilt);x[1]=hypot2(spin);x[2]=hypot2(pre);x[3]=fabs(tilt[2]);
    x[4]=hypot2(h->lean);x[5]=hypot2(longer);x[6]=hypot2(dv);x[7]=hypot2(pos);
    x[8]=hypot2(com);x[9]=hypot2(elbow);x[10]=hypot2(balance);x[11]=hypot2(gap);
    x[12]=height[0]+height[1];x[13]=loaded;x[14]=slip/hi(.3,loaded);x[15]=contact;
    x[16]=pos[2];x[17]=dv[2];x[18]=pos[2]+.1*dv[2];x[19]=b->p[2]-d->base.p[2];
    x[20]=sqrt(kd);x[21]=angle;x[22]=sqrt(ank);x[23]=.5*knee;
    x[24]=hypot2(r->cv);x[25]=r->cv[2];x[26]=hypot2(b->w);x[27]=b->p[2];
    x[28]=sqrt(spread);x[29]=b->R[8];x[30]=d->base.R[8]-b->R[8];
    x[31]=b->w[2];x[32]=h->compression;x[33]=h->catch_leg>0?h->age:-1;
    x[34]=hypot2(h->odomError);x[35]=1.;
}

/* CUE99 --------------------------------------------------------------- */
static const Params cue99={{
    -0.14016084372997284, 1.5601439476013184, 0.1839931309223175, -0.06987908482551575, 0.290086954832077, 0.8928954601287842, -0.044805578887462616, -0.07199349254369736,
    0.22665832936763763, -0.26048576831817627, -0.28020840883255005, -0.030028298497200012, -0.038625139743089676, -0.12559154629707336, 0.023934192955493927, 0.05435556545853615,
    -0.546592116355896, 0.003304331097751856, 0.55483478307724, -0.09301619976758957, -0.03781513497233391, -0.003212921554222703, 0.07393019646406174, 0.2036626935005188,
    0.039722222834825516, 0.11443078517913818,
}};

/* RESCUE -------------------------------------------------------------- */
// Compact warning estimate fitted to onset times from earlier rollouts.
// The new reading and two older readings prevent single-tick spikes.
static double warning(const Percept*e,Memory*h){
    double x[36];risk_readout(e,h,x);
    const int indices[]={0,2,4,5,9,10,11,14,16,18,19,21,24,25,26,31,28,23,30,20,1,8,3,22,15,27};
    double a=0;
    x[19]=fabs(x[19]);x[25]=fabs(x[25]);x[31]=fabs(x[31]);x[30]=fabs(x[30]);
    DO(i,26)a+=cue99.a[i]*x[indices[i]];
    double*record=h->aux+90;
    if(!h->aux[97]){DO(i,7)record[i]=a;h->aux[97]=1.;}
    record[h->tick%7]=a;
    return .52*a+.30*record[(h->tick+4)%7]+.18*record[(h->tick+1)%7];
}
// During normal travel, leave the nominal solution undisturbed. A large
// departure from commanded tilt and centroidal motion calls for an earlier
// corrective step. The trigger uses angular *error* so a deliberate spin,
// lunge or bend by itself should not cause the robot to fight the command.
static double lost_support(const Percept*e,Memory*h,const Params*par){
    const Frame*r=e->f;
    const Reading*d=&e->d;
    const Link*b=r->bodies;
    double rel[3],swing[2],angle[2],p[2],vel[2];
    orient_error(rel,b->R,d->base.R);
    DO(j,2){
        swing[j]=sym(b->w[j]-d->base.w[j],3.8);
        angle[j]=rel[j]+P(1,.086)*swing[j];
        p[j]=d->com[j]-r->com[j];
        vel[j]=d->cv[j]-r->cv[j]+P(2,2.57)*p[j];
    }
    double risk=P(3,.76)*hypot2(h->lean)+P(4,.36)*hypot2(vel)+P(5,1.54)*hypot2(angle);
    double normal=P(6,.431)+P(7,.18)*lo(2.,hypot2(r->cv))+P(8,.21)*fabs(r->cv[2]);
    double w=ramp(risk,normal,normal+P(9,.39));
    if(par->a[14]>0.){
        double u=warning(e,h);
        double fresh=ramp(u,par->a[14],par->a[14]+P(15,.26));
        w=clip(P(16,1.)*fresh,0.,1.);
    }
    double tall=ramp(b->p[2],P(10,.47),P(10,.47)+P(11,.182));
    double demand=w*tall;
    double z=h->aux[66];
    z+=(!h->tick?1.:demand>z?P(12,.68):P(13,.14))*(demand-z);
    h->aux[66]=z;
    return z;
}
// A compact set of dimensionless multipliers. Preserve the speed-dependent
// baseline, including unconfigured values, whenever the cue goes away.
static void rescue_gains(Params*dst,const Percept*e,Memory*h,const Params*par){
    double w=lost_support(e,h,par);
    if(w<.002)return;
    static const unsigned char idx[]={
        24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,43,44,45,46,48,49,50,51,52,55,56,57,
        62,63,64,65,66,67,68,69,70,72,82,87,88,89,96,97,128,129,143,144,145,146,147,148,149,150,151,152,
        153,154,155,156,157,158,159,160,161,162,163,164,165,166,167,168,169,201,203,204};
    DO(i,sizeof(idx)){
        int j=idx[i];
        if(par->a[j]!=0.)dst->a[j]*=1.+w*(par->a[j]-1.);
    }
    dst->a[244]=.92+w*(P(244,.92)-.92);
    dst->a[223]=.17+w*(P(223,.17)-.17);
    dst->a[224]=.55+w*(P(224,.55)-.55);
    dst->a[225]=1.+w*(P(225,1.)-1.);
    dst->a[226]=.65+w*(P(226,.65)-.65);
}

/* CORRECTION28 -------------------------------------------------------- */
static const Params correction28 = {{
    [1] = 0.1085572, [2] = 1.6810175, [3] = 1.1787767, [4] = 0.57761374,
    [5] = 0.78603381, [6] = 0.90558669, [7] = 0.27621797, [8] = 0.32719366,
    [9] = 0.22001525, [10] = 0.39325905, [12] = 0.53638023, [13] = 0.25640022,
    [14] = 0.693, [15] = 0.25, [16] = 1.0, [24] = 1.2684322,
    [25] = 0.99569302, [26] = 0.49678134, [27] = 0.91881786, [35] = 0.51990729,
    [36] = 2.1111622, [37] = 1.8589007, [38] = 1.3688722, [39] = 0.82160851,
    [40] = 1.506658, [50] = 0.68075664, [51] = 1.6720174, [55] = 1.117557,
    [57] = 0.37861399, [63] = 1.2292173, [64] = 1.2225125, [66] = 0.52308657,
    [67] = 0.89917132, [68] = 1.9095141, [82] = 0.86470639, [88] = 0.72219966,
    [143] = 0.92931591, [145] = 1.1200911, [146] = 0.38854693, [147] = 1.5614467,
    [149] = 0.94438143, [151] = 1.1193109, [152] = 0.95691464, [154] = 1.2090057,
    [155] = 0.88743038, [156] = 0.69511386, [157] = 0.90223603, [158] = 1.082021,
    [160] = 0.86279553, [161] = 1.2036312, [162] = 1.185844, [163] = 0.96682731,
    [164] = 1.5029702, [165] = 2.4659519, [166] = 1.4665797, [167] = 1.2192834,
    [168] = 0.72854032, [169] = 0.55977874, [224] = 0.68041497, [225] = 1.0242875,
    [244] = 0.65438585,
}};

/* SEAT ---------------------------------------------------------------- */
// A transient, symmetric, double-knee support. Early motor targets absorb
// the very large rebound. At rest each knee and toe should bear part of
// the load. The angles include a static motor offset due to gravity.
static inline double seat_interpolate(double now,double end,double first,double middle,double late){
    double t=ramp(now,end*.16,end);
    double v=ramp(now,end,end*2.55);
    return first+(middle-first)*t+(late-middle)*v;
}
static void seat(const Motor*u,const Observation*o,const Memory*h,const Params*par,int age,double*out){
    double t=age*DT,T=P(1,.108);
    double coast=ramp(t,T*.48,T*2.33);
    double phi=asin(sym(o->gravity[0],.997)), roll=atan2(-o->gravity[1],-o->gravity[2]);
    double gy=sym(o->omega[1],5.0),gx=sym(o->omega[0],4.0);
    double tilt=sym(phi-P(2,.04),.77);
    double pitch=sym(tilt+P(3,.091)*gy,.67);
    double side=sym(roll+P(4,.097)*gx,.56);
    double hf=seat_interpolate(t,T,P(5,-.26),P(6,-.47),P(7,-.36));
    double kn=seat_interpolate(t,T,P(8,2.19),P(9,2.28),P(10,2.18));
    double an=seat_interpolate(t,T,P(11,-.24),P(12,-.40),P(13,-.46));
    double tr=seat_interpolate(t,T,P(14,.16),P(15,-.20),P(16,-.09));
    double arm=seat_interpolate(t,T,P(17,.48),P(18,-.31),P(19,.01));
    double fb=P(20,.29)+coast*(1.-P(20,.29));
    double H=hf+fb*(P(21,.47)*pitch+P(22,.03)*gy);
    double K=kn+fb*(P(23,.31)*pitch+P(24,.015)*gy);
    double A=an+fb*P(25,.27)*pitch;
    double target[NJ]={0};
    DO(s,2){
        int j=6*s,sign=s?-1:1;
        target[j]=H+P(26,.10)*side*sign;
        target[j+1]=sign*P(27,.15)+P(28,-.24)*side;
        target[j+2]=sign*P(29,.04);
        target[j+3]=K+P(30,.06)*side*sign;
        target[j+4]=A;
        target[j+5]=sign*P(31,-.04)+P(32,.26)*side;
    }
    const Goal*r=o->goal;
    target[12]=r->pos[12]*P(33,.81);
    target[13]=P(34,-.45)*side+P(35,.45)*r->pos[13];
    target[14]=tr+P(36,-.26)*tilt+P(37,.035)*gy+P(38,.4)*r->pos[14];
    DO(k,14){
        int j=15+k;
        target[j]=r->pos[j]+P(39,.038)*sym(r->vel[j],5.);
        if(k%7==0)target[j]+=arm+P(40,-.22)*pitch;
        if(k%7==3)target[j]+=P(41,.09)+(1-coast)*P(42,.15);
        if(k%7>=5)target[j]=.53*r->pos[j];
    }
    DO(i,NJ){
        int hw=i%6;
        double q=o->q[i]+u->neutral[i],v=o->v[i];
        int arm=i>=15;
        double a=arm?P(43,.98):i>=12?P(44,1.64):hw==0?P(45,1.44):hw==3?P(46,1.38):P(47,1.06);
        double kd=arm?P(48,.002):i>=12?P(49,.027):P(50,.012);
        double limit=u->scale[i];
        double aim=q+sym(a*(target[i]-q)-kd*v,P(51,3.92)*limit);
        double slew=arm?P(52,1.10):P(53,1.90);
        if(arm&&(i==20||i==21||i==27||i==28))slew=.14;
        double last=h->tick?h->qcmd[i]:u->neutral[i];
        if(h->tick||arm)aim=last+sym(aim-last,slew*limit);
        out[i]=aim;
    }
}

/* SEAT2 --------------------------------------------------------------- */
static const Params seat2 = {{
    [1] = 0.112094, [2] = -0.001191485, [3] = 0.0183376, [4] = 0.08792747,
    [5] = 0.8428272, [6] = -0.6868099, [7] = -0.5406492, [8] = 2.98643,
    [9] = 2.239867, [10] = 2.244769, [11] = -0.9904148, [12] = 0.250109,
    [13] = -0.4657687, [14] = -0.5641624, [15] = 0.1539746, [16] = 0.0178243,
    [17] = 0.3492697, [18] = 0.006872356, [19] = -0.1685974, [20] = 0.1203339,
    [21] = 1.845856, [22] = -0.0347493, [23] = 0.2579985, [24] = -0.008743098,
    [25] = 0.2329906, [26] = 0.005302762, [27] = 0.2613324, [28] = -0.3329947,
    [29] = 0.012076835000000001, [30] = 0.2818668, [31] = -0.05838592, [32] = 0.5441951,
    [33] = 0.73925245, [34] = -0.3122872, [35] = 0.5401466, [36] = -0.08558334,
    [37] = 0.07972964, [38] = 0.8464318, [39] = 0.0328548825, [40] = -0.1388131,
    [41] = 0.03266134, [42] = 0.1792037, [43] = 0.7163738, [44] = 1.8659016687999999,
    [45] = 2.265954, [46] = 0.9853697, [47] = 0.57, [48] = 0.008113754,
    [49] = 0.022553064999999997, [50] = 0.01374658, [51] = 2.914711, [52] = 1.695539,
    [53] = 1.574161,
}};

/* TUCK90 -------------------------------------------------------------- */
static const Params tuck90={{
    0, 0, 0, 0, 0, 0, 0, 0.4016419,
    0.95, 1.55, 0.6565329, 1.7, 0.8551169, 0.7721428, 0.049, 0.1047051,
    3.292931, 2.756868, 3.079738, 0.2971403, 0.018726, 0.538772, 0.364047, 16.12631,
    13.059562537, 14.096783, 0.745816263, 0.7504213, 229.629, 40.11904, 115.539188, 17.7921325,
    45.062703165, 3.5088166186, 0.314801263, 0.1087442, 0.21514203867, 87.706918486, 17.0, 1.2936458784,
    0.13126229761, 0.07496062, 0.0627301297, 0.006475128, 0.0854986036, 0.020682211591999997, 0.0873233856, 0.07696701,
    0.00166607025, 0.00778207499, 15.7138, 0.002422011, 2.5691078199999997, 12.4697929866, 0.007885478000000001, 1.1393909999999998,
    0.31066499999999997, 4.35385793885, 0, 0, 0, 0, 0.5210606832, 148.729922,
    33.21304, 42.89895, 0.09356474275, 0.43731699999999996, 2.0096487668000003, 0.00049247631975, 0.0008784999999999999, 0.67602568186,
    3.14856, 0.16074348935, 0.903077, 0.0091356449835, 0.025876749961, 0.2190916, 1.05047, 0.79772,
    0.1734635, 1.2482941151, 0.018665, 473.19204339, 32.7296310375, 35.4348492596, 0.6448876, 2.09475503,
    0.0839792665, 0.4573559, 0.669202485, 1.0891419999999998, 0.42703252043, 118.8822, 21.5814936, 0.006071,
    0.8272188, 0.9999, 0.365447, 0.5836033, 241.578268, 0.4615204, 0.28123741900000004, 0.5041647499999999,
    0.018922, 0.0211674956, 0.868407264, 0.345893, 1.7, 32.57736, 0.280944783, 0.5043496,
    0, 0, 0, 0.24201418011, 0.395517, 0.2313695, -0.03649655, 0.02950193,
    0.711, 0.1092014, 0.1880551, 0.6097686, 0.08481223, 0.2117466, -0.05499771, 3.26,
    1.4353885, 0.365241011, 1.4763035, 0.807870219, 0.003, 1.3079760693499998, 0.0145182584, 0.0083192216117,
    2.2869714364, 0.4657818, 1.395256858, 0.184027197, 0.4179625, 3.4735934899000003, 1.8683461549999998, 1.120311,
    0.6800765, 0.1185323, 0.1, 0.3732465, 10.08134, 16.862083935, 1.320249, 0.0549895,
    1.1836745100000001, 0.8370439999999999, 0.1209066, 0.23983261555, 0.06517394486, 0.27443344156, 0.34253950403, 0.030377741099999998,
    816.95142863235, 49.0, 0.0366191081, 336.659438, 12.407979, 1.4911101249999998, 76.153569695, 0.38107468953,
    116.1158575, 1.91655009, 0.028112, 0.2258, 0.505091, 14.831173, 0.000417, 0.005139,
    0.612727, 0.206609, 121.749335, 10.817392, 20.032162, 28.185924, 152.08629, 30.940561,
    0.861799, 0.553067, 0.035897, 8.932963, 1.147583, 0.261091, 0.20571, 346.701894,
    36.156993, 0.001531, 0.214041, 0.038749, 1.593962, 0.643259, 0.58979, 0.925701,
    0.20826, 0.99, 0.130935, 0.33, 0.13, 0.011582, 0.165788, 0.91368,
    0.739405, 0.967565, 0.361045772, 0.0155595, 0.14437149999999999, 0.030046999999999997, 1.0158705000000001, 0.12,
    0.6496805, 0.0042669, 0.004164302, 6.509771, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    0.625858503, 0.711566403, 1.38686544, 0.42532178801, 0.08373613, 0.8598076, 0.0107365, 0.047944,
    0, 0, 0, 0, 0, 0, 0, 0.559455,
    0.2629655, 0.6369165, 0.000161, 0, 0, 0, 0, 0,
}};

/* PRESERVE ------------------------------------------------------------ */
// Level of control authority for accurate shape and smooth commands. The
// balance controller keeps its full authority. A risk signal fades out the
// extra tasks when they might prevent an emergency step.
static double preserve(Params*soft,const Percept*e,const Memory*h,const Params*par){
    const Link*b=&e->d.base,*r=e->f->bodies;
    double tilt[3],spin[3],dv[3];
    orient_error(tilt,r->R,b->R);minus(spin,r->w,b->w);
    minus(dv,e->f->cv,e->d.cv);
    double fast=h->fast;
    double distance=hypot2(h->odomError);
    double height=fabs(r->p[2]-b->p[2]+P(87,.096)*(r->v[2]-b->v[2]));
    double pitch[2];DO(j,2)pitch[j]=tilt[j]+P(88,.079)*spin[j];
    double falling=ramp(height,P(89,.08),P(89,.08)+P(90,.117));
    double tipping=ramp(hypot2(pitch),P(91,.17),P(91,.17)+P(92,.33));
    double slide=ramp(hypot2(dv),P(93,.46),P(93,.46)+P(94,.83));
    double pace=ramp(distance,P(95,.19),P(95,.19)+P(96,.28));
    double effort=ramp(hypot2(h->lean),P(97,.36),P(97,.36)+P(98,.39));
    double risk=hi(falling*par->a[99],tipping*par->a[100]);
    risk=hi(risk,slide*par->a[101]);
    risk=hi(risk,effort*par->a[102]);
    risk=hi(risk,h->aux[66]*par->a[103]);
    double low=1.-ramp(r->p[2],P(104,.51),P(104,.51)+P(105,.16));
    double idle=1.-ramp(hypot2(e->f->cv),P(106,.034),P(106,.034)+P(107,.2));
    double general=1.-risk-par->a[108]*low-par->a[109]*pace-par->a[110]*idle;
    double work=clip(general*(P(111,1.)+par->a[112]*fast),0,1.40);
    double task=clip(work*(1.+par->a[113]*fast)+par->a[114]*risk,0.,1.75);
    if(soft){
        *soft=*par;
        for(int k=18;k<=31;k++)soft->a[k]*=task;
    }
    return clip(work+par->a[115]*risk,0,1.28);
}

/* TEMPO --------------------------------------------------------------- */
// Conditional changes to the joint objectives, paired with link tracking.
// Joint and link velocities are given in the public command and sensor units.
static inline double tempo_gate(const Percept*e,const Memory*h,const Params*par){
    const Link*ref=e->f->bodies;const Link*b=&e->d.base;
    double dt[3];orient_error(dt,ref->R,b->R);
    double posture=ramp(ref->R[8],.57,.85)*ramp(ref->p[2],.445,.644);
    double live=1.-clip(h->react,0.,1.)*P(56,.78);
    double protect=1.-ramp(hypot2(dt),.165,.54)*P(57,.74);
    return clip(posture*live*protect*(1.+par->a[58]*h->fast),0,1.35);
}
static inline void joint_weighting(Params*set,const Params*par,double weight){
    if(weight<.0001)return;
    static const unsigned char group[]={115,116,117,72,50,51,52,53,54,55,56,57,73,75,76,215,216,217,218,40};
    DO(j,sizeof(group)){
        int k=group[j];
        if(par->a[36+j]!=0.)set->a[k]*=hi(.09,1.+weight*(par->a[36+j]-1.));
    }
}
// Use the short history of jitter-free reference positions to extrapolate
// the slowly responding wrists. A small pressure against the soft stops
// prevents repeated large control increments at the limits.
static void hand_preview(const Robot*g,const Percept*e,Memory*h,const Params*par,double weight,double*out){
    if(weight<=.001||par->a[59]<=0.)return;
    const Motor*u=&g->motor;
    DO(s,2)DO(k,2){
        int i=20+7*s+k;const Part*p=g->part+i+2;
        double mean=0.,rate=0.;
        DO(j,6){
            mean+=e->shortQ[j+1][i]/6.;
            rate+=e->shortV[j+1][i]/6.;
        }
        double far=e->rq[3][7+i];
        double v=e->shortV[6][i];
        double past=h->tick?h->qcmd[i]:u->neutral[i];
        double mid=.5*(p->range[0]+p->range[1]),rad=P(60,.413)*(p->range[1]-p->range[0]);
        double pred=mean+P(61,.052)*rate+par->a[62]*(far-mean)+par->a[63]*(v-rate);
        double bias=P(64,.84)*e->d.bias[6+i]/u->kp[i];
        double aim=clip(pred,mid-rad,mid+rad)+bias;
        double alpha=h->tick?(k==0?P(65,.18):P(66,.19)):P(67,.08);
        double accel=alpha*sym(aim-past,h->tick?P(68,.244):1.);
        double target=past+accel;
        double influence=lo(1.,weight*par->a[59]);
        out[i]+=influence*(target-out[i]);
    }
}
// Attenuate only the rate less the expected change, with a boost for
// isolated reversals. Use previous issued targets, no simulator internals.
static void tempo_filter(const Robot*g,const Percept*e,Memory*h,const Params*par,double weight,double*out){
    if(par->a[69]<=0.)return;
    const Motor*u=&g->motor;
    DO(i,NJ){
        int j=i%6;
        int k=i<12?(j<2?0:j==2?1:j==3?2:3):i==12?4:i<15?5:(i-15)%7<2?6:(i-15)%7<5?7:8;
        double old=h->tick?h->qcmd[i]:u->neutral[i];
        double step=(out[i]-old)/u->scale[i];
        if(h->tick&&weight>.001){
            double speed=e->shortV[1][i]+P(79,.34)*(e->shortV[3][i]-e->shortV[1][i]);
            double natural=DT*P(80,.86)*speed/u->scale[i];
            double prev=h->prior.v[i];
            double residual=step-natural;
            double surge=ramp(fabs(residual),P(81,.085),P(81,.085)+P(82,1.01));
            double flip=ramp(-residual*(prev-natural),.01,P(83,.78));
            double damp=par->a[70+k]*(1.+par->a[84]*surge+par->a[85]*flip);
            double a=clip(weight*damp,-.14,.64);
            double change=a*(residual-par->a[86]*sym(prev-natural,.55));
            out[i]-=change*u->scale[i];step-=change;
        }
        h->prior.v[i]=h->tick?step:0.;
    }
}

/* STENCIL ------------------------------------------------------------- */
// Analytic interpolation weights. Rows correspond to target t, t+1, t+6.
static const double refine_weights[3][7][19]={
    {
        {-0.02725396554, 0.08760202536, 0.195777176, 0.2625120938, 0.2679999257, 0.2147505839, 0.1258711725, 0.03519764413, -0.02862360709, -0.05412680949, -0.04719883392, -0.0232105702, 0.001673859833, 0.01603957035, 0.01485214705, -0.001658031833, -0.05919445955, 0.02477138142, -0.005781302353},
        {-0.2011737303, 0.00685401485, 0.2550764506, 0.4129504457, 0.410396902, 0.259151141, 0.04428977437, -0.1097659092, -0.1298230686, -0.05158840639, 0.03255977419, 0.05934517824, 0.02922210559, -0.01495417711, -0.02843515036, 0.009143298726, 0.0201784237, -0.004615045773, 0.001187978939},
        {-0.1302671906, -0.1228708259, 0.193906551, 0.4748397559, 0.5381506823, 0.3347208228, -0.03599029192, -0.2719840647, -0.184189083, 0.05162026964, 0.1565687585, 0.0710234517, -0.05432972437, -0.07281974646, 0.003419983309, 0.02712220084, 0.02803707667, -0.01002006278, 0.003061437138},
        {0.1918955545, -0.5799665724, 0.2277470951, 0.431163609, 0.6686419968, 0.7579610246, -0.1828617387, -0.8718578295, -0.2213361248, 0.5558082626, 0.4325411817, -0.1756522496, -0.4624151174, -0.04727679788, 0.4835007976, -0.211906159, 0.005024926078, -0.002384917598, 0.001373058959},
        {0.3417548388, -0.9709331189, 0.6524766979, 0.2404436804, 0.5195841703, 1.064581009, -0.2453627052, -1.078734045, -0.1341335361, 0.6250117698, 0.444216638, -0.1987446221, -0.5433073419, 0.04058847727, 0.4422711078, -0.1975331602, -0.002020495535, -0.0005251465603, 0.0003657827761},
        {-0.1417700143, -0.1055654567, 0.2028063603, 0.4698702879, 0.5226950309, 0.3217668873, -0.02728593181, -0.2488680654, -0.1759920129, 0.03677032378, 0.1390371019, 0.06872670593, -0.04430124344, -0.06236322878, 0.008828701721, 0.01503995222, 0.02673036817, -0.00760172178, 0.001475954928},
        {-0.1153266912, 0.0553542023, 0.224261875, 0.3269453817, 0.3291667392, 0.2394929882, 0.1035998043, -0.01655238388, -0.07691021584, -0.07363236012, -0.03420478286, 0.00723976993, 0.02872454656, 0.02576818075, 0.006343088736, -0.01753297715, -0.02197435539, 0.01227783736, -0.003040647674},
    },
    {
        {0.0910340788, 0.1929263531, 0.2572089026, 0.2633562878, 0.2124242866, 0.1260229653, 0.03693650298, -0.02662534365, -0.05308002359, -0.04778717874, -0.02531790758, -0.0008971959, 0.01498536234, 0.01803461684, 0.00886182143, -0.00931787006, -0.07908021878, 0.02538635769, -0.005071797127},
        {-0.1779087482, 0.1962853065, 0.4339780148, 0.4546843265, 0.2873759655, 0.04503195209, -0.1258382058, -0.1459071205, -0.05805146653, 0.03568614338, 0.06747059145, 0.03815584765, -0.008893690512, -0.03240169207, -0.01886333161, 0.01941774124, -0.01701525549, 0.01001990145, -0.003226279777},
        {-0.3302024846, 0.2101160682, 0.5456869522, 0.5726825691, 0.3213186542, -0.0681081087, -0.2893511858, -0.1764428687, 0.07005778966, 0.1672846661, 0.06806122408, -0.06586471581, -0.08583674625, 0.0004350966547, 0.06349616736, -0.02031864381, 0.02083899116, -0.005199525026, 0.00134609985},
        {-0.2644562274, 0.1419994845, 0.3458970849, 0.6445497841, 0.7850947885, -0.1096969371, -0.8582881724, -0.2948987704, 0.5129039451, 0.4704814155, -0.1242068452, -0.4270217132, -0.09864479156, 0.3046156839, 0.06250672281, -0.1124903647, 0.02573719734, -0.007622574652, 0.00354028983},
        {-0.2151592287, 0.1048674985, 0.2959780353, 0.5586093158, 1.063444262, -0.1285269012, -1.161212979, -0.2170757359, 0.689097142, 0.4641467459, -0.1607743684, -0.5893590006, -0.1078116648, 0.7478727342, -0.4197064509, 0.06024215713, 0.01943092662, -0.005616534379, 0.001554046641},
        {-0.3211476789, 0.2110053088, 0.5406627141, 0.5625696929, 0.31321542, -0.05866663527, -0.2697901476, -0.1729809161, 0.05358553279, 0.1530897682, 0.07156092985, -0.05323873812, -0.08097301157, -0.00461432351, 0.06117533861, -0.0204871951, 0.01782470226, -0.003329714137, 0.0005389529686},
        {-0.0004877486121, 0.1879526595, 0.3131560342, 0.3323254162, 0.2501025194, 0.1133120065, -0.01182962206, -0.07701579189, -0.07631053272, -0.03740877618, 0.004338647117, 0.02625504489, 0.02451378956, 0.008997566527, -0.005911028273, -0.008627567177, -0.06187139072, 0.02383211356, -0.005323339962},
    },
    {
        {0.518038918, 0.2414147205, 0.02431503793, -0.09693315361, -0.1258378085, -0.09317494474, -0.03777763796, 0.00964433243, 0.0340937795, 0.03529891529, 0.02182453333, 0.004460887644, -0.008382256545, -0.01247047302, -0.007333749963, 0.005179370145, 0.6092892213, -0.1495233152, 0.02787362339},
        {1.153293574, 0.07856855252, -0.4212528969, -0.3848682241, -0.1015452524, 0.1330452861, 0.181745434, 0.0863226005, -0.03032707168, -0.07943459576, -0.05367337784, -0.0003721834242, 0.03213235535, 0.02801904236, 0.002584454117, -0.01943299671, 0.4995126459, -0.1439052861, 0.03958794024},
        {2.029059671, -0.5732459617, -1.075843144, -0.356230189, 0.3837147529, 0.5106543967, 0.13090019, -0.2426626601, -0.2635144609, -0.02891182908, 0.1514989174, 0.1209009399, -0.01931183484, -0.08645407659, -0.02655402535, 0.03884225423, 0.3814139717, -0.1073522708, 0.03309535843},
        {4.028956616, -3.457320528, -1.358127646, 0.8603384405, 1.280514845, 0.5319059623, -0.8912600705, -1.00741841, 0.2590275896, 0.8854843718, 0.2613899211, -0.5232043365, -0.4817616122, 0.2237714366, 0.472491873, -0.2826270859, 0.2367342563, -0.06047270394, 0.02157708112},
        {5.153309247, -5.886953547, 0.1747948792, 0.9859551402, 1.005286536, 0.7748813708, -1.489528882, -0.9934798864, 0.8313590915, 0.8336662574, 0.07015824366, -0.7600754757, -0.4546387316, 0.8717721493, -0.2092959477, -0.05160580701, 0.1717306601, -0.03625793555, 0.008922637927},
        {1.979617736, -0.4995259523, -1.033347852, -0.3887013027, 0.3261283793, 0.4893284953, 0.161857527, -0.1978286358, -0.2517699112, -0.05483045527, 0.122278003, 0.1171098771, -0.002500496133, -0.07146625753, -0.02384718396, 0.02747153858, 0.3691098205, -0.08515665659, 0.01607332699},
        {0.7072189853, 0.2289281241, -0.09218348733, -0.2084229676, -0.166837669, -0.05924494855, 0.03260878218, 0.06950583543, 0.05578266941, 0.01925412581, -0.01198948178, -0.0235025691, -0.01641913742, -0.001605199742, 0.007915464368, 0.002142953013, 0.5788953671, -0.1534802836, 0.03143343745},
    },
};

/* FINETIME ------------------------------------------------------------ */
// Consecutive public goals trace t+1,t+6,... in local coordinates.
// Repeated updates provide a dense, unbiased sequence of five-step
// displacements and a dense sequence of command orientations, no world origin.
static inline double*five(History*hist,int i){
    return hist->jac[8+i/6]+3*(i%6);
}
static void fine_time(Percept*e,Memory*h,const Robot*g,const Params*par){
    History*hist=&h->prior;
    int count=(int)hist->jac[2][0];
    Frame*f=e->f;
    double prev[3],next[3];const double*R0=f[0].bodies->R;
    // The reading four control intervals ago supplied what is now t+2.
    if(count>=1)omega_between(prev,hist->jac[7],f[1].bodies->R,2*DT);
    if(count>=4)omega_between(next,R0,hist->jac[3+(count%4)],2*DT);
    memcpy(hist->jac[7],R0,72);
    memcpy(hist->jac[3+(count%4)],f[2].bodies->R,72);
    double delta[3],signals[19][3];
    minus(delta,f[2].bodies->p,f[1].bodies->p);scale3(five(hist,count%16),delta,10.);
    hist->jac[2][0]=count+1;
    if(count>=15){
        DO(j,16)copy3(signals[j],five(hist,(count-j)%16));
        DO(j,3){minus(delta,f[3+j].bodies->p,f[2+j].bodies->p);scale3(signals[j+16],delta,10.);}
    }
    double strength=P(36,1.)+h->fast*par->a[37];
    double level=ramp(f[0].bodies->R[8],.29,.72);
    double gain=strength*level;int bank=(int)clip(par->a[31],0.,6.);
    if(count<1||gain<.0001){
        return;
    }
    for(int i=0;i<3;i++){
        double w=gain*(i==2?par->a[38]:1.);
        Link base=f[i].bodies[0];
        if(count>=15){
            double x[3]={0};
            DO(j,19)addscale(x,signals[j],refine_weights[i][bank][j]);
            D3(k){
                double rate=k==2?par->a[33]:par->a[32];
                base.v[k]+=w*rate*sym(x[k]-base.v[k],P(39,.53));
            }
        }
        if(i==0||(i==1&&count>=4)){
            D3(k){
                double rate=k==2?par->a[35]:par->a[34];
                base.w[k]+=w*rate*sym((i==0?prev[k]:next[k])-base.w[k],P(40,2.85));
            }
        }
        copy3(e->rv[i],base.v);unrot(e->rv[i]+3,base.R,base.w);
        Body scratch;
        link_features(f+i,g,&scratch,&base,e->rq[i],e->rv[i]);
    }
}

/* LOADCELL ------------------------------------------------------------ */
static void dynamic_read(Percept*e,Memory*h,const Robot*g,const Observation*obs,const Params*basepar,
                         const Params*par,int mode){
    e->duck=0.;
    Reading*d=&e->d;Body*b=&e->body;
    Link base={0};level(h,obs,base.R);rot(base.w,base.R,obs->omega);
    memset(e->q,0,7*8);memset(e->v,0,3*8);copy3(e->v+3,obs->omega);
    DO(i,NJ){e->q[7+i]=obs->q[i]+g->motor.neutral[i];e->v[6+i]=obs->v[i];}
    pose(g,b,&base,e->q+7,e->v+6,1);
    d->base=base;d->q=e->q;d->v=e->v;
    d->axis=b->axis[0];d->anchor=b->anchor[0];d->mass=g->mass;
    d->foot[0]=b->a[7];d->foot[1]=b->a[13];
    copy3(d->com,b->com);copy3(d->cv,b->cv);copy3(d->moment,b->moment);memcpy(d->bias,b->bias,NV*8);
    command(e,h,g,obs,10);
    fine_time(e,h,g,par);
    odometry(e,h,basepar,10,mode);
    densify(e,h,obs);
}

/* LAND127 ------------------------------------------------------------- */
static const Params land127={{
    0.0, 0.9504395, 0.04036231353088, 1.11468184839744, 0.1644686, 0.05, 0.2099500767112, 0.999082951008,
    0.71, 0.3506514, 0.7710177, 0.8010603, 0.35165040000000003, 0.2787976, 0.4345369954144, 0.6708417040544,
    1.561297, 0.1859342, 0.2814573031135295, 0.1162217885408, 0.03865997, 0.050148355000000006, 0.03563495, 0.02970179,
    0.07364243, 0.1669396, 0.2547951, -0.64650645, 0.4424165, -0.03, 0.1242925, 0.2254334,
    -0.03877654, 0.2997915, 0.6596528, 1.5, -0.02210881, -0.11322423688170304, 2.83254009163264, 0.2374397,
    0.2656982, 2.317876, 1.1, 0.39, 0.19, 0.13, 0.0, 0.98,
    0.052, 3.572349, 0.49909095, 0.125176766, 0.32344720000000005, 0.46093517400000006, 0.5595608999999999, -2.429329,
    6.14535, 0.06497715, 0.2983926, 0.1834874, 0.03971153, 0.2882131, -0.08363851, -0.122365,
    0.196859, 0.06060612, 0.003646732, 0.4524702, 2.67, 0.01111337, 0.02338357, 0.0024308477199999996,
    0.2397187, 0.9224184, -0.9518677, 0.3708035, -0.2689336, -1.0192407968, -0.04441987, -1.34,
    0.152217, 0.026836309999999995, -0.1449833, 0.1121132, 1.14279616, 0.2397899, 0.1648968, 0.4761565,
    -0.399486716, 1.417484, 0.02859044, 0.2431532, 0.804652512, 0.08903751, 0.07070025, 0.0883051124,
    0.1907913, 2.22, 0.09105244, 0.1537034, 0.2463334, 0.162564, 0.6217026, 0.04373413599999999,
    -0.71828848305664, 0.1413838, -0.02160541, 0.1032728, 0.2887255, 0.261736596, -0.2819087, 0.5311754,
    -0.744104404, -0.6999505, 0.4914388, -0.1937808, -1.21379, -0.7462939, 0.3864331, 0.1948971264,
    0.295527, -0.1867582, 0.0405853, 0.01696038, -0.2320204, -0.3475822, -0.8960713, -1.229102,
    0.367424696, -0.5639807, -0.934763648, -0.121151, -0.025738, 0.0748645, -0.06887234, 0.08286432,
    0.4221597, 0.03850636, -0.1524688, 0.02813369, 0.1243851, 0.1127975, 0.324417, -0.1575354,
    0.01643811, -0.04066087, 0.2805599, 0.1116632, -0.08668943, 0.1066368, -0.0609975204, -0.7780905,
    -0.2882409, 0.6702125, 1.2,
}};

/* SPRING -------------------------------------------------------------- */
// Rapid retraction is a separate movement from the takeoff. Use the
// publicly visible knee trajectory and elbow/waist reaction, never a
// flight or contact label supplied by the simulator.
static void gather(const Robot*g,const Percept*e,Memory*h,const Params*par,double*out){
    if(par->a[49]<=0.||h->aux[102]<.01)return;
    const Reading*d=&e->d;
    const Frame*r=e->f;
    double gap=airtime_gap(r+1),soon=airtime_gap(r+2);
    double close=lo(e->shortQ[5][3],e->shortQ[5][9]);
    double v=.5*(e->shortV[3][3]+e->shortV[3][9]);
    double fly=ramp(gap+par->a[50]*(soon-gap),P(51,.115),P(51,.115)+P(52,.18));
    double front=ramp(close+.02*v,P(53,.47),P(53,.47)+P(54,.56));
    double open=ramp(v,P(55,-5.8),P(55,-5.8)+P(56,9.4));
    double hold=clip(P(49,1.45)*h->aux[102],0,1);
    double phase=hold*fly*front;
    if(phase<1.e-5)return;
    const Motor*u=&g->motor;
    double twist[3];orient_error(twist,r->bodies->R,d->base.R);
    double tilt=sym(twist[0]*d->base.R[1]+twist[1]*d->base.R[4]+P(57,.07)*(r->v[4]-d->v[4]),.54);
    double lean=sym(twist[0]*d->base.R[0]+twist[1]*d->base.R[3]+P(57,.07)*(r->v[3]-d->v[3]),.5);
    DO(i,15){
        int hip=i<12&&i%6==0,knee=i<12&&i%6==3,heel=i<12&&i%6==4,spine=i==14;
        if(!hip&&!knee&&!heel&&!spine)continue;
        int type=hip?0:knee?1:heel?2:3;
        double old=out[i],pos=d->q[7+i],vel=d->v[6+i],k=i<6?-1.:1.;
        double tq=e->shortQ[2][i]+P(58,.46)*(e->shortQ[5][i]-e->shortQ[2][i]);
        double tv=e->shortV[1][i]+P(59,.53)*(e->shortV[4][i]-e->shortV[1][i]);
        double beta=par->a[60+type]*open+par->a[64+type]*(1.-open);
        double acc=sym((e->shortV[5][i]-e->shortV[0][i])/.10,180.);
        double target=pos+P(68,1.23)*(tq-pos)+P(69,.067)*tv+P(70,.004)*vel+P(71,.00051)*acc;
        double change=par->a[72+type]*tilt+k*par->a[76+type]*lean;
        double bias=par->a[80+type]*open;
        double val=old+phase*(beta*(target-old)+change+bias);
        double rate=P(84,2.71)*u->scale[i];
        out[i]=h->qcmd[i]+sym(val-h->qcmd[i],rate);
    }
}
// Index the descent from the commanded arc, then bias the landing based on
// pitch, excess spin, estimated travel and the remaining ability to extend.
static void meet_ground(const Robot*g,const Percept*e,Memory*h,const Params*par,double*out){
    if(par->a[85]<=0.)return;
    const Reading*d=&e->d;
    const Frame*r=e->f;
    const Motor*u=&g->motor;
    double *clock=h->aux+109;
    if(h->aux[102]>.22&&airtime_gap(r+1)>.20&&r->bodies->p[2]>.83)
        *clock=hi(*clock,P(85,.46));
    if(*clock<=0.)return;
    double weight=ramp(*clock,0.,P(86,.15));
    *clock-=DT;
    double v=r[1].bodies->v[2],fast=r[2].bodies->v[2];
    double down=ramp(-v+P(87,.48)*(v-fast),P(88,-.25),P(88,-.25)+P(89,.88));
    double near=1.-ramp(airtime_gap(r+1),P(90,.05),P(90,.05)+P(91,.23));
    double late=ramp(-r[3].bodies->v[2],-.6,.25);
    double fall=hi(down,P(92,.29)*near*late);
    double gain=weight*fall;
    if(gain<.001)return;
    double tilt[3],err[3],omega[3],dv[3],local[3],dr[3];
    orient_error(tilt,r->bodies->R,d->base.R);
    unrot(err,d->base.R,tilt);
    minus(dr,r->bodies->w,d->base.w);
    unrot(omega,d->base.R,dr);
    minus(dv,d->cv,r->cv);
    unrot(local,d->base.R,dv);
    double pitch=sym(-err[1]-P(93,.13)*omega[1],.58),vx=sym(local[0],1.1);
    double roll=sym(-err[0]-P(94,.092)*omega[0],.38),vy=sym(local[1],.9);
    double dz=sym(r->bodies->p[2]-d->base.p[2]-P(95,.074)*dv[2],.23);
    double alarm=ramp(fabs(pitch)+P(96,.23)*fabs(vx)+P(97,1.03)*fabs(dz),P(98,.073),P(98,.073)+P(99,.145));
    gain*=P(100,.15)+(1.-P(100,.15))*alarm;
    if(gain<.001)return;
    DO(i,16){
        int k=i>=12?i:i%6;
        int j=(k==0?0:k==3?1:k==4?2:k==14?3:k==15?4:-1);
        double val=0.;
        double s=i>=6&&i<12?-1.:1.;
        if(j>=0){
            double early=par->a[101+j]*pitch+par->a[106+j]*vx+par->a[111+j]*dz;
            double late=par->a[116+j]*pitch+par->a[121+j]*vx+par->a[126+j]*dz;
            val=early+(late-early)*near;
            if(i<12)val+=s*(par->a[131+j]*roll+par->a[134+j]*vy);
            val+=par->a[137+j]+par->a[142+j]*sym(r[1].q[7+i]-d->q[7+i],.79);
        }else if(k==1)val=par->a[147]*roll+par->a[148]*vy;
        else if(k==5)val=par->a[149]*roll+par->a[150]*vy;
        else if(k==13)val=par->a[151]*roll+par->a[152]*vy;
        else continue;
        if(fabs(val)<1.e-9)continue;
        for(int a=i;a<=(i==15?22:i);a+=7){
            double delta=gain*sym(val,P(153,1.04));
            double bound=hi(P(154,2.46)*u->scale[a],fabs(out[a]-h->qcmd[a]));
            out[a]=h->qcmd[a]+sym(out[a]+delta-h->qcmd[a],bound);
        }
    }
}
// For a ballistic reference with a short tucked apex, the leg extension
// must start before the knees in the reference straighten. Do not use
// foot contact flags. Estimate loading from pose and the reference arc.
static void extra_push(const Robot*g,const Percept*e,Memory*h,const Params*par,double*out){
    const Frame*r=e->f;
    const Reading*d=&e->d;
    double top=.0,speed=.0,gap=.0,crown=.0;
    for(int k=1;k<=7;k++){
        const Link*b=r[k].bodies;
        speed=hi(speed,b->v[2]);top=hi(top,b->p[2]);
        gap=hi(gap,airtime_gap(r+k));crown=hi(crown,r[k].com[2]);
    }
    if(!h->aux[104]){
        if(top>.875&&gap>.04&&speed>.82)h->aux[104]=1.;
        return;
    }
    double power=ramp(top,P(1,.935),P(1,.935)+P(2,.109))*ramp(speed,P(3,1.22),P(3,1.22)+P(4,.47));
    double upright=ramp(r->bodies->R[8],.57,.86);
    double raised=ramp(gap,P(5,.10),P(5,.10)+P(6,.16));
    double w=power*upright*raised;
    // Separate tucked jumps from an upward reach using the commanded
    // airborne shape. A single swing leg cannot qualify as a tucked pair.
    if(w>0. && par->a[42]>0.){
        double folded=0.;
        for(int k=1;k<=7;k++){
            double bend=lo(r[k].q[10],r[k].q[16]);
            double free=ramp(airtime_gap(r+k),P(44,.17),P(44,.17)+P(45,.13));
            folded=hi(folded,free*ramp(bend,P(42,.78),P(42,.78)+P(43,.56)));
        }
        double shape=P(46,0.)+(1.-P(46,0.))*folded;
        if(par->a[47]>0.)shape*=ramp(top,P(47,.95),P(47,.95)+P(48,.08));
        w*=shape;
    }
    double *z=h->aux+102;
    if(w<.0001&&z[0]<=.0001)return;
    double desired=hi(speed,sqrt(2.*G*hi(0.,crown-P(7,.847))));
    z[0]=hi(w,z[0]-DT/P(8,.35));
    z[1]=hi(desired,z[1]-DT*2.);
    gather(g,e,h,par,out);
    double cur=r[0].bodies->v[2],future=r[2].bodies->v[2];
    double rising=cur+P(9,.71)*future;
    double phase=ramp(rising,P(10,.65),P(10,.65)+P(11,.93));
    double knee=.5*(d->q[10]+d->q[16]);
    double leg=ramp(knee,P(12,.23),P(12,.23)+P(13,.45));
    double fore=ramp(knee,P(14,.60),P(14,.60)+P(15,.75));
    double need=ramp(P(16,1.07)*z[1]-d->cv[2],P(17,.19),P(17,.19)+P(18,.73));
    double launch=z[0]*phase*leg*need;
    if(launch<=.0001)return;
    double delta[3];orient_error(delta,r->bodies->R,d->base.R);
    double tilt=sym(delta[0]*d->base.R[1]+delta[1]*d->base.R[4]+P(19,.083)*(r->v[4]-d->v[4]),.47);
    double lean=sym(delta[0]*d->base.R[0]+delta[1]*d->base.R[3]+P(20,.071)*(r->v[3]-d->v[3]),.40);
    double q[2][3],v[3],height[2];
    DO(s,2)height[s]=foot_floor(d->foot+s,q[s],v);
    double floor=lo(height[0],height[1]);
    double touching=ramp(P(21,.063)-floor,0.,P(22,.047));
    launch*=touching;
    const Motor*u=&g->motor;
    DO(s,2){
        int k=6*s;double sign=s?-1.:1.;
        double support=1.-ramp(height[s]-floor,P(23,.031),P(23,.031)+P(24,.086));
        double x=support*launch;
        double hip=fore*P(25,.12)+(1.-fore)*P(26,.038)+P(27,-.21)*tilt+sign*P(28,-.06)*lean;
        double ext=fore*P(29,.18)+(1.-fore)*P(30,.143)+P(31,.044)*tilt+sign*P(32,.14)*lean;
        double ankle=fore*P(33,.045)+(1.-fore)*P(34,.32)+P(35,-.23)*tilt;
        double task[]={hip,P(36,-.12)*lean,0.,-ext,ankle,P(37,.08)*lean};
        DO(i,6)if(task[i]!=0){
            double val=out[k+i]+x*task[i];
            if(h->tick)val=h->qcmd[k+i]+sym(val-h->qcmd[k+i],P(38,2.2)*u->scale[k+i]);
            out[k+i]=val;
        }
    }
    out[14]+=launch*(P(39,.032)+P(40,.17)*tilt);
    h->last_force[2]+=launch*P(41,2.33);
}

/* KNEES128 ------------------------------------------------------------ */
static const Params knees128={{
    0.0, 0.1230017, 0.3659545, 0.20966377774720002, 0.5105549, 0.219111487055808, 0.1272654, 0.09131328,
    -0.4198677, 0.17015894, 0.3270927, -0.349328612, 0.1377383, 0.9565158, 0.4606129, 0.6580505,
    0.0744693, 0.981869, 0.06181518, 1.8100019200000002, -0.06114821985408, -0.3255097, 0.4053145, 0.06623498,
    0.2970414, -0.45694858, -0.11301448092224001, -1.047565, -0.015596425, 0.6100882, -0.2513237, 1.0257526000000001,
    0.06667122, -1.138088, -0.0242887, 0.131248661929728, 0.2146796, 0.8086834, -0.06697546, 1.217278,
    -0.5866555, 0.6157624297308, 0.436356832, -0.1430912, 0.3937076, -0.145213, -0.443030135, -0.04318419392,
    0.172646, -0.215083076, 0.2118539, 1.1146749200000001, 0.0117629128, 0.180756991288, 0.3604893, 0.17810579599999998,
    -0.136387148, -0.08285431, -0.6256278070719999, 0.200246488, 0.1399028536, -0.1384522, 0.2205083, -0.3374633,
    -0.21282241200000002, -0.204281884, -0.5847488, -0.232690344, -0.11899824, -0.06607048, 0.02212091128, 0.02938018,
    0.1003816, -0.3217741, -0.007824693888, 0.7636294, 0.09675511, 0.800013, -0.0051670511673, -0.04020805,
    2.5, 3.29,
}};

/* KNEEL DOWN ---------------------------------------------------------- */
// Follow the transfer from one knee to two. While the second knee is
// coming down, brake the lateral fall and shorten the free leg. When both
// knees are low, settle to a stance supported by the knees and toes.
static double two_knees(const Frame*r){
    double both=lo(r->q[10],r->q[16]);
    double hip=lo(r->q[7],r->q[13]);
    double tucked=ramp(hip,-.94,-.38)*ramp(both,1.4,2.0);
    double straight=ramp(r->bodies[7].R[8],.58,.89);
    return tucked*straight*ramp(r->bodies->R[8],.62,.92)*fold_shape(r,&kneel_gains);
}
static void kneel_down(const Robot*g,const Percept*e,const Observation*o,Memory*h,const Params*par,double*out){
    if(h->aux[6]||h->fold_time>0.||h->aux[99])return;
    const Motor*u=&g->motor;
    const Frame*r=e->f;
    if(h->aux[110]==0.){
        // This one-step warning depends only on visible commands, before
        // any tunable corrections. A single bent leg cannot activate it.
        if(lo(r->q[10],r->q[16])<.99)return;
        for(int j=2;j<=10;j+=2)if(two_knees(r+j)>.21){h->aux[110]=1.;break;}
        return;
    }
    if(par->a[1]>5.)return;
    double strength=0.,future=0.;
    for(int k=0;k<=10;k++){
        double j=two_knees(r+k);
        future=hi(future,j);
        strength=hi(strength,j*(1.-ramp(.1*k,P(1,.12),P(1,.12)+P(2,.36))));
    }
    double blend=h->aux[111],latched=ramp(blend,.25,.75);
    strength=hi(strength,P(3,.14)*future);
    double fade=strength>blend?P(4,.395):P(5,.061);
    blend+=fade*(strength-blend);
    h->aux[111]=blend;
    if(blend<.001)return;
    double phi=asin(sym(o->gravity[0],.97));
    double roll=atan2(-o->gravity[1],-o->gravity[2]);
    double tilt=sym(phi+P(6,.095)*o->omega[1],.58);
    double lean=sym(roll+P(7,.129)*o->omega[0],.65);
    double ly=sym(e->d.cv[0]*e->d.base.R[1]+e->d.cv[1]*e->d.base.R[4],.9);
    double lx=sym(e->d.cv[0]*e->d.base.R[0]+e->d.cv[1]*e->d.base.R[3],.9);
    double rescue=ramp(fabs(lean)+par->a[8]*fabs(ly),P(9,.115),P(9,.115)+P(10,.27));
    double a=clip(blend+rescue*future*par->a[11],0.,1.);
    double end=ramp(two_knees(r+1)+.24*latched,P(12,.18),P(12,.18)+P(13,.82));
    double late=end*P(14,.975);
    double early=P(15,.64)*(1.-end);
    double direct[NJ];
    seat(u,o,h,&seat2,85,direct);
    DO(i,29){
        int j=i>=15?15+(i-15)%7:(i<12?i%6:i);
        int s=i<6||(i>=15&&i<22)?1:-1;
        double q=e->q[i+7],v=e->v[i+6],f=r[1].q[i+7],w=r[1].v[i+6];
        double eta=f+sym(P(16,.042)*w,.36)+P(17,.57)*e->d.bias[i+6]/u->kp[i];
        double res=0.,extra=0.;
        if(j<=5){
            int base=18+6*j;
            double phase=1.-ramp(fabs(f-direct[i]),.32,1.22);
            eta+=P(54,.27)*phase*sym(direct[i]-eta,.47);
            double bias=par->a[base],x=par->a[base+1]*tilt+par->a[base+2]*lx;
            double y=par->a[base+3]*lean+par->a[base+4]*ly;
            res=(j==1||j==2||j==5)?s*(bias+x)+y:bias+x+s*y;
            extra=par->a[base+5]*(direct[i]-eta);
        }else if(j<=15){
            int base=55+5*(j-12);
            res=par->a[base]+par->a[base+1]*tilt+par->a[base+2]*lx+par->a[base+3]*lean+par->a[base+4]*ly;
        }
        double entry=eta+res+extra;
        double diff=direct[i]+P(75,.165)*res+P(76,.063)*(f-direct[i]);
        double goal=early*(entry-out[i])+late*(diff-out[i]);
        double arms=i>=15?P(77,.62):1.;
        double cmd=out[i]+a*arms*(goal-sym(P(78,.008)*v,.14)+P(79,.11)*rescue*sym(entry-q,.5));
        double slew=(i>=15?P(80,1.11):P(81,1.81))*u->scale[i];
        double target=h->qcmd[i]+sym(cmd-h->qcmd[i],slew);
        out[i]=cmd+ramp(a,.10,.78)*(target-cmd);
    }
}

/* STAND --------------------------------------------------------------- */
// A rise from two knees cannot start by straightening both knees in place.
// Rock the pelvis behind the old pivot, bring the toes under the hips,
// extend, and return authority to the ordinary two-foot controller.
static double knots(double t,double a,double b,double c,double d,double e){
    int j=(int)clip(t,0.,3.);
    double w=clip(t-j,0,1);
    double x[5]={a,b,c,d,e};
    return x[j]+(x[j+1]-x[j])*w;
}
static int rising(const Percept*e,Memory*h){
    if(h->fold_time>=1)h->aux[6]=1.;
    if(h->aux[7]>0.)return 1;
    if(!h->aux[6]||h->tick<7)return 0;
    const Frame*r=e->f;
    double lift=0.;
    for(int k=3;k<=7;k++)lift=hi(lift,r[k].bodies[0].p[2]-r[0].bodies[0].p[2]);
    if(lift<.144||r->bodies[0].p[2]>.603)return 0;
    h->aux[7]=1.;
    return 1;
}
static void standup(const Motor*u,const Percept*e,const Observation*obs,Memory*h,const Params*par,double*out){
    if(!rising(e,h))return;
    double now=DT*(h->aux[7]-1.);h->aux[7]+=1.;
    double t=(now-P(1,.075))/P(2,.15);
    if(t<=0||t>P(3,4.03))return;
    double w=ramp(t,0,.49)*(1.-ramp(t,P(3,4.03)-P(4,.73),P(3,4.03)));
    double pitch=asin(sym(obs->gravity[0],.99));
    double roll=atan2(-obs->gravity[1],-obs->gravity[2]);
    double gy=sym(obs->omega[1],5.0),gx=sym(obs->omega[0],4.);
    double phi=pitch-knots(t,.09,P(5,.04),P(6,.21),P(7,.24),P(8,.11));
    double tip=sym(phi+P(9,.087)*gy,.57);
    double side=sym(roll+P(10,.093)*gx,.47);
    double hip=knots(t,-.49,P(11,-1.08),P(12,-1.72),P(13,-1.36),P(14,-.54));
    double knee=knots(t,2.29,P(15,2.60),P(16,2.42),P(17,1.92),P(18,.92));
    double ankle=knots(t,-.36,P(19,-.49),P(20,-.87),P(21,-.79),P(22,-.48));
    double back=knots(t,.09,P(23,.29),P(24,.39),P(25,.23),P(26,.16));
    double arm=knots(t,.04,P(27,-.34),P(28,-1.25),P(29,-.56),P(30,-.08));
    double hiproll=knots(t,.28,P(31,.23),P(32,.21),P(33,.16),P(34,.12));
    double x[NJ];memcpy(x,out,sizeof(x));
    DO(s,2){
        int k=6*s,sign=s?-1:1;
        x[k]=hip+P(35,.14)*tip+P(36,.11)*sign*side;
        x[k+1]=sign*hiproll+P(37,-.25)*side;
        x[k+2]=P(38,.04)*sign;
        x[k+3]=knee+P(39,-.06)*tip+P(40,-.16)*sign*side;
        x[k+4]=ankle+P(41,.31)*tip;
        x[k+5]=sign*P(42,-.14)+P(43,.34)*side;
        x[15+7*s]=arm+P(44,-.23)*tip;
        x[16+7*s]=sign*P(45,.28);
        x[18+7*s]=P(46,.36);
    }
    x[12]=P(47,.56)*e->rq[1][19];x[13]=P(48,-.42)*side;
    x[14]=back+P(49,-.33)*tip;
    DO(i,NJ){
        int leg=i<12,torso=i>=12&&i<15;
        double q=obs->q[i]+u->neutral[i],v=obs->v[i];
        double k=leg?(i%6==0?P(50,1.72):i%6==3?P(51,1.8):P(52,1.22)):torso?P(53,1.16):P(54,1.);
        double damp=leg?P(55,.012):torso?P(56,.010):P(57,.0035);
        double limit=u->scale[i];
        double val=q+sym(k*(x[i]-q)-damp*v,P(58,3.45)*limit);
        double dst=h->qcmd[i]+sym(val-h->qcmd[i],(leg?P(59,1.68):P(60,1.03))*limit);
        if(leg||torso||(i-15)%7==0||(i-15)%7==1||(i-15)%7==3)out[i]+=w*(dst-out[i]);
    }
}

/* LIFT ---------------------------------------------------------------- */
// A prone start leaves the body far in front of the knees. Push through
// the palms, fold the hips and rock back onto the soles before extending.
static int announced_rise(const Percept*e,Memory*h,const Params*par){
    if(h->aux[99]>0)return 1;
    double m=h->aux[98];
    m=hi(h->aux[9],m-.013);
    h->aux[98]=m;
    if(m<.12)return 0;
    const Frame*r=e->f;
    double peak=0.,height=r->bodies->p[2];
    for(int k=6;k<=10;k++){
        double up=ramp(r[k].bodies->R[8],.63,.85);
        peak=hi(peak,r[k].bodies->p[2]*up);
    }
    if(par->a[75]>.01){
        // Some commands start by lifting the hips with the head still low.
        // Others lift the chest a long time before the hips start moving.
        double up=0.,folded=0.,stretch=0.;
        for(int k=6;k<=10;k++){
            const Link*b=r[k].bodies;
            double high=b->p[2];
            double knee=.5*(r[k].q[10]+r[k].q[16]);
            double chest=b->R[8];
            double compression=ramp(knee,1.58,2.20)*ramp(.592-high,0.,.15);
            up=hi(up,high*ramp(chest,P(75,.27),P(75,.27)+P(76,.29)));
            folded=hi(folded,chest*compression);
            stretch=hi(stretch,ramp(high,P(77,.525),P(77,.525)+P(78,.073))*ramp(P(79,1.78)-knee,0.,P(80,.56)));
        }
        if(height>P(81,.59))return 0;
        if(!(up>P(82,.613)&&up-height>P(83,.106))&&stretch<P(84,.85)&&folded<P(85,.988))return 0;
    }else if(height>.575||peak<.615||peak-height<.131)return 0;
    h->aux[99]=1.;
    return 1;
}
static void crawl_up(const Motor*u,const Percept*e,const Observation*obs,Memory*h,const Params*par,double*out){
    if(!announced_rise(e,h,par))return;
    double dt=DT*(h->aux[99]-1.);h->aux[99]+=1.;
    double t=(dt-P(1,.015))/P(2,.203);
    if(t<=0||t>P(3,4.4))return;
    double w=ramp(t,0,P(4,.41))*(1.-ramp(t,P(3,4.4)-P(5,.75),P(3,4.4)));
    double pitch=asin(sym(obs->gravity[0],.99)),roll=atan2(-obs->gravity[1],-obs->gravity[2]);
    double gy=sym(obs->omega[1],6.),gx=sym(obs->omega[0],4.);
    double target=knots(t,.99,P(6,.63),P(7,.28),P(8,.17),P(9,.11));
    double tip=sym(pitch-target+P(10,.075)*gy,.65);
    double side=sym(roll+P(11,.085)*gx,.55);
    double hip=knots(t,P(12,-1.29),P(13,-1.86),P(14,-2.05),P(15,-1.37),P(16,-.48));
    double knee=knots(t,P(17,2.18),P(18,2.49),P(19,2.76),P(20,1.80),P(21,.72));
    double ankle=knots(t,P(22,-.55),P(23,-.85),P(24,-.92),P(25,-.68),P(26,-.36));
    double waist=knots(t,P(27,.18),P(28,-.31),P(29,-.24),P(30,.33),P(31,.17));
    double arm=knots(t,P(32,-1.28),P(33,-.78),P(34,-.24),P(35,-1.15),P(36,-.42));
    double elbow=knots(t,P(37,1.50),P(38,1.35),P(39,1.19),P(40,.89),P(41,.74));
    double wide=knots(t,.26,P(42,.37),P(43,.29),P(44,.17),P(45,.09));
    double spread=knots(t,.55,P(46,.54),P(47,.59),P(48,.36),.21);
    double x[NJ];
    memcpy(x,out,sizeof(x));
    DO(i,2){
        int k=6*i,s=i?-1:1;
        x[k]=hip+P(49,-.27)*tip+P(50,.13)*s*side;
        x[k+1]=s*wide+P(51,-.26)*side;
        x[k+2]=P(52,.052)*s;
        x[k+3]=knee+P(53,.16)*tip+P(54,-.14)*s*side;
        x[k+4]=ankle+P(55,.28)*tip;
        x[k+5]=s*P(56,-.104)+P(57,.21)*side;
        x[15+7*i]=arm+P(58,-.21)*tip;
        x[16+7*i]=s*spread;x[17+7*i]=s*P(59,-.66);
        x[18+7*i]=elbow+P(60,.11)*tip;
    }
    x[12]=P(61,.42)*e->rq[1][19];x[13]=P(62,-.33)*side;
    x[14]=waist+P(63,-.27)*tip;
    DO(i,NJ){
        if(i>=15&&(i-15)%7>=4)continue;
        int leg=i<12,torso=i>=12&&i<15;
        double q=obs->q[i]+u->neutral[i],v=obs->v[i];
        double k=leg?(i%6==0?P(64,1.88):i%6==3?P(65,1.71):P(66,1.30)):torso?P(67,1.67):P(68,1.55);
        double damp=leg?P(69,.011):torso?P(70,.013):P(71,.009);
        double limit=u->scale[i];
        double val=q+sym(k*(x[i]-q)-damp*v,P(72,3.5)*limit);
        double dst=h->qcmd[i]+sym(val-h->qcmd[i],(leg?P(73,1.61):P(74,1.2))*limit);
        out[i]+=w*(dst-out[i]);
    }
}

/* RISE109 ------------------------------------------------------------- */
static const Params rise109={{
    0.0, 0.01375885, 0.135991616, 3.6766735, 0.4102552639424, 0.4198725, -0.055186673500000005, 0.46385649040000004,
    0.3346842, 0.6133963, 0.01168112, 0.05537504, -1.6214101600000002, 0.6442892, -2.3470043599999997, -0.8192477,
    0.068007107528832, 1.59794348, 2.389178, 2.834077, 0.4232431, 1.364428, -0.9111971160000001, -0.7015011,
    -0.9411801, -0.3728499, -0.8888729, 0.09447331, -0.06758649, 0.95, 0.8017313, 0.4727833,
    -1.66583836, 1.1882241599999999, -2.537853, -1.311384, 0.1600354536, 0.818812028, 1.5980143999999998, 1.62765504,
    0.4295142, 1.066043, 0.2800148, 0.72, 0.005173236, -0.07, 0.3463308, 0.3756754,
    0.2331349, -1.34622704, -0.2460003, 0.6791891, 0.04664425, -0.050588050399999994, 0.07903497, -0.32567604,
    -0.05861862, -0.2119057, -1.362574, -1.149113, -0.06848588, 0.7467519, -0.7981931320000001, 0.8806092351999999,
    2.836747, 0.787048, 1.37285648, 1.812434, 1.11015, 0.01225715, 0.009911042, 0.03415331,
    2.122732, 3.5993078400000003, 2.484094, 0.12, 0.18, 0.495, 0.11, 1.62,
    0.56, 0.59, 0.573, 0.084, 0.85, 0.96,
}};

/* SHUFFLE ------------------------------------------------------------- */
// Use diagonal support and a smooth sweep to traverse the floor. A turning
// motion needs a different tangential speed at each hand and knee.
typedef struct {double leg[2][6],arm[2][7],waist[3],stance[4];} Sweep;
static inline double heading_error(const Link*a,const Link*b){
    return atan2(a->R[0]*b->R[3]-a->R[3]*b->R[0],a->R[0]*b->R[0]+a->R[3]*b->R[3]);
}
static void sweep(Sweep*j,const Percept*e,Memory*h,const Params*par,double blend){
    const Frame*r=e->f;const Link*a=r->bodies,*b=r[4].bodies;
    double denom=hi(.22,hypot(a->R[0],a->R[3]));
    double c=a->R[0]/denom,s=a->R[3]/denom;
    double dx=(b->p[0]-a->p[0])/.32,dy=(b->p[1]-a->p[1])/.32;
    double yaw=heading_error(&e->d.base,a);
    double vx=c*dx+s*dy,vy=c*dy-s*dx;
    double omega=heading_error(a,b)/.32;
    double dir=omega+P(61,.76)*sym(yaw,.64);
    double mov[3]={sym(vx,.61),sym(vy,.38),sym(dir,2.2)};
    D3(i)h->aux[20+i]+=(!h->aux[23]?1.:P(62,.14))*(mov[i]-h->aux[20+i]);
    h->aux[23]=1.;
    vx=h->aux[20];vy=h->aux[21];dir=h->aux[22];
    double rate=hypot(vx,vy)+P(63,.205)*fabs(dir);
    double strength=ramp(rate,P(64,.037),P(64,.037)+P(65,.13));
    double freq=P(66,6.85)+P(67,3.6)*lo(.65,rate);
    if(!h->aux[19]){
        double d=r->q[7]-r->q[13];
        h->aux[18]=d*vx>0?-1.11:1.11;
        h->aux[19]=1.;
    }
    double phi=h->aux[18];
    h->aux[18]+=DT*freq*lo(1.,.36+strength);
    double angle=phi+P(68,.075);
    double lat=cos(phi+P(69,.72))*strength;
    double wf=P(70,1.55)/freq,wa=P(71,1.4)/freq;
    DO(k,2){
        double side=k?-1:1;
        double stance=side*cos(phi),front=-side*cos(angle);
        double swing=side*sin(phi+par->a[92]),hand=-side*sin(angle+par->a[93]);
        double l=wf*(vx-P(72,.166)*side*dir);
        double m=wa*(vx-P(73,.248)*side*dir);
        double lift=hi(0,-side*cos(phi+par->a[94]));
        double reach=hi(0,side*cos(angle+par->a[95]));
        j->stance[k]=strength*stance;j->stance[2+k]=strength*front;
        j->leg[k][0]=sym(l*swing/.317,.51)-P(74,.073)*lift*strength+par->a[96]*strength;
        j->leg[k][1]=-P(75,.17)*lat-sym(wf*(vy-.03*dir)*swing/.324,.20)+side*P(76,.101)*lift*strength;
        j->leg[k][2]=-P(77,.045)*dir*swing;
        j->leg[k][3]=-P(78,.61)*j->leg[k][0]+P(79,.14)*lift*strength;
        j->arm[k][0]=sym(m*hand/.423,.52)-P(80,.123)*strength*reach+par->a[97]*strength;
        j->arm[k][1]=-sym(wa*(vy+P(81,.344)*dir)*hand/.421,.36)-P(82,.09)*lat+P(83,.085)*side*reach*strength;
        j->arm[k][3]=P(84,.211)*strength*reach-P(85,.096)*side*lat;
        j->arm[k][2]=par->a[98]*side*reach*strength;
        j->arm[k][5]=par->a[99]*reach*strength;
        j->arm[k][6]=P(86,.233)*side*reach*strength;
    }
    j->waist[0]=P(87,.086)*dir+P(88,.077)*sin(angle)*vx;
    j->waist[1]=P(89,.16)*lat;
    j->waist[2]=P(90,.055)*vx;
}

/* FOUR ---------------------------------------------------------------- */
// A low, forward-bent reference with flexed knees and low hands has an
// entirely different support polygon from a squat. Estimate front load by
// the horizontal projection of the centre of mass between knees and wrists.
static double four_shape(const Frame*r){
    Ground a={0};Params zero={0};posture(&a,r,&zero);
    double bend=lo(r->q[10],r->q[16]);
    double close=hi(a.kneeHeight[0],a.kneeHeight[1]);
    return ramp(.92-r->bodies[0].R[8],0,.15)*ramp(.24-a.hand,0,.12)*
        ramp(.21-close,0,.121)*ramp(bend,.36,1.08)*ramp(a.low,.15,.32);
}
static void all_fours(const Robot*g,const Percept*e,Memory*h,const Params*par,double*out){
    const Frame*r=e->f;
    double demand=hi(four_shape(r),P(1,.79)*four_shape(r+2));
    double blend=h->aux[9];
    blend+=(!h->tick?1.:demand>blend?P(2,.47):P(3,.21))*(demand-blend);
    h->aux[9]=blend;
    if(blend<.002)return;
    const Motor*u=&g->motor;
    const Reading*d=&e->d;
    double knee[3]={.01,0.,0},hand[3]={.132,0,0};
    Patch p[4]={0};
    DO(i,2){
        hand[1]=i?.01:-.01;
        surface(p+i,2+3*i,knee,.045,g,e);surface(p+2+i,10+3*i,hand,.035,g,e);
    }
    double num=0,den=.001;
    DO(j,2){
        double back=.5*(p[0].p[j]+p[1].p[j]);
        double len=.5*(p[2].p[j]+p[3].p[j])-back;
        den+=len*len;num+=len*(d->com[j]-back);
    }
    double tilt[3];orient_error(tilt,r->bodies->R,d->base.R);
    double fore=-(tilt[0]*d->base.R[1]+tilt[1]*d->base.R[4]);
    double side=-(tilt[0]*d->base.R[0]+tilt[1]*d->base.R[3]);
    double w[4];
    Sweep sw={0};
    if(par->a[66]>.1)sweep(&sw,e,h,par,blend);
    double f=clip(P(4,.015)+P(5,.86)*num/den+P(6,.12)*fore,.06,.72);
    DO(i,2){
        int j=2*i;
        double l=clip(.5+P(7,1.15)*(p[j+1].z-p[j].z)+P(8,1.3)*(p[j+1].refz-p[j].refz)-P(9,.30)*side,.04,.96);
        l=clip(l+P(91,.32)*sw.stance[j],.02,.98);
        double load=(i?f:1.-f)*g->mass*G;
        w[j]=l*load;w[j+1]=(1.-l)*load;
    }
    DO(i,NJ){
        int leg=i<12,arm=i>=15;
        double kg=arm?P(10,.72):leg?P(11,.78):P(12,.73);
        double pos=r[1].q[7+i],vel=sym(r[1].v[6+i],6.);
        double q=d->q[7+i],v=d->v[6+i];
        double strength=arm?P(13,1.25):leg?P(14,1.28):P(15,1.35);
        double k=leg?P(16,.92):arm?P(17,.90):P(18,.90);
        double bias=kg*d->bias[i+6];
        DO(j,4)bias-=k*w[j]*p[j].J[2][i+6];
        if(leg){
            int s=i/6,ix=i%6;
            if(ix==0)pos+=P(19,-.055)+P(20,.15)*fore+P(21,-.11)*(s?-1.:1.)*side;
            if(ix==3)pos=clip(pos+P(22,-.09),.08,2.7);
            if(ix==4)pos=clip(pos+P(23,-.16),-.77,.46);
        }
        if(i==14)pos+=P(24,-.094)+P(25,-.19)*fore;
        if(arm){
            int j=(i-15)%7;
            if(j==0)pos+=P(26,-.06)+P(27,-.24)*fore;
            if(j==3)pos+=P(28,-.024)+P(29,-.09)*fore;
        }
        if(par->a[43]>.00001){
            double support=arm?P(43,.52):leg?P(44,.46):P(45,.43);
            double y=pos;
            if(leg){
                double s=i<6?1.:-1.;
                const double shape[6]={P(46,-.91),P(47,.19)*s,P(48,.005)*s,P(49,2.05),P(50,-.19),P(51,-.09)*s};
                y=shape[i%6];
            }else if(arm){
                double s=i<22?1.:-1.;
                const double shape[7]={P(52,-1.47),P(53,.46)*s,P(54,-1.0)*s,P(55,1.41),P(56,.05)*s,P(57,.09),P(58,.68)*s};
                y=shape[(i-15)%7];
            }else y=i==14?P(59,.475):0.;
            pos+=support*(y-pos);
            vel*=1.-support*P(60,.8);
        }
        if(par->a[66]>.1)pos+=leg?sw.leg[i/6][i%6]:arm?sw.arm[(i-15)/7][(i-15)%7]:sw.waist[i-12];
        double rate=leg?P(30,.047):arm?P(31,.044):P(32,.02);
        double damp=leg?P(33,.012):arm?P(34,.013):P(35,.009);
        double cmd=q+strength*sym(pos-q,.73)+rate*vel+damp*(vel-v)+sym(bias,P(36,.88)*u->limit[i])/u->kp[i];
        double delta=(leg?P(37,1.21):arm?P(38,1.02):P(39,1.13))*u->scale[i];
        if(h->tick)cmd=h->qcmd[i]+sym(cmd-h->qcmd[i],delta);
        double gate=arm?P(40,.9):leg?P(41,.84):P(42,.85);
        out[i]+=clip(gate*blend,0.,1.)*(cmd-out[i]);
    }
}

/* TERRAIN ------------------------------------------------------------- */
// Derive demand from an observed arc and keep a short running estimate.
// Hip rocking during a single stride changes instantaneous forward speed
// dramatically, so do not change the gait on every zero crossing.
static void across_floor(const Robot*g,Percept*e,Memory*h,double*out,
                         const Params*quiet,const Params*front,const Params*back,
                         const Params*turn,const Params*par){
    const Link*root=e->f->bodies;
    double gate=hi(four_shape(e->f),four_shape(e->f+2));
    if(gate<.001&&h->aux[9]<.001){h->aux[67]=0;return;}
    int warm=h->aux[67]>0;
    h->aux[67]=1.;
    double forward=0,lat=0,spin=0;
    for(int k=7;k<=10;k++){
        const Link*next=e->f[k].bodies;
        double c=root->R[0],s=root->R[3],t=DT*(1+5*(k-1)),z=hi(.19,hypot(c,s));
        double dx=next->p[0]-root->p[0],dy=next->p[1]-root->p[1];
        forward+=.25*(c*dx+s*dy)/(t*z);
        lat+=.25*(c*dy-s*dx)/(t*z);
        spin+=.25*heading_error(root,next)/t;
    }
    double a=warm?P(1,.078):1.;
    h->aux[68]+=a*(forward-h->aux[68]);h->aux[69]+=a*(spin-h->aux[69]);h->aux[70]+=a*(lat-h->aux[70]);
    double dir=h->aux[68],absrot=fabs(h->aux[69]);
    double motion=ramp(fabs(dir),P(2,.046),P(2,.046)+P(3,.065));
    double rotate=ramp(absrot-P(4,3.11)*fabs(dir),P(5,.215),P(5,.215)+P(6,.26));
    if(par->a[8]>0){
        const Link*b=e->f[1].bodies;
        double c=root->R[0],s=root->R[3],z=hi(.19,hypot(c,s));
        double dx=b->p[0]-root->p[0],dy=b->p[1]-root->p[1];
        double factor=exp(-DT/P(8,.67));
        h->aux[83]=!warm?0:factor*h->aux[83]+(c*dx+s*dy)/z;
        h->aux[84]=!warm?0:factor*h->aux[84]+heading_error(root,b);
        double arc=forward*.77+h->aux[83],angle=spin*.77+h->aux[84];
        double demand=fabs(angle)-P(9,2.53)*fabs(arc);
        double cut=P(10,.24)-P(11,.27)*(warm?h->aux[85]:0.);
        double target=ramp(demand,cut,cut+P(12,.14));
        if(par->a[14]>0&&warm){
            double yaw=heading_error(&e->d.base,root);
            double old=h->aux[86];
            old+=P(14,.23)*(yaw-old);
            h->aux[86]=old;
            double stay=ramp(fabs(old),P(15,.093),P(15,.093)+P(16,.165));
            target=hi(target,ramp(h->aux[85],.17,.63)*stay);
        }else h->aux[86]=0;
        double y=warm?h->aux[85]:target;
        y+=(target>y?.61:P(13,.119))*(target-y);
        h->aux[85]=y;
        rotate=hi(rotate,y);
    }
    double f=motion*(1.-rotate);
    double raw[3]={dir>=0?f:0,dir<0?f:0,rotate};
    double *w=h->aux+71;
    double speed=warm?P(7,.17):1.;
    D3(i)w[i]+=speed*(raw[i]-w[i]);
    const Params*styles[]={front,back,turn};
    Params mix=*quiet;
    // Both endpoints store the complete set of gait constants, including
    // all defaults, so that changing style need not jump across a sentinel.
    for(int i=1;i<=99;i++){
        double gain=quiet->a[i];
        D3(j)gain+=w[j]*(styles[j]->a[i]-quiet->a[i]);
        mix.a[i]=gain;
    }
    if(par->a[14]>0){
        mix.a[61]*=1.+w[2]*(P(17,1.)-1.);
        mix.a[62]*=1.+w[2]*(P(18,1.)-1.);
        mix.a[87]*=1.+w[2]*(P(19,1.)-1.);
    }
    all_fours(g,e,h,&mix,out);
}

/* STAY LOW ------------------------------------------------------------ */
static const Params stay_low={{
    0.0, 0.79, 0.47, 0.21, 0.01, 0.84, 0.12, 1.15,
    1.3, 0.3, 0.72, 0.78, 0.73, 1.56, 1.63, 1.48,
    0.86, 0.69, 0.76, -0.055, 0.15, -0.11, -0.09, -0.16,
    -0.094, -0.19, -0.04, -0.24, -0.024, -0.09, 0.047, 0.044,
    0.02, 0.012, 0.013, 0.009, 0.88, 1.21, 1.02, 1.13,
    0.88, 0.9, 0.82, 0.73, 0.77, 0.77, -1.13, 0.26,
    0.005, 2.25, -0.19, -0.09, -1.54, 0.61, -1.0, 1.57,
    0.05, 0.09, 0.34, 0.394, 0.8, 0.76, 0.14, 0.205,
    0.037, 0.13, 7.1, 3.6, 0.075, 0.72, 1.55, 1.4,
    0.166, 0.248, 0.073, 0.17, 0.101, 0.045, 0.61, 0.14,
    0.123, 0.344, 0.09, 0.085, 0.211, 0.096, 0.233, 0.086,
    0.077, 0.16, 0.055, 0.32, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
}};

/* REACH AHEAD --------------------------------------------------------- */
static const Params reach_ahead={{
    0.0, 0.79, 0.47, 0.21, 0.01, 0.84, 0.12, 1.15,
    1.3, 0.3, 0.72, 0.78, 0.73, 1.8325658, 2.6743068822400002, 2.37,
    0.86, 0.69, 0.76, -0.055, 0.15, -0.11, -0.09, -0.16,
    -0.094, -0.19, -0.04, -0.24, -0.024, -0.09, 0.047, 0.044,
    0.02, 0.012, 0.013, 0.009, 0.88, 1.445186, 2.4, 0.8595076,
    0.66933985, 0.8876244, 0.63965105, 0.8677622862800001, 0.8589994999999999, 0.46267486597, -1.1369978152, 0.24513434592,
    0.005, 1.88, -0.19, -0.09, -1.577176, 0.740292, -0.610577968, 1.650871853504,
    0.05, 0.09, 1.1, 0.47, 0.6627080894976, 1.153211, 0.1748411, 0.2181834,
    0.03040564, 0.1464753, 10.91604, 3.7797792500000003, 1.920318, 1.534868, 1.84589344, 4.44513872,
    0.1556154, 0.38257752, 0.050184460229439995, 0.1301358, -0.005418066, 0.0152977631, 0.7209812, -0.0001804176,
    0.2443847, 0.5087418749824, 0.2655698528, 0.2133539, 0.2243941708, 0.1601530410368, 0.687701282688, 0.10676783928,
    0.1886125, 0.20062634032, 0.15347447984, 0.6016931, 1.135552, 1.633313, -0.005545668000000004, -0.03064991,
    -0.006619505000000001, -0.1501614, 0.05679181, -0.11220591699999999,
}};

/* REACH BACK ---------------------------------------------------------- */
static const Params reach_back={{
    0.0, 0.79, 0.47, 0.21, 0.01, 0.84, 0.12, 1.15,
    1.3, 0.3, 0.72, 0.78, 0.73, 2.02138924545, 1.3786402350000002, 1.496584,
    0.86, 0.69, 0.76, -0.055, 0.15, -0.11, -0.09, -0.16,
    -0.094, -0.19, -0.04, -0.24, -0.024, -0.09, 0.047, 0.044,
    0.02, 0.012, 0.013, 0.009, 0.88, 1.073940998425, 2.3999059999999997, 1.50928236,
    0.8151692113597866, 0.8889690130016, 1.0, 0.89, 0.86, 0.861468355727375, -1.330822, 0.23453663061500002,
    0.005, 2.002651, -0.19, -0.09, -1.672842, 0.740310504, -0.7284503250000001, 1.413225,
    0.05, 0.09, 1.0884340379000002, 0.41634016325, 0.7194763351049, 0.6273578, 0.37, 0.3524984,
    0.02648618, 0.21, 11.0, 7.136148, 0.70788625, 1.6910120549999998, 2.27659632, 4.49731024,
    0.23457972944, 0.1438797, 0.04395294129380352, 0.231410136, 0.007289326, 0.02469464, 0.6903152234087365, 0.1214297,
    0.09470648, 0.2650948, 0.34072, 0.16394949684, 0.3679243271172614, 0.11334745091068799, 0.643236463471913, 0.0172827716,
    0.30294797981862914, 0.12593150950499998, 0.02900111, 0.521425, 1.346317, 2.3122828874000003, -0.7741549798576, 1.546094743298345,
    -0.0240857776835, 0.03915167835, 0.10174062993340013, -0.018821543426499998,
}};

/* LOW TURN ------------------------------------------------------------ */
static const Params low_turn={{
    0.0, 0.79, 0.47, 0.21, 0.01, 0.84, 0.12, 1.15,
    1.3, 0.3, 0.72, 0.78, 0.73, 2.40991, 1.02, 1.615722,
    0.86, 0.69, 0.76, -0.055, 0.15, -0.11, -0.09, -0.16,
    -0.094, -0.19, -0.04, -0.24, -0.024, -0.09, 0.047, 0.044,
    0.02, 0.012, 0.013, 0.009, 0.88, 1.786371, 2.4, 0.68,
    0.5826451, 0.540978912, 0.3612284, 0.889823219, 0.6364751, 0.8202899946, -1.170456, 0.23475142799999998,
    0.005, 2.148961, -0.19, -0.09, -1.71, 0.7803002880000001, -0.9290076, 1.591592,
    0.05, 0.09, 0.9971173, 0.3863092, 1.072517, 3.019089, 0.0613671732, 0.449317,
    0.03392449, 0.18667996624, 9.237444, 4.807732, 1.6796683284, 0.644984, 1.124834, 1.737338,
    0.386642163, 0.3570605, -0.1603945, -0.06372438, -0.06865596, -0.243857652375, 0.4418506, 0.3181609,
    0.2785204, 0.3133826, -0.1051391, 0.1022442, 0.3157072, 0.2012743, 0.6122853, -0.33405322600000004,
    0.2079143, -0.04369602, -0.1111089, 0.261718726368384, 2.945917, 0.0430431, -0.6409154, -1.253717,
    -0.08508322, -0.01225923, 0.2804639, -0.61,
}};

/* FLOOR SELECT -------------------------------------------------------- */
static const Params floor_select={{
    0.0, 0.048, 0.019, 0.059, 4.6, 0.19, 0.235, 0.085,
    1.5, 2.52, 0.295, 0.34, 0.11, 0.06,
}};

/* COMBINED56 ---------------------------------------------------------- */
static const Params combined56={{
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4016419,
    0.95, 1.55, 0.6565329, 1.7, 0.8551169, 0.7721428, 0.049, 0.1047051,
    3.292931, 2.756868, 3.079738, 0.2971403, 0.018726, 0.538772, 0.364047, 16.12631,
    15.151132999999998, 14.096783, 0.7096475, 0.7898350000000001, 252.706898, 36.1457135, 126.20299, 17.7921325,
    44.6010495, 3.510161, 0.309088, 0.112889, 0.21639, 65.2827395, 28.172815, 1.1010335,
    0.12177750000000001, 0.071883, 0.067889, 0.0100815, 0.07499600000000001, 0.027442, 0.14730349999999998, 0.06339700000000001,
    0.0023885, 0.007206499999999999, 13.602914, 0.0024485, 2.7155769999999997, 13.187186, 0.007968, 1.1393909999999998,
    0.31066499999999997, 3.1587875, 0.0, 0.0, 0.0, 0.0, 0.518967, 132.737086,
    34.071803, 42.89895, 0.086884, 0.43731699999999996, 1.5348595, 0.000498, 0.0008784999999999999, 0.6404865,
    3.234588, 0.2229775, 0.903077, 0.0074505000000000005, 0.026803, 0.2190916, 1.05047, 0.79772,
    0.1734635, 1.381052, 0.018665, 427.090917, 43.006535, 39.939256, 0.636162, 2.081238,
    0.086331, 0.437128, 0.784602, 1.0891419999999998, 0.4906745, 126.743849, 17.9258695, 0.006071,
    0.8811325, 0.939663, 0.365447, 0.5836033, 241.578268, 0.44019949999999997, 0.28674700000000003, 0.5100469999999999,
    0.018922, 0.0207935, 0.8422624999999999, 0.345893, 2.132892, 32.57736, 0.280944783, 0.5043496,
    0.0, 0.0, 0.0, 0.19217099999999998, 0.8678275, 0.2313695, 0.0, 0.067,
    0.0, 0.0, 0.28, 0.61, 0.28, 0.0, 0.12, 0.0,
    1.4353885, 0.3835175, 1.4763035, 0.8169075, 0.0013365, 1.3107484999999999, 0.016343999999999997, 0.0057,
    2.332229, 0.42802, 1.6933615, 0.183357, 0.4179625, 3.2698785, 1.6519475, 1.1392145,
    0.6800765, 0.119977, 0.091168, 0.38278449999999997, 9.833613499999998, 15.8090805, 1.2185335, 0.0549895,
    1.182471, 0.8370439999999999, 0.10627400000000001, 0.2447005, 0.06338450000000001, 0.29647599999999996, 0.4321125, 0.033866,
    831.3981885000001, 46.501356, 0.032716999999999996, 336.659438, 37.269419, 1.4976895, 76.2292085, 0.364815,
    116.1158575, 1.865739, 0.028112, 0.2258, 0.505091, 14.831173, 0.000417, 0.005139,
    0.612727, 0.206609, 121.749335, 10.817392, 20.032162, 28.185924, 152.08629, 30.940561,
    0.861799, 0.553067, 0.035897, 8.932963, 1.147583, 0.261091, 0.20571, 346.701894,
    36.156993, 0.001531, 0.214041, 0.038749, 1.593962, 0.643259, 0.58979, 0.925701,
    0.20826, 0.99, 0.130935, 0.33, 0.13, 0.011582, 0.165788, 0.91368,
    0.739405, 0.967565, 0.361045772, 0.0155595, 0.14437149999999999, 0.030046999999999997, 1.0158705000000001, 0.031985,
    0.6727225, 0.004062, 0.003072, 6.509771, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.661302, 0.77, 1.55, 0.31, 0.085, 0.88, 0.0107365, 0.047944,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.559455,
    0.2629655, 0.6369165, 0.000161, 0.0, 0.0, 0.0, 0.0, 0.0
}};

/* PACE ---------------------------------------------------------------- */
// Transition to the more conservative support settings before a deep bend.
// The height comes from the same sole and reference odometry as the rest of
// this controller. Slow the release so the first step out has firm support.
static void ground_pace(Params*dst,const Params*par,const Percept*e,Memory*h){
    double low=1.;
    for(int k=0;k<=5;k++) low=lo(low,e->f[k].bodies->p[2]+.008*hi(0,k-2));
    double demand=ramp(.689-low,0,.119);
    double a=h->aux[8];
    a+=(!h->tick?1.:demand>a?.44:.076)*(demand-a);
    h->aux[8]=a;
    *dst=*par;
    if(a<.001)return;
    for(int i=24;i<=237;i++){
        if((i>=118&&i<=127)||(i>=170&&i<=214)||(i>218&&i<232))continue;
        if(combined56.a[i]!=0.&&par->a[i]!=0.)
            dst->a[i]+=a*(combined56.a[i]-par->a[i]);
    }
}

/* SINGLE -------------------------------------------------------------- */
// Look for a prolonged one-foot hold. During running, kicking and early
// double support the short preview should hand this back to normal stepping.
static double balance_window(const Frame*r,int s,const Params*par){
    double w=0.;
    DO(i,7){
        double p[3],v[3],u[3],z[3];
        double a=foot_floor(r[i].bodies+3+s*3,p,v);
        double b=foot_floor(r[i].bodies+6-s*3,u,z);
        double high=ramp(b-a,P(1,.021),P(1,.021)+P(2,.06));
        w+=high*(1.-ramp(hypot2(v),.18,.68))*ramp(r[i].bodies->p[2],.49,.68);
    }
    double speed=hypot2(r[6].bodies->p)/.52;
    return ramp(w,P(3,2.35),P(3,2.35)+P(4,2.95))*(1.-ramp(speed,P(5,.19),P(5,.19)+P(6,.32)));
}
// A leg is often lifted only for the swing part of a stride. Long
// stationary support is a better cue than the instantaneous foot gap.
static double sustained(const Frame*r,int s,int opt,Memory*h){
    double hold=0,vel=0,low=2,hip=0,posture=0,yaw=0,top=0,avg=0;
    const Link*first=r->bodies;
    DO(i,11){
        const Link*base=r[i].bodies;
        const Link*b=base+3+s*3;
        double p[3],v[3],q[3],u[3];
        double a=foot_floor(b,p,v),c=foot_floor(base+6-s*3,q,u);
        hold+=ramp(c-a,.023,.081)*ramp(.59-hypot2(v),0,.38);
        vel=hi(vel,hypot(base->p[0]-first->p[0],base->p[1]-first->p[1]));
        low=lo(low,base->p[2]);
        top=hi(top,base->p[2]);
        avg+=hypot2(base->v)/11.;
        hip=hi(hip,r[i].q[10+6*s]);
        posture+=ramp(base->R[8],.69,.96);
        yaw=hi(yaw,fabs(base->w[2]));
    }
    double w;
    if(opt==1)w=ramp(hold,3.5,6.3)*ramp(.42-vel,0,.23);
    else if(opt==2)w=ramp(hold,4.,7.)*ramp(.28-vel,0,.15)*ramp(low,.56,.69)*ramp(posture,6.,10.);
    else if(opt==3)w=ramp(hold,3.1,6.4)*ramp(.54-vel,0,.28)*ramp(2.3-hip,0,.69)*ramp(posture,5.,9.);
    else if(opt==4)w=ramp(hold,2.9,5.3)*ramp(.36-vel,0,.18)*ramp(low,.60,.73)*ramp(3.-yaw,0,1.51);
    else{
        // A sustained hold can begin while both feet are still close. Watch
        // the intended hip path, not the current support state, to switch.
        if(opt==5)w=ramp(low,.615,.710)*ramp(.216-vel,0,.121)*ramp(.37-avg,0,.155);
        else if(opt==6)w=ramp(low,.661,.733)*ramp(.165-vel,0,.085)*ramp(.281-avg,0,.151)*ramp(.138-top+low,0,.065);
        else w=ramp(.215-vel,0,.096)*ramp(.285-avg,0,.14)*ramp(low,.628,.715)*ramp(2.4-yaw,0,1.11)*ramp(hold,.1,1.2);
    }
    double a=h->aux[24+s];
    a+=(!h->tick?1.:opt>=5?(w>a?.77:.18):w>a?.55:.065)*(w-a);
    h->aux[24+s]=a;
    return a;
}
static void narrow_balance(Percept*e,Memory*h,const Robot*g,const Params*par,int flags){
    double v[2];
    DO(s,2){
        double m=balance_window(e->f,s,par);
        if(flags>>2)m*=sustained(e->f,s,flags>>2,h);
        double a=h->aux[11+s];
        a+=(!h->tick?1.:m>a?P(7,.21):P(8,.091))*(m-a);
        h->aux[11+s]=v[s]=a;
    }
    int s=v[1]>v[0];
    double active=v[s];
    if(active<.003)return;
    int foot=3+s*3,j=7+6*s;
    double total[2]={0},weight=0;
    DO(i,8){
        Frame*r=e->f+i;
        const Link*b=r->bodies+foot;
        double p[3],u[3],off[3]={P(9,.038),0,-.035};
        point_motion(b,off,p,u);
        double wt=exp(-P(10,.14)*i)*ramp(.088-p[2],0,.08);
        DO(k,2)total[k]+=wt*(p[k]-r->com[k]);
        weight+=wt;
    }
    if(weight<.1)return;
    DO(k,2){
        double a=total[k]/weight;
        double*old=h->aux+13+k;
        *old+=(!h->tick?1.:P(11,.24))*(a-*old);
        total[k]=*old;
    }
    for(int i=0;i<11;i++){
        Frame*r=e->f+i;
        const Link*b=r->bodies+foot;
        double p[3],u[3],off[3]={P(9,.038),0,-.035};
        point_motion(b,off,p,u);
        double a=active*ramp(.114-p[2],0,.092);
        if(a<.002)continue;
        double delta[3]={0},tilt[3]={0},local[3];
        DO(k,2)delta[k]=a*sym(total[k]+P(12,.28)*(p[k]-r->com[k]-total[k]),P(13,.107));
        unrot(local,b->R,delta);
        double x=local[0]*P(14,.76),y=local[1]*P(15,1.26);
        double roll=-y/hi(.44,r->bodies->p[2]),pitch=x/hi(.44,r->bodies->p[2]);
        double*q=e->rq[i],*w=e->rv[i];
        Link base=r->bodies[0];
        if(flags&1){
            double axis[3]={roll,pitch,0},d[9];
            rot(tilt,b->R,axis);exp3(d,tilt);mult(base.R,d,r->bodies->R);
        }else{
            q[j]+=pitch;q[j+1]+=roll;
        }
        q[j+4]-=pitch;q[j+5]-=roll;
        double flat=P(16,.33)*a;
        if(flags&2){q[j+4]+=flat*b->R[6];q[j+5]-=flat*b->R[7];}
        Body temp;link_features(r,g,&temp,&base,q,w);
        double after[3],offset[3]={0},zero[3]={0};
        point_motion(r->bodies+foot,off,after,u);
        offset[2]=sym(p[2]-after[2],.055);
        offset_frame(r,offset,zero);q[2]+=offset[2];
    }
}

/* HOLD105 ------------------------------------------------------------- */
static const Params hold105 = {{
    [1] = 0.0155450624, [2] = 0.025959761999999997, [3] = 1.119547704, [4] = 2.205586,
    [5] = 0.22694638, [6] = 0.5393336200000001, [7] = 0.45096649199999994, [8] = 0.31169962,
    [9] = 0.0279574928, [10] = 0.04339699, [11] = 0.4754906, [12] = 0.5342635,
    [13] = 0.216252564, [14] = 0.5498854879999999, [15] = 1.280688, [16] = 0.559872,
}};

/* WALK64 -------------------------------------------------------------- */
static const Params walk64={{
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4016419,
    0.95, 1.55, 0.6565329, 1.7, 0.8551169, 0.7721428, 0.049, 0.1047051,
    3.292931, 2.756868, 3.079738, 0.2971403, 0.018726, 0.538772, 0.364047, 16.12631,
    13.059562537, 14.096783, 0.745816263, 0.7504213, 229.629, 40.11904, 115.539188, 17.7921325,
    45.062703165, 3.5088166186, 0.314801263, 0.1087442, 0.21514203867, 87.706918486, 17.0, 1.2936458784,
    0.13126229761, 0.07496062, 0.0627301297, 0.006475128, 0.0854986036, 0.020682211591999997, 0.0873233856, 0.07696701,
    0.00166607025, 0.00778207499, 15.7138, 0.002422011, 2.5691078199999997, 12.4697929866, 0.007885478000000001, 1.1393909999999998,
    0.31066499999999997, 4.35385793885, 0.0, 0.0, 0.0, 0.0, 0.5210606832, 148.729922,
    33.21304, 42.89895, 0.09356474275, 0.43731699999999996, 2.0096487668000003, 0.00049247631975, 0.0008784999999999999, 0.67602568186,
    3.14856, 0.16074348935, 0.903077, 0.0091356449835, 0.025876749961, 0.2190916, 1.05047, 0.79772,
    0.1734635, 1.2482941151, 0.018665, 473.19204339, 32.7296310375, 35.4348492596, 0.6448876, 2.09475503,
    0.0839792665, 0.4573559, 0.669202485, 1.0891419999999998, 0.42703252043, 118.8822, 21.5814936, 0.006071,
    0.8272188, 0.9999, 0.365447, 0.5836033, 241.578268, 0.4615204, 0.28123741900000004, 0.5041647499999999,
    0.018922, 0.0211674956, 0.868407264, 0.345893, 1.7, 32.57736, 0.280944783, 0.5043496,
    0.0, 0.0, 0.0, 0.24201418011, 0.395517, 0.2313695, 0.0, 0.067,
    0.0, 0.0, 0.28, 0.61, 0.28, 0.0, 0.12, 0.0,
    1.4353885, 0.365241011, 1.4763035, 0.807870219, 0.003, 1.3079760693499998, 0.0145182584, 0.0083192216117,
    2.2869714364, 0.4657818, 1.395256858, 0.184027197, 0.4179625, 3.4735934899000003, 1.8683461549999998, 1.120311,
    0.6800765, 0.1185323, 0.1, 0.3732465, 10.08134, 16.862083935, 1.320249, 0.0549895,
    1.1836745100000001, 0.8370439999999999, 0.1209066, 0.23983261555, 0.06517394486, 0.27443344156, 0.34253950403, 0.030377741099999998,
    816.95142863235, 49.0, 0.0366191081, 336.659438, 12.407979, 1.4911101249999998, 76.153569695, 0.38107468953,
    116.1158575, 1.91655009, 0.028112, 0.2258, 0.505091, 14.831173, 0.000417, 0.005139,
    0.612727, 0.206609, 121.749335, 10.817392, 20.032162, 28.185924, 152.08629, 30.940561,
    0.861799, 0.553067, 0.035897, 8.932963, 1.147583, 0.261091, 0.20571, 346.701894,
    36.156993, 0.001531, 0.214041, 0.038749, 1.593962, 0.643259, 0.58979, 0.925701,
    0.20826, 0.99, 0.130935, 0.33, 0.13, 0.011582, 0.165788, 0.91368,
    0.739405, 0.967565, 0.361045772, 0.0155595, 0.14437149999999999, 0.030046999999999997, 1.0158705000000001, 0.12,
    0.6496805, 0.0042669, 0.004164302, 6.509771, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.625858503, 0.711566403, 1.38686544, 0.42532178801, 0.08373613, 0.8598076, 0.0107365, 0.047944,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.559455,
    0.2629655, 0.6369165, 0.000161, 0.0, 0.0, 0.0, 0.0, 0.0
}};

/* NARROW15 ------------------------------------------------------------ */
static const Params narrow15={{
    0, 0, 0, 0, 0, 0, 0, 0.4016419,
    0.95, 1.55, 0.6565329, 1.7, 0.8551169, 0.7721428, 0.049, 0.1047051,
    3.292931, 2.756868, 3.079738, 0.2971403, 0.018726, 0.538772, 0.364047, 16.12631,
    13.059562537, 14.096783, 0.745816263, 0.7504213, 229.629, 40.11904, 115.539188, 17.7921325,
    45.062703165, 3.5088166186, 0.314801263, 0.1087442, 0.21514203867, 87.706918486, 17.0, 1.2936458784,
    0.13126229761, 0.07496062, 0.0627301297, 0.006475128, 0.0854986036, 0.020682211591999997, 0.0873233856, 0.07696701,
    0.00166607025, 0.00778207499, 15.7138, 0.002422011, 2.5691078199999997, 12.4697929866, 0.007885478000000001, 1.1393909999999998,
    0.31066499999999997, 4.35385793885, 0, 0, 0, 0, 0.5210606832, 148.729922,
    33.21304, 42.89895, 0.09356474275, 0.43731699999999996, 2.0096487668000003, 0.00049247631975, 0.0008784999999999999, 0.67602568186,
    3.14856, 0.16074348935, 0.903077, 0.0091356449835, 0.025876749961, 0.2190916, 1.05047, 0.79772,
    0.1734635, 1.2482941151, 0.018665, 473.19204339, 32.7296310375, 35.4348492596, 0.6448876, 2.09475503,
    0.0839792665, 0.4573559, 0.669202485, 1.0891419999999998, 0.42703252043, 118.8822, 21.5814936, 0.006071,
    0.8272188, 0.9999, 0.365447, 0.5836033, 241.578268, 0.4615204, 0.28123741900000004, 0.5041647499999999,
    0.018922, 0.0211674956, 0.868407264, 0.345893, 1.7, 32.57736, 0.280944783, 0.5043496,
    0, 0, 0, 0.24201418011, 0.395517, 0.2313695, -0.045, 0.026236935,
    0.681669679, 0.1379296985, 0.22963964999999997, 0.484974, 0.3127788, 0.1971608, 0.1306916, 2.49311,
    1.4353885, 0.365241011, 1.4763035, 0.807870219, 0.003, 1.3079760693499998, 0.0145182584, 0.0083192216117,
    2.2869714364, 0.4657818, 1.395256858, 0.184027197, 0.4179625, 3.4735934899000003, 1.8683461549999998, 1.120311,
    0.6800765, 0.1185323, 0.1, 0.3732465, 10.08134, 16.862083935, 1.320249, 0.0549895,
    1.1836745100000001, 0.8370439999999999, 0.1209066, 0.23983261555, 0.06517394486, 0.27443344156, 0.34253950403, 0.030377741099999998,
    816.95142863235, 49.0, 0.0366191081, 336.659438, 12.407979, 1.4911101249999998, 76.153569695, 0.38107468953,
    116.1158575, 1.91655009, 0.028112, 0.2258, 0.505091, 14.831173, 0.000417, 0.005139,
    0.612727, 0.206609, 121.749335, 10.817392, 20.032162, 28.185924, 152.08629, 30.940561,
    0.861799, 0.553067, 0.035897, 8.932963, 1.147583, 0.261091, 0.20571, 346.701894,
    36.156993, 0.001531, 0.214041, 0.038749, 1.593962, 0.643259, 0.58979, 0.925701,
    0.20826, 0.99, 0.130935, 0.33, 0.13, 0.011582, 0.165788, 0.91368,
    0.739405, 0.967565, 0.361045772, 0.0155595, 0.14437149999999999, 0.030046999999999997, 1.0158705000000001, 0.12,
    0.6496805, 0.0042669, 0.004164302, 6.509771, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0,
    0.625858503, 0.711566403, 1.38686544, 0.42532178801, 0.08373613, 0.8598076, 0.0107365, 0.047944,
    0, 0, 0, 0, 0, 0, 0, 0.559455,
    0.2629655, 0.6369165, 0.000161, 0, 0, 0, 0, 0,
}};

/* TUCK ---------------------------------------------------------------- */
// Enter the deep crouch regime only if the soles are going to carry the
// load. Kneeling and dropping to the hands require preserving knee flexion.
static double bend_choice(const Frame*r,Memory*h,int style){
    double weight=0,exclude=0;
    if(h->aux[6]||h->fold_time>0)return 0;
    const Params neutral={0};
    for(int k=0;k<11;k+=2){
        Ground a={0};posture(&a,r+k,&neutral);
        const double*q=r[k].q;
        double low=a.low;
        double tuck=-.5*(q[7]+q[13]),ank=-.5*(q[11]+q[17]);
        double support=lo(a.kneeHeight[0],a.kneeHeight[1]);
        double lean=hi(a.kneeHeight[0],a.kneeHeight[1]);
        double sitting=hi(ramp(tuck,.66,1.27),ramp(ank,.29,.62));
        double upright=ramp(r[k].bodies->R[8],.58,.84);
        double high=ramp(.725-low,.0,.133);
        double nofoot=ramp(.126-support,0,.082)*ramp(.204-lean,.0,.12);
        double bad=hi(nofoot,ramp(.22-a.hand,0,.105)*ramp(.21-support,.0,.135));
        if(style&1)bad=hi(bad,ramp(.12-support,.0,.09)*(1.-ramp(tuck,.84,1.33)));
        if(style&2)sitting=1.;
        if(style&4)high*=ramp(.20-fabs(r[k].cv[2])*.10,0,.115);
        double decay=k<7?1.:k==8?.7:.40;
        weight=hi(weight,high*upright*sitting*decay);
        exclude=hi(exclude,bad*(k<=6?1.:.79));
    }
    double demand=weight*(1.-exclude),x=h->aux[15];
    x+=(!h->tick?1.:demand>x?.47:.10)*(demand-x);
    h->aux[15]=x;
    return x*(1.-exclude);
}
static void blend_bend(Params*mix,const Frame*r,Memory*h,int style){
    double a=bend_choice(r,h,style);
    if(style&8){
        double low=0,free=0;
        if(!h->aux[6]&&h->fold_time==0)for(int k=0;k<=10;k+=2){
            const double*q=r[k].q;
            double tuck=-.5*(q[7]+q[13]),peak=-lo(q[7],q[13]);
            double flex=ramp(tuck,.82,1.24)*ramp(peak,1.23,1.67);
            double key=ramp(q[21],.33,.495)*ramp(r[k].bodies->R[8],.78,.91);
            double toes=ramp(-.5*(q[11]+q[17]),.21,.55);
            double heel=hi(flex,ramp(peak,1.30,1.68)*toes*ramp(tuck,.55,.97));
            double z=ramp(.685-r[k].bodies->p[2],.02,.17);
            free=hi(free,key*z*heel);
            low=hi(low,key*heel*ramp(.585-r[k].bodies->p[2],.03,.155));
        }
        double *d=h->aux+74;
        *d+=(!h->tick?1.:*d<free?.66:.065)*(free-*d);
        a=style&16?*d:hi(a,*d);
        if(style&32){
            double t=h->aux[75];
            t+=(!h->tick?1.:low>t?.50:.085)*(low-t);
            h->aux[75]=t;
            for(int j=118;j<=127;j++)mix->a[j]+=t*(narrow15.a[j]-mix->a[j]);
        }
    }
    if(a>.9999)return;
    for(int j=118;j<=127;j++){
        static const double base[10]={.032,.067,.612,.15,.28,.61,.28,.09,.12,1.};
        double initial=base[j-118];
        if(a<.0001)mix->a[j]=walk64.a[j];
        else if(mix->a[j]!=0)mix->a[j]=initial+a*(mix->a[j]-initial);
    }
}

/* RISE GAINS ---------------------------------------------------------- */
static const Params rise_gains = {{
    [1] = 0.00912828301, [2] = 0.085, [3] = 3.422826, [4] = 0.4434964,
    [5] = -0.26978524112, [6] = -0.14767569248, [7] = -0.2478793, [8] = -0.01531467,
    [9] = 0.032510236703999995, [10] = 0.09514439875, [11] = 0.6094858768609375, [12] = -0.8660779,
    [13] = -2.217778, [14] = 0.272410934, [15] = 2.7542144974999996, [16] = 2.89957,
    [17] = 1.5269559318689025, [18] = 1.2307135, [19] = -0.54717602, [20] = -0.7989619,
    [21] = -0.6616564, [22] = -0.5551559119999999, [23] = -1.02530102148, [24] = -0.191086,
    [25] = 0.6385495, [26] = 0.9394305039999999, [27] = 1.08374134, [28] = -0.4970156,
    [29] = -2.65, [30] = -1.0377531866754404, [31] = 0.19794273497159998, [32] = 0.5562703,
    [33] = 0.69, [34] = 0.04605143, [35] = 0.86656002432, [36] = 0.300948,
    [37] = -0.07316128331499999, [38] = -0.3002453395, [39] = 1.3290584435999997, [40] = -0.19766114422845,
    [41] = -1.8792870287999999, [42] = 0.2899416, [43] = -0.176520102, [44] = 0.27896906385837505,
    [45] = 0.1054218574689125, [46] = 0.20849811099999999, [47] = 0.7697695259999999, [48] = -1.278621,
    [49] = -0.046562093712, [50] = 1.948213, [51] = 1.43345561, [52] = 1.10698650725,
    [53] = 1.053500515, [54] = 0.7000203, [55] = 0.012942811416999999, [56] = 0.008525477,
    [57] = 0.003874269, [58] = 3.7457066875000002, [59] = 1.4217924615, [60] = 1.264483,
}};

/* POLICY -------------------------------------------------------------- */
// Sole controller entry point. Reset memory to zeros for each motion.
static void policy(int mode,const Params*par,Memory*h,const Robot*g,const Observation*obs,double*out,double*info){
    Percept e;
    const Params*input=par;par=&tuck90;
    Params mix,post;
    Params sensor={0};
    DO(j,42)sensor.a[j]=input->a[j+128];
    dynamic_read(&e,h,g,obs,par,&sensor,432);
    Params paced;
    ground_pace(&paced,par,&e,h);
    schedule(&mix,&paced,&e,h,mode);
    blend_bend(&mix,e.f,h,9);
    squat_program(&post,&e,h,g,&mix,15);
    rescue_gains(&post,&e,h,&correction28);
    Params soft;
    double authority=preserve(&soft,&e,h,input);
    double weight=authority*tempo_gate(&e,h,&soft);
    joint_weighting(&post,&soft,weight);
    h->react=timed_landing(h,&e,&post,mode);
    narrow_balance(&e,h,g,&hold105,26);
    whole(g,&e,obs,&post,mode,out,info,h,&soft);
    if(h->fold_time>0){
        double goals[NJ];
        double a=fold_shape(e.f,&kneel_gains);
        seat(&g->motor,obs,h,&seat2,h->tick,goals);
        DO(i,NJ)out[i]+=a*(goals[i]-out[i]);
    }
    standup(&g->motor,&e,obs,h,&rise_gains,out);
    across_floor(g,&e,h,out,&stay_low,&reach_ahead,&reach_back,&low_turn,&floor_select);
    crawl_up(&g->motor,&e,obs,h,&rise109,out);
    hand_preview(g,&e,h,&soft,weight,out);
    tempo_filter(g,&e,h,&soft,weight,out);
    extra_push(g,&e,h,&land127,out);
    meet_ground(g,&e,h,&land127,out);
    kneel_down(g,&e,obs,h,&knees128,out);
    memcpy(h->qcmd,out,NJ*sizeof(double));
    h->tick++;
}

/* MECHANISM ----------------------------------------------------------- */
/* Nominal G1 physical dimensions, SI units.
   Checked against the simulation model.
   Each link holds parent, axis, mass, offset, fixed rotation, centre, inertia,
   armature and joint limits, in the order declared by Part. */
static const Robot unitree_g1={
    {
        // kp
        {40.17923863680394, 99.098427782326, 40.17923863680394, 99.098427782326, 28.501246197377828, 28.501246197377828, 40.17923863680394, 99.098427782326, 40.17923863680394, 99.098427782326, 28.501246197377828, 28.501246197377828, 40.17923863680394, 28.501246197377828, 28.501246197377828, 14.250623098688914, 14.250623098688914, 14.250623098688914, 14.250623098688914, 14.250623098688914, 16.77832748185191, 16.77832748185191, 14.250623098688914, 14.250623098688914, 14.250623098688914, 14.250623098688914, 14.250623098688914, 16.77832748185191, 16.77832748185191},
        // kd
        {2.557889775486485, 6.3088018536769574, 2.557889775486485, 6.3088018536769574, 1.8144456866367067, 1.8144456866367067, 2.557889775486485, 6.3088018536769574, 2.557889775486485, 6.3088018536769574, 1.8144456866367067, 1.8144456866367067, 2.557889775486485, 1.8144456866367067, 1.8144456866367067, 0.9072228433183533, 0.9072228433183533, 0.9072228433183533, 0.9072228433183533, 0.9072228433183533, 1.0681415022205298, 1.0681415022205298, 0.9072228433183533, 0.9072228433183533, 0.9072228433183533, 0.9072228433183533, 0.9072228433183533, 1.0681415022205298, 1.0681415022205298},
        // torque limit
        {88.0, 139.0, 88.0, 139.0, 50.0, 50.0, 88.0, 139.0, 88.0, 139.0, 50.0, 50.0, 88.0, 50.0, 50.0, 25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0, 25.0, 25.0, 25.0, 25.0, 25.0, 5.0, 5.0},
        // neutral
        {-0.312, 0.0, 0.0, 0.669, -0.363, 0.0, -0.312, 0.0, 0.0, 0.669, -0.363, 0.0, 0.0, 0.0, 0.0, 0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0, 0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0},
        // action scale
        {0.5475464629598067, 0.35066146635877904, 0.5475464629598067, 0.35066146635877904, 0.4385773138982963, 0.4385773138982963, 0.5475464629598067, 0.35066146635877904, 0.5475464629598067, 0.35066146635877904, 0.4385773138982963, 0.4385773138982963, 0.5475464629598067, 0.4385773138982963, 0.4385773138982963, 0.4385773138982963, 0.4385773138982963, 0.4385773138982963, 0.4385773138982963, 0.4385773138982963, 0.07450087032524835, 0.07450087032524835, 0.4385773138982963, 0.4385773138982963, 0.4385773138982963, 0.4385773138982963, 0.4385773138982963, 0.07450087032524835, 0.07450087032524835},
    },
    {
        {0},
        // pelvis
        {0, 2, 3.813, {0.0, 0.0, 0.793},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.0, 0.0, -0.07605},
         {0.01054899832358096, 0.0, 2.099996453890986e-06, 0.0, 0.009308899999999997, 0.0, 2.099996453890986e-06, 0.0, 0.007918401676419036}, 0.0, {0.0, 0.0}},
        // left_hip_pitch_link
        {1, 1, 1.35, {0.0, 0.064452, -0.1027},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.002741, 0.047791, -0.02606},
         {0.0018110048682940755, 3.6800083864406725e-05, -3.440019998574099e-05, 3.680008386440671e-05, 0.0014193029888784387, 0.00017100037109195814, -3.440019998574099e-05, 0.00017100037109195814, 0.0012812021428274852}, 0.010177520041322313, {-2.5307, 2.8798}},
        // left_hip_roll_link
        {2, 0, 1.52, {0.0, 0.052, -0.030465},
         {0.9847439475280368, -0.0, -0.17400964860288382, 0.0, 1.0, -0.0, 0.17400964860288382, 0.0, 0.9847439475280368}, {0.029812, -0.001045, -0.087934},
         {0.0023773001746271857, -3.800166363454896e-06, -0.0003907999895554414, -3.8001663634548886e-06, 0.0024122982252233714, 1.840004621349305e-05, -0.00039079998955544133, 1.8400046213493058e-05, 0.0016595016001494424}, 0.025101925, {-0.5236, 2.9671}},
        // left_hip_yaw_link
        {3, 2, 1.702, {0.025001, 0.0, -0.12412},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {-0.057709, -0.010981, -0.15078},
         {0.005777397107124588, -0.0005411011552619445, -0.0023948037654594324, -0.0005411011552619445, 0.007612401402598431, -0.0007072022504808171, -0.002394803765459433, -0.0007072022504808171, 0.003149001490276982}, 0.010177520041322313, {-2.7576, 2.7576}},
        // left_knee_link
        {4, 1, 1.932, {-0.078273, 0.0021489, -0.17734},
         {0.9847439475280368, 0.0, 0.17400964860288382, 0.0, 1.0, 0.0, -0.17400964860288382, 0.0, 0.9847439475280368}, {0.005457, 0.003964, -0.12074},
         {0.011328992306848156, 4.816650621950432e-05, -4.489745205909342e-05, 4.816650621950438e-05, 0.011276992436821492, -0.000714600248731503, -4.489745205909345e-05, -0.0007146002487315029, 0.001516795256330348}, 0.025101925, {-0.087267, 2.8798}},
        // left_ankle_pitch_link
        {5, 1, 0.074, {0.0, -9.4445e-05, -0.30001},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {-0.007269, 0.0, 0.011137},
         {8.399997150351002e-06, -1.0491607582707729e-21, -2.8999945312820983e-06, -1.0491607582707729e-21, 1.89e-05, 0.0, -2.8999945312820983e-06, 0.0, 1.2600002849649004e-05}, 0.0072194500000000005, {-0.87267, 0.5236}},
        // left_ankle_roll_link
        {6, 0, 0.608, {0.0, 0.0, -0.017558},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.026505, 0.0, -0.016425},
         {0.000223099671363976, 1.9999990824031508e-07, 8.910101168224974e-05, 1.999999082403151e-07, 0.0016161001063722908, -1.0000201701707634e-07, 8.910101168224973e-05, -1.0000201701707608e-07, 0.001666701222263733}, 0.0072194500000000005, {-0.2618, 0.2618}},
        // right_hip_pitch_link
        {1, 1, 1.35, {0.0, -0.064452, -0.1027},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.002741, -0.047791, -0.02606},
         {0.0018110048682940755, -3.6800083864406725e-05, -3.440019998574099e-05, -3.680008386440671e-05, 0.0014193029888784387, -0.00017100037109195814, -3.440019998574099e-05, -0.00017100037109195814, 0.0012812021428274852}, 0.010177520041322313, {-2.5307, 2.8798}},
        // right_hip_roll_link
        {8, 0, 1.52, {0.0, -0.052, -0.030465},
         {0.9847439475280368, -0.0, -0.17400964860288382, 0.0, 1.0, -0.0, 0.17400964860288382, 0.0, 0.9847439475280368}, {0.029812, 0.001045, -0.087934},
         {0.0023773001746271857, 3.800166363454896e-06, -0.0003907999895554414, 3.8001663634548886e-06, 0.0024122982252233714, -1.840004621349305e-05, -0.00039079998955544133, -1.8400046213493058e-05, 0.0016595016001494424}, 0.025101925, {-2.9671, 0.5236}},
        // right_hip_yaw_link
        {9, 2, 1.702, {0.025001, 0.0, -0.12412},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {-0.057709, 0.010981, -0.15078},
         {0.005777397107124588, 0.0005411011552619451, -0.0023948037654594324, 0.0005411011552619453, 0.00761240140259843, 0.0007072022504808168, -0.002394803765459433, 0.0007072022504808168, 0.003149001490276982}, 0.010177520041322313, {-2.7576, 2.7576}},
        // right_knee_link
        {10, 1, 1.932, {-0.078273, -0.0021489, -0.17734},
         {0.9847439475280368, 0.0, 0.17400964860288382, 0.0, 1.0, 0.0, -0.17400964860288382, 0.0, 0.9847439475280368}, {0.005457, -0.003964, -0.12074},
         {0.011329010733745452, -4.823897189546158e-05, 4.489734581881255e-05, -4.8238971895461606e-05, 0.011277010395012138, 0.0007146010460124165, 4.489734581881253e-05, 0.0007146010460124165, 0.001516798871242411}, 0.025101925, {-0.087267, 2.8798}},
        // right_ankle_pitch_link
        {11, 1, 0.074, {0.0, 9.4445e-05, -0.30001},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {-0.007269, 0.0, 0.011137},
         {8.399997150351002e-06, -1.0491607582707729e-21, -2.8999945312820983e-06, -1.0491607582707729e-21, 1.89e-05, 0.0, -2.8999945312820983e-06, 0.0, 1.2600002849649004e-05}, 0.0072194500000000005, {-0.87267, 0.5236}},
        // right_ankle_roll_link
        {12, 0, 0.608, {0.0, 0.0, -0.017558},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.026505, 0.0, -0.016425},
         {0.000223099671363976, -1.9999990824031508e-07, 8.910101168224974e-05, -1.999999082403151e-07, 0.0016161001063722908, 1.0000201701707634e-07, 8.910101168224973e-05, 1.0000201701707608e-07, 0.001666701222263733}, 0.0072194500000000005, {-0.2618, 0.2618}},
        // waist_yaw_link
        {1, 2, 0.214, {0.0, 0.0, 0.0},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.003494, 0.000233, 0.018034},
         {0.00010672975393804549, 2.7028141250584136e-06, -7.631118864456521e-06, 2.7028141250584166e-06, 0.00010421984662697534, -2.0099777371207292e-07, -7.631118864456518e-06, -2.009977737120723e-07, 0.000162500399434979}, 0.010177520041322313, {-2.618, 2.618}},
        // waist_roll_link
        {14, 0, 0.086, {-0.0039635, 0.0, 0.044},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.0, 2.3e-05, 0.0},
         {7.079e-06, 0.0, 0.0, 0.0, 6.339e-06, 0.0, 0.0, 0.0, 8.245e-06}, 0.0072194500000000005, {-0.52, 0.52}},
        // torso_link
        {15, 1, 7.818, {0.0, 0.0, 0.0},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.00203158, 0.000339683, 0.184568},
         {0.12169844316350997, 3.110925663947369e-05, -0.0037422894808516794, 3.110925663947367e-05, 0.10982508111893433, -1.550743394335511e-05, -0.0037422894808516794, -1.550743394335511e-05, 0.027521975717555675}, 0.0072194500000000005, {-0.52, 0.52}},
        // left_shoulder_pitch_link
        {16, 1, 0.718, {0.0039563, 0.10022, 0.24778},
         {0.9999999801369497, 0.00019931407505568427, -3.219720907836137e-10, -0.00019158997642890877, 0.9612461327923458, -0.2756915586031622, -5.4948898509222106e-05, 0.27569155312714855, 0.9612461518856443}, {0.0, 0.035892, -0.011628},
         {0.00042909968491946246, -9.200017830403837e-06, 6.399783509828613e-06, -9.200017830403839e-06, 0.00045300025641321456, 2.2600111071811054e-05, 6.3997835098286425e-06, 2.2600111071811027e-05, 0.00042300005866732353}, 0.0036097250000000003, {-3.0892, 2.6704}},
        // left_shoulder_roll_link
        {17, 0, 0.643, {0.0, 0.038, -0.013831},
         {1.0, -0.0, 0.0, 0.0, 0.9612622916870003, 0.27563527818596906, -0.0, -0.27563527818596906, 0.9612622916870003}, {-0.000227, 0.00727, -0.063243},
         {0.0006176996150304665, -1.0000822400442197e-06, 8.699999981031639e-06, -1.0000822400442205e-06, 0.0006911998322671005, -5.300323715449428e-06, 8.699999981031639e-06, -5.300323715449426e-06, 0.00038939955270243283}, 0.0036097250000000003, {-1.5882, 2.2515}},
        // left_shoulder_yaw_link
        {18, 2, 0.734, {0.0, 0.00624, -0.1032},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.010773, -0.002949, -0.072009},
         {0.0009988038874856958, 7.899710029146823e-06, 0.00014120079581610167, 7.899710029146831e-06, 0.0010604967120099711, -2.8599928372976495e-05, 0.00014120079581610165, -2.8599928372976488e-05, 0.0004354004005043336}, 0.0036097250000000003, {-2.618, 2.618}},
        // left_elbow_link
        {19, 1, 0.6, {0.015783, 0.0, -0.080518},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.064956, 0.004454, -0.010062},
         {0.000289099621323624, 6.530015225215018e-05, 1.7200109023096667e-05, 6.530015225215018e-05, 0.0004151999739863405, -5.600087685876818e-06, 1.720010902309666e-05, -5.600087685876811e-06, 0.0004197004046900353}, 0.0036097250000000003, {-1.0472, 2.0944}},
        // left_wrist_roll_link
        {20, 0, 0.085445, {0.1, 0.00188791, -0.01},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.0171394, 0.000537591, 4.8864e-07},
         {4.821544985875471e-05, -4.245137186478679e-06, 5.107507839029361e-09, -4.245137186478676e-06, 3.7228955460963715e-05, -1.231213285135999e-09, 5.107507839029357e-09, -1.2312132851359984e-09, 5.4821094680281596e-05}, 0.0036097250000000003, {-1.97222, 1.97222}},
        // left_wrist_pitch_link
        {21, 1, 0.48405, {0.038, 0.0, 0.0},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.0229999, -0.00111685, -0.00111658},
         {0.00016579650778954862, -1.2312044668400504e-05, 1.2316958617843388e-05, -1.2312044668400504e-05, 0.00042954054547268374, 8.142487319394535e-07, 1.2316958617843388e-05, 8.142487319394528e-07, 0.00042953694673776745}, 0.00425, {-1.61443, 1.61443}},
        // left_wrist_yaw_link
        {22, 2, 0.254576, {0.046, 0.0, 0.0},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.0708244, 0.000191745, 0.00161742},
         {0.00015044482567678065, 3.76028906923217e-05, -2.9544671916392125e-06, 3.76028906923217e-05, 0.0006431136503134293, 3.775451849997671e-06, -2.9544671916392125e-06, 3.775451849997671e-06, 0.0005601135240097895}, 0.00425, {-1.61443, 1.61443}},
        // right_shoulder_pitch_link
        {16, 1, 0.718, {0.0039563, -0.10021, 0.24778},
         {0.9999999801369497, -0.00019931407505568427, -3.219720907836137e-10, 0.00019158997642890877, 0.9612461327923458, 0.2756915586031622, -5.4948898509222106e-05, -0.27569155312714855, 0.9612461518856443}, {0.0, -0.035892, -0.011628},
         {0.00042909968491946246, 9.200017830403837e-06, 6.399783509828613e-06, 9.200017830403839e-06, 0.00045300025641321456, -2.2600111071811054e-05, 6.399783509828615e-06, -2.2600111071811054e-05, 0.00042300005866732353}, 0.0036097250000000003, {-3.0892, 2.6704}},
        // right_shoulder_roll_link
        {24, 0, 0.643, {0.0, -0.038, -0.013831},
         {1.0, 0.0, 0.0, 0.0, 0.9612622916870003, -0.27563527818596906, 0.0, 0.27563527818596906, 0.9612622916870003}, {-0.000227, -0.00727, -0.063243},
         {0.0006176996150304665, 1.0000822400442925e-06, 8.699999981031637e-06, 1.0000822400442947e-06, 0.0006911998322671005, 5.300323715449427e-06, 8.699999981031637e-06, 5.300323715449427e-06, 0.00038939955270243294}, 0.0036097250000000003, {-2.2515, 1.5882}},
        // right_shoulder_yaw_link
        {25, 2, 0.734, {0.0, -0.00624, -0.1032},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.010773, 0.002949, -0.072009},
         {0.0009988038874856958, -7.899710029146708e-06, 0.00014120079581610167, -7.899710029146713e-06, 0.0010604967120099711, 2.8599928372976508e-05, 0.00014120079581610165, 2.85999283729765e-05, 0.0004354004005043336}, 0.0036097250000000003, {-2.618, 2.618}},
        // right_elbow_link
        {26, 1, 0.6, {0.015783, 0.0, -0.080518},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.064956, -0.004454, -0.010062},
         {0.00028909962132362386, -6.530015225215014e-05, 1.720010902309663e-05, -6.530015225215011e-05, 0.0004151999739863403, 5.600087685876803e-06, 1.7200109023096623e-05, 5.600087685876806e-06, 0.00041970040469003513}, 0.0036097250000000003, {-1.0472, 2.0944}},
        // right_wrist_roll_link
        {27, 0, 0.085445, {0.1, -0.00188791, -0.01},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.0171394, -0.000537591, 4.8864e-07},
         {4.821544985875471e-05, 4.245137186478677e-06, 5.10750783902904e-09, 4.245137186478676e-06, 3.7228955460963715e-05, 1.231213285136939e-09, 5.107507839029036e-09, 1.2312132851369416e-09, 5.4821094680281596e-05}, 0.0036097250000000003, {-1.97222, 1.97222}},
        // right_wrist_pitch_link
        {28, 1, 0.48405, {0.038, 0.0, 0.0},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.0229999, 0.00111685, -0.00111658},
         {0.00016579650778954862, 1.2312044668400514e-05, 1.2316958617843378e-05, 1.2312044668400514e-05, 0.0004295405454726838, -8.142487319394262e-07, 1.2316958617843378e-05, -8.142487319394255e-07, 0.00042953694673776745}, 0.00425, {-1.61443, 1.61443}},
        // right_wrist_yaw_link
        {29, 2, 0.254576, {0.046, 0.0, 0.0},
         {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {0.0708244, -0.000191745, 0.00161742},
         {0.00015044482567678062, -3.7602890692321666e-05, -2.9544671916392176e-06, -3.760289069232166e-05, 0.0006431136503134293, -3.775451849997688e-06, -2.9544671916392176e-06, -3.775451849997688e-06, 0.0005601135240097895}, 0.00425, {-1.61443, 1.61443}},
    },
    33.341142000000005
};

/* Fixed settings. Unspecified entries use their local defaults. */
static const Params tracking = {{
    [1] = 0.7793866, [2] = 0.411132, [3] = 0.6376954, [4] = 0.0046188,
    [5] = 1.3158425, [6] = 0.55, [7] = 0.2425255, [8] = 0.4969332,
    [9] = 0.9222472, [10] = 17.139825, [11] = 79.270275, [12] = 0.7763184,
    [13] = 36.321395, [14] = 156.4717, [15] = 1.050636, [16] = 0.6124272,
    [17] = 0.5056022, [18] = 0.0037495, [19] = 0.0241093, [20] = 0.0063521,
    [21] = 0.0415492, [22] = 0.0227635, [23] = 0.0057324, [24] = 0.0240662,
    [25] = 0.0023552, [26] = 0.0018449, [27] = 0.0009657, [28] = 0.0005745,
    [29] = 0.0002571, [30] = 0.00289, [31] = 0.0002619, [32] = -0.6379591,
    [33] = 0.5135794, [34] = 0.3955525, [35] = 0.0105114, [36] = 0.6169794,
    [37] = 1.443978, [38] = 0.750391, [39] = 1.1128365, [40] = 0.7610572,
    [41] = 0.6391399, [42] = 0.7588627, [43] = 0.810068, [44] = 0.5725562,
    [45] = 0.6759007, [46] = 0.6184676, [47] = 1.2877065, [48] = 1.5296295,
    [49] = 0.9280313, [50] = 1.6101345, [51] = 1.674786, [52] = 1.0644254,
    [53] = 0.6778415, [54] = 1.955201, [55] = 1.50482, [56] = 0.7446219,
    [57] = 0.7036267, [58] = 0.001188, [59] = 1.0, [60] = 0.417,
    [61] = 0.0068936, [62] = 0.4358735, [63] = 0.006, [64] = 0.6712165,
    [65] = 0.2410338, [66] = 0.2933782, [67] = 0.055, [68] = 0.2336991,
    [69] = 1.0, [70] = 0.189146, [71] = 0.2182242, [72] = 0.1890819,
    [73] = 0.2023846, [74] = 0.2160167, [75] = 0.2929902, [76] = 0.1155546,
    [77] = -0.1393093, [79] = 0.6890044, [80] = 0.5267306, [81] = 0.09,
    [82] = 0.81, [83] = 0.85, [84] = 0.5034433, [85] = -0.1037419,
    [86] = 0.0588272, [99] = 0.63, [100] = 0.57, [101] = 0.38,
    [102] = 0.38, [103] = 0.42, [108] = 0.76, [109] = 0.065,
    [127] = 432.0, [159] = 3.0, [160] = 0.87, [161] = 0.74,
    [162] = 0.89, [163] = 0.76, [166] = 0.62,
}};

/* Public C interface --------------------------------------------------- */
G1_API int g1_bytes(void) { return (int)sizeof(Memory); }
G1_API void g1_reset(Memory *memory) { memset(memory, 0, sizeof(*memory)); }
G1_API void g1_scale(double *neutral, double *scale) {
    memcpy(neutral, unitree_g1.motor.neutral, NJ*sizeof(double));
    memcpy(scale, unitree_g1.motor.scale, NJ*sizeof(double));
}
G1_API int g1_step(Memory *memory, const double *input, double *target) {
    Observation observation;
    double scratch[32] = {0};
    memcpy(&observation, input, sizeof(observation));
    policy(436, &tracking, memory, &unitree_g1, &observation, target, scratch);
    DO(i, NJ) if (!isfinite(target[i])) return 1;
    return 0;
}
