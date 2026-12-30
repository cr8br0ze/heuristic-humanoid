/* 50 Hz evaluator. Only the observation crosses the controller boundary.
 * The simulator, reference states and reward accumulator stay here.
 * A nonzero terminal bit marks height (1), tilt (2), or both (3).
 */
#include <math.h>
#include <mujoco/mujoco.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
#define DO(i, n) for (int i = 0; i < (n); i++)
#define D3(i) DO(i, 3)
#define NJ 29
#define NV 35
#define NQ 36
#define B 14
#define DT .02
#define G 9.81
#define HORIZON 46
static const int links[B] = {1, 3, 5, 7, 9, 11, 13, 16, 18, 20, 23, 25, 27, 30};
static inline double sq(double x) { return x * x; }
static inline double lo(double a, double b) { return a < b ? a : b; }
static inline double hi(double a, double b) { return a > b ? a : b; }
static inline double clip(double x, double l, double u) { return lo(hi(x, l), u); }
static inline double sym(double x, double b) { return clip(x, -b, b); }
static inline double ramp(double x, double a, double b) { return clip((x - a) / (b - a), 0, 1); }
static inline double hypot2(const double *x) { return sqrt(sq(x[0]) + sq(x[1])); }
static inline double norm2(const double *x) { return sq(x[0]) + sq(x[1]) + sq(x[2]); }
static inline double dot3(const double *x, const double *y) {
    return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
}
static inline double dist2(const double *x, const double *y) {
    return sq(x[0] - y[0]) + sq(x[1] - y[1]) + sq(x[2] - y[2]);
}
static inline void rot(double *y, const double *R, const double *x) {
    D3(i) y[i] = dot3(R + 3 * i, x);
}
static inline void unrot(double *y, const double *R, const double *x) {
    D3(i) y[i] = R[i] * x[0] + R[3 + i] * x[1] + R[6 + i] * x[2];
}
static inline void plus(double *y, const double *a, const double *b) { D3(i) y[i] = a[i] + b[i]; }
static inline void minus(double *y, const double *a, const double *b) { D3(i) y[i] = a[i] - b[i]; }
static inline void cross(double *y, const double *a, const double *b) {
    double p = a[1] * b[2] - a[2] * b[1], q = a[2] * b[0] - a[0] * b[2],
           r = a[0] * b[1] - a[1] * b[0];
    y[0] = p;
    y[1] = q;
    y[2] = r;
}
static inline void yawrot(double *y, double c, double s, const double *x) {
    double a = c * x[0] - s * x[1], b = s * x[0] + c * x[1];
    y[0] = a;
    y[1] = b;
    y[2] = x[2];
}
static inline void copy3(double *x, const double *y) { memcpy(x, y, 3 * sizeof(double)); }
typedef struct {
    double p[3], R[9], v[3], w[3];
} Link;
typedef struct {
    Link bodies[B];
    double com[3], cv[3], moment[3];
    const double *q, *v;
} Frame;
typedef struct {
    double kp[NJ], kd[NJ], limit[NJ], neutral[NJ], scale[NJ];
} Motor;
typedef struct {
    double pos[NJ], vel[NJ], dp[3], rot[6];
} Goal;
typedef struct {
    double q[NJ], v[NJ], omega[3], gravity[3], last[NJ];
    Goal goal[10];
} Observation;
_Static_assert(sizeof(Observation) == (93 + 670) * sizeof(double), "actor width");
static inline void lefttrans(double *y, const double *A, const double *R) {
    D3(i) D3(j) y[i * 3 + j] = A[i] * R[j] + A[i + 3] * R[j + 3] + A[i + 6] * R[j + 6];
}
static inline void fk(const mjModel *m, mjData *d) {
    mj_kinematics(m, d);
    mj_comPos(m, d);
    mj_comVel(m, d);
}
static inline void pointvel(const mjData *d, int id, const double *x, double *v) {
    const double *sp = d->cvel + 6 * id;
    double rd[3];
    minus(rd, x, d->subtree_com + 3);
    cross(v, sp, rd);
    plus(v, v, sp + 3);
}
static inline void getbody(Link *f, const mjData *d, int id) {
    copy3(f->p, d->xpos + 3 * id);
    memcpy(f->R, d->xmat + 9 * id, 9 * sizeof(double));
    pointvel(d, id, f->p, f->v);
    copy3(f->w, d->cvel + 6 * id);
}
static inline void frame(Frame *f, const mjModel *m, mjData *d, const double *q, const double *v) {
    memcpy(d->qpos, q, sizeof(double) * NQ);
    memcpy(d->qvel, v, sizeof(double) * NV);
    fk(m, d);
    mj_subtreeVel(m, d);
    f->q = q;
    f->v = v;
    DO(i, B) getbody(&f->bodies[i], d, links[i]);
    copy3(f->com, d->subtree_com + 3);
    copy3(f->cv, d->subtree_linvel + 3);
    copy3(f->moment, d->subtree_angmom + 3);
}
static inline void motors(Motor *s, const mjModel *m, const double *neutral) {
    DO(i, NJ) {
        s->kp[i] = m->actuator_gainprm[i * mjNGAIN];
        s->kd[i] = -m->actuator_biasprm[i * mjNBIAS + 2];
        s->limit[i] = m->actuator_forcerange[i * 2 + 1];
        s->scale[i] = .25 * s->limit[i] / s->kp[i];
        s->neutral[i] = neutral[i];
    }
}
// Goal positions live in the first reference frame. Only orientations are robot-relative.
static void observe(Observation *o, const Motor *u, const mjData *d, const Frame *f, int n,
                    const double *prev) {
    const double *R = d->xmat + 9;
    DO(j, NJ) {
        o->q[j] = d->qpos[7 + j] - u->neutral[j];
        o->v[j] = d->qvel[6 + j];
        o->last[j] = prev[j];
    }
    copy3(o->omega, d->qvel + 3);
    D3(j) o->gravity[j] = -R[6 + j];
    const Link *first = f[1].bodies;
    DO(k, 10) {
        Goal *target = o->goal + k;
        const Frame *r = f + (1 + 5 * k < n ? 1 + 5 * k : n);
        const Link *t = r->bodies;
        memcpy(target->pos, r->q + 7, sizeof(double) * NJ);
        memcpy(target->vel, r->v + 6, sizeof(double) * NJ);
        double dp[3], Q[9];
        minus(dp, t->p, first->p);
        unrot(target->dp, first->R, dp);
        lefttrans(Q, R, t->R);
        D3(j) DO(a, 2) target->rot[2 * j + a] = Q[3 * j + a];
    }
}
// Recycled slots have a zeroed state before each motion, identical to g1_reset.
typedef struct {
    double state[847];
} Memory;
typedef int (*StepFn)(void *, const double *, double *);
static StepFn release_step;
EXPORT int bind_actor(StepFn f, int bytes) {
    if (!f || bytes != (int)sizeof(Memory))
        return 0;
    release_step = f;
    return 1;
}

/* Mean squared errors over 14 links after yaw and horizontal alignment.
 * The root errors retain global drift. Normalize by the full planned
 * duration, including the unplayed suffix after any termination.
 */
#define NACC 20
typedef struct {
    double x[NACC];
} Score;
static inline double angle2(const double *R, const double *S) {
    double t = 0;
    DO(j, 9) t += R[j] * S[j];
    return sq(acos(sym(.5 * (t - 1), 1)));
}
static inline int score_step(const mjModel *m, const mjData *d, const Motor *u, const Frame *r,
                             double *prev, Score *acc) {
    const double *R = d->xmat + 9;
    const Link *base = r->bodies;
    const double *root = d->qpos;
    double x = dot3(R, base->R), y = dot3(R + 3, base->R);
    double ih = 1 / sqrt(hi(1.e-30, x * x + y * y)), c = x * ih, s = y * ih;
    double errp = 0, errR = 0, errv = 0, errw = 0, errg = 0, hands = 0, feet = 0;
    DO(i, B) {
        const Link *f = r->bodies + i;
        Link a;
        getbody(&a, d, links[i]);
        double dp[3], tp[3], tR[9], tv[3], tw[3];
        minus(dp, f->p, base->p);
        yawrot(tp, c, s, dp);
        tp[0] += root[0];
        tp[1] += root[1];
        tp[2] += base->p[2];
        D3(k) {
            tR[k] = c * f->R[k] - s * f->R[k + 3];
            tR[k + 3] = s * f->R[k] + c * f->R[k + 3];
            tR[k + 6] = f->R[k + 6];
        }
        yawrot(tv, c, s, f->v);
        yawrot(tw, c, s, f->w);
        errp += dist2(a.p, tp);
        errR += angle2(a.R, tR);
        errv += dist2(a.v, tv);
        errw += dist2(a.w, tw);
        double ge = dist2(a.p, f->p);
        errg += ge;
        if (i == 3 || i == 6)
            feet += ge;
        if (i == 10 || i == 13)
            hands += ge;
    }
    errp /= B;
    errR /= B;
    errv /= B;
    errw /= B;
    errg /= B;
    double rp = dist2(root, base->p), rr = angle2(R, base->R);
    double rate = 0, exc = 0;
    DO(i, NJ) {
        double a = (d->ctrl[i] - u->neutral[i]) / u->scale[i];
        rate += sq(a - prev[i]);
        prev[i] = a;
        const double *lim = m->jnt_range + 2 * (i + 1);
        exc += hi(0, fabs(d->qpos[7 + i] - .5 * (lim[0] + lim[1])) - .45 * (lim[1] - lim[0]));
    }
    const double pe = exp(-errp / .09), ae = exp(-errR / .16), ve = exp(-errv),
                 we = exp(-errw / sq(3.14));
    double tr = pe + ae + ve + we + .5 * exp(-rp / .09) + .5 * exp(-rr / .16);
    double z = fabs(root[2] - base->p[2]), tilt = fabs(R[8] - base->R[8]);
    double *o = acc->x;
    o[0] += DT * (tr - .1 * rate - 2 * exc);
    o[1] += 1;
    o[2] += errp;
    o[3] += errR;
    o[4] += errv;
    o[5] += errw;
    o[6] += rp;
    o[7] += rr;
    o[8] += rate;
    o[9] += exc;
    o[10] += errg;
    o[11] += hands * .5;
    o[12] += feet * .5;
    o[13] = hi(o[13], z);
    o[14] = hi(o[14], tilt);
    o[15] += tr;
    o[16] += pe;
    o[17] += ae;
    o[18] += ve;
    o[19] += we;
    return (z > .25) + 2 * (tilt > .8);
}
typedef struct {
    Memory memory;
    Score a;
    double prev[NJ], targets[NJ];
    int nstep, failed;
} Bundle;
EXPORT int bundle_size() { return sizeof(Bundle); }
EXPORT int forward_batch(const mjModel *m, mjData *d, mjData *ref, const double *neutral,
                         Bundle *world, int begin, int end, const int64_t *starts,
                         const int *limits, const float *positions, const float *velocity,
                         float *controls, double *out) {
    Motor motor;
    motors(&motor, m, neutral);
    Frame refs[47];
    for (int i = begin; i < end; i++) {
        Bundle *w = &world[i];
        if (w->failed || w->nstep >= limits[i])
            continue;
        int t = w->nstep;
        const double *a = (const double *)(uintptr_t)starts[2 * i] + t * NQ;
        const double *b = (const double *)(uintptr_t)starts[2 * i + 1] + t * NV;

        DO(k, NQ) d->qpos[k] = positions[i * NQ + k];
        DO(k, NV) d->qvel[k] = velocity[i * NV + k];
        mju_normalize4(d->qpos + 3);
        fk(m, d);
        if (t) {
            frame(refs, m, ref, a, b);
            memcpy(d->ctrl, w->targets, sizeof(w->targets));
            w->failed = score_step(m, d, &motor, refs, w->prev, &w->a);
            if (t == limits[i] - 1 || w->failed) {
                int count = limits[i] - 1;
                const double *s = w->a.x;
                double *y = out + (8 + NACC) * i;
                memcpy(y + 8, s, sizeof(w->a.x));

                y[0] = w->failed;
                y[1] = s[0] / (.1 * count);
                y[2] = s[1] / count;
                y[3] = s[2] / s[1];
                y[4] = s[6] / s[1];
                y[5] = s[1];
                y[6] = s[13];
                y[7] = s[14];
                w->nstep = limits[i];
                continue;
            }
        }
        int available = limits[i] - 1 - t;
        if (available > 46)
            available = 46;
        DO(k, 10) {
            int j = 1 + 5 * k;
            if (j > available)
                j = available;
            Frame *f = refs + j;
            f->q = a + j * NQ;
            f->v = b + j * NV;
            copy3(f->bodies->p, f->q);
            mju_quat2Mat(f->bodies->R, f->q + 3);
        }
        Observation o;
        observe(&o, &motor, d, refs, available, w->prev);
        /* The controller receives exactly 763 doubles. */
        if (!release_step || release_step(&w->memory, (const double *)&o, w->targets))
            return -2;
        DO(k, NJ) {
            if (!isfinite(w->targets[k]) || fabs(w->targets[k]) > 1e4)
                return -1;
            controls[i * NJ + k] = (float)w->targets[k];
            w->targets[k] = controls[i * NJ + k];
        }
        w->nstep = t + 1;
    }
    return 0;
}
