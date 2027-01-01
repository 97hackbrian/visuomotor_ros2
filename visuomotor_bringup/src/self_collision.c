/* The inner loops of self_collision.py (CollisionModel.near and .slope), which gives the same numbers without this library, only slower. In the bridge every numpy call hands the turn over to the other
   Python threads, and a cycle of half a millisecond could wait for 25; from here there is only one turn to wait for. Built by CMakeLists.txt; tests/test_self_collision.py compares both. */
#include <math.h>

typedef struct {
  const float *v;      /* distance (m) at the nodes of the grid, the last axis runs fastest */
  const int *n;        /* nodes along each axis */
  const double *lo;    /* first node, in the frame of the link */
  double step, edge;   /* spacing; value outside the grid */
} Field;

/* Trilinear interpolation; with g, its gradient too. */
static double value(const Field *f, const double x[3], double *g) {
  int i[3];
  double t[3];
  for (int k = 0; k < 3; ++k) {
    const double u = (x[k] - f->lo[k]) / f->step;
    if (!(u >= 0.0 && u < f->n[k] - 1.001)) {
      if (g) g[0] = g[1] = g[2] = 0.0;
      return f->edge;
    }
    i[k] = (int)u;
    t[k] = u - i[k];
  }
  const int dz = 1, dy = f->n[2], dx = f->n[1] * f->n[2];
  const float *c = f->v + i[0] * dx + i[1] * dy + i[2];
  double a[2][2];
  for (int p = 0; p < 2; ++p)
    for (int q = 0; q < 2; ++q) a[p][q] = c[p * dx + q * dy] + (c[p * dx + q * dy + dz] - (double)c[p * dx + q * dy]) * t[2];
  const double b0 = a[0][0] + (a[0][1] - a[0][0]) * t[1], b1 = a[1][0] + (a[1][1] - a[1][0]) * t[1];
  if (g) {
    double z[2][2];
    for (int p = 0; p < 2; ++p)
      for (int q = 0; q < 2; ++q) z[p][q] = c[p * dx + q * dy + dz] - (double)c[p * dx + q * dy];
    const double z0 = z[0][0] + (z[0][1] - z[0][0]) * t[1], z1 = z[1][0] + (z[1][1] - z[1][0]) * t[1];
    const double y0 = a[0][1] - a[0][0], y1 = a[1][1] - a[1][0];
    g[0] = (b1 - b0) / f->step;
    g[1] = (y0 + (y1 - y0) * t[0]) / f->step;
    g[2] = (z0 + (z1 - z0) * t[0]) / f->step;
  }
  return b0 + (b1 - b0) * t[0];
}

static void place(const double *M, const double *p, double x[3]) {
  for (int k = 0; k < 3; ++k) x[k] = M[4 * k] * p[0] + M[4 * k + 1] * p[1] + M[4 * k + 2] * p[2] + M[4 * k + 3];
}

static void try_group(const Field *f, const double *M, const double *points, int size, double *best, double *at) {
  double x[3];
  for (int j = 0; j < size; ++j) {
    place(M, points + 3 * j, x);
    const double d = value(f, x, 0);
    if (d < *best) {
      *best = d;
      at[0] = x[0], at[1] = x[1], at[2] = x[2];
    }
  }
}

/* For each part (groups slices[k] to slices[k + 1]), its closest point to the link and how far it is; 1e9 if it is not closer than top. M: pose of the parts in the frame of the link (3 x 4).
   Each group of points lies in a ball: it cannot be closer than the centre of the ball minus its radius. work: room for one number per group. */
void sc_near(const float *v, const int *n, const double *lo, double step, double edge, const double *M, const double *centres, const double *radii, const double *groups, int size, const int *slices,
             int parts, double top, double *work, double *best, double *at) {
  const Field f = {v, n, lo, step, edge};
  for (int k = 0; k < parts; ++k) {
    int first = slices[k];
    best[k] = 1e9;
    for (int g = slices[k]; g < slices[k + 1]; ++g) {
      double x[3];
      place(M, centres + 3 * g, x);
      work[g] = value(&f, x, 0) - radii[g];
      if (work[g] < work[first]) first = g;
    }
    if (!(work[first] < top)) continue;
    try_group(&f, M, groups + 3 * size * first, size, best + k, at + 3 * k);
    for (int g = slices[k]; g < slices[k + 1]; ++g)
      if (g != first && work[g] < best[k] && work[g] < top) try_group(&f, M, groups + 3 * size * g, size, best + k, at + 3 * k);
  }
}

double sc_value(const float *v, const int *n, const double *lo, double step, double edge, const double *x, double *g) {
  const Field f = {v, n, lo, step, edge};
  return value(&f, x, g);
}
