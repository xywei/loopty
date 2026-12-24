#include <stdint.h>
#include <stdbool.h>
#include <math.h>

void calls_exp(int64_t const n, double const *__restrict__ x, double *__restrict__ y)
{
  for (int64_t i = 0; i <= -1 + n; ++i)
    y[i] = exp(-1.0 * x[i]);
}
