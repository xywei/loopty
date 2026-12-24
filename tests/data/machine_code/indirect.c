#include <stdint.h>
#include <stdbool.h>

void indirect(int64_t const n, double const *__restrict__ x, int32_t const *__restrict__ p, double *__restrict__ y)
{
  for (int64_t i = 0; i <= -1 + n; ++i)
    y[i] = x[p[i]] * x[p[i]] + 1.0;
}
