#include <stdint.h>
#include <stdbool.h>

void clean(int64_t const n, double const *__restrict__ x, double *__restrict__ y, double const a)
{
  for (int64_t i = 0; i <= -1 + n; ++i)
    y[i] = a * x[i] + y[i];
}
