#include <stdint.h>
#include <stdbool.h>

void dot(int64_t const n, double const *__restrict__ x, double const *__restrict__ y, double *__restrict__ s)
{
  double acc_j;

  {
    int64_t const i = 0;

    acc_j = (double) (0.0);
    for (int64_t j = 0; j <= -1 + n; ++j)
      acc_j = acc_j + x[j] * y[j];
    s[0] = acc_j;
  }
}
