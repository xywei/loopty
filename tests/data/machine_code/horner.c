#include <stdint.h>
#include <stdbool.h>

void horner(int64_t const n, double const *__restrict__ c, double const *__restrict__ x, double *__restrict__ y)
{
  for (int64_t i = 0; i <= -1 + n; ++i)
    y[i] = ((((((((((((((((((c[0] * x[i] + c[1]) * x[i] + c[2]) * x[i] + c[3]) * x[i] + c[4]) * x[i] + c[5]) * x[i] + c[6]) * x[i] + c[7]) * x[i] + c[8]) * x[i] + c[9]) * x[i] + c[10]) * x[i] + c[11]) * x[i] + c[12]) * x[i] + c[13]) * x[i] + c[14]) * x[i] + c[15]) * x[i] + c[16]) * x[i] + c[17]) * x[i] + c[18]) * x[i] + c[19];
}
