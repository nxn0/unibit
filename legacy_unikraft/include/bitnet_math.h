#ifndef BITNET_MATH_H
#define BITNET_MATH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

float bn_fabsf(float x);
float bn_sqrtf(float x);
float bn_floorf(float x);
float bn_roundf(float x);
float bn_expf(float x);
float bn_sinf(float x);
float bn_cosf(float x);
float bn_powf(float base, float exp);

#ifdef __cplusplus
}
#endif

#endif /* BITNET_MATH_H */
