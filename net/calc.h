/* net/calc.h - tiny calculator for arithmetic the model tries to "search" */
#ifndef UNIBIT_CALC_H
#define UNIBIT_CALC_H

/* evaluates e.g. "15 * 4", "(2+3)^2", "12 times 12", "sqrt 2"; returns 1 and
 * the value if the whole string is arithmetic, 0 otherwise */
int calc_eval(const char *expr, double *out);

#endif
