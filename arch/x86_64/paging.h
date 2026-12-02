/* arch/x86_64/paging.h - memory types for device memory */
#ifndef UNIBIT_PAGING_H
#define UNIBIT_PAGING_H

#include <stdint.h>

enum { MEM_WB = 0, MEM_UC = 1, MEM_WC = 2 };

/* set the memory type of the 2 MiB pages covering [phys, phys+len), mapping
 * them (identity) first if they lie outside the boot map; 0 on success */
int page_set_type(uint64_t phys, uint64_t len, int type);

#endif
