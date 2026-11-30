/* kernel/mem.h - physical memory map + deterministic bump allocator */
#ifndef UNIBIT_MEM_H
#define UNIBIT_MEM_H

#include <stdint.h>
#include <stddef.h>

#define MEM_MAX_RANGES 64

void   mem_add_free(uint64_t base, uint64_t len);     /* from boot memory map */
void   mem_reserve(uint64_t base, uint64_t len);      /* kernel, modules, mbi */
void   mem_finalize(uint64_t mapped_limit);           /* clip to identity map */

/* page-aligned (or `align`-aligned) bump allocation; zero-filled; never freed */
void  *bump_alloc(size_t size, size_t align);
/* same, but NOT zero-filled: only for buffers fully written before being read
 * (KV cache rows, the int8 LM head, AP stacks).  Real RAM is not zero. */
void  *bump_alloc_raw(size_t size, size_t align);

/* mark/release: the chat KV-cache + scratch live above a mark so /clear can
 * roll the allocator back deterministically */
typedef struct { int range; uint64_t off; } bump_mark_t;
bump_mark_t bump_mark(void);
void        bump_release(bump_mark_t m);

uint64_t mem_total_free(void);
uint64_t mem_used(void);
void     mem_dump(void);

#endif
