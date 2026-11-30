/* kernel/agent.h - interactive User -> Agent conversational loop */
#ifndef UNIBIT_AGENT_H
#define UNIBIT_AGENT_H

#include <stddef.h>
#include <stdint.h>

void agent_run(const uint8_t *gguf, size_t size);
const char *kcmdline_get(const char *key, char *out, int max);

#endif
