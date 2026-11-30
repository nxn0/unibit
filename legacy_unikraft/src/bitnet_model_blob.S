/*
 * Embeds the quantized BitNet b1.58 I2_S model binary directly into the
 * Unikraft kernel .rodata section so the LLM itself lives inside the kernel.
 */
.section .rodata
.align 16

.global bitnet_model_blob_start
bitnet_model_blob_start:
    .incbin "assets/bitnet_model.bin"

.global bitnet_model_blob_end
bitnet_model_blob_end:

.section .note.GNU-stack,"",@progbits
