/* kernel/model_blob.S - embeds the default GGUF model into the kernel image.
 * The Makefile stages the file as $(BUILD)/embedded.gguf (empty when built
 * with EMBED=none, in which case a multiboot module must supply the model). */
        .section .model, "a"
        .balign 4096
        .globl model_blob_start, model_blob_end
model_blob_start:
        .incbin "embedded.gguf"
model_blob_end:
        .byte 0

        .section .note.GNU-stack, "", @progbits
