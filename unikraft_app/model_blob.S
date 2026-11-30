/* Embeds the trained TinyStories BitNet GGUF (models/tiny/tiny.gguf). */
        .section .rodata.unibit_model, "a"
        .balign 4096
        .globl model_blob_start, model_blob_end
model_blob_start:
        .incbin "tiny.gguf"
model_blob_end:
        .byte 0

        .section .note.GNU-stack, "", @progbits
