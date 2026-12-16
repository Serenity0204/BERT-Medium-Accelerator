    .section .rodata
    .balign 16
    .global g_model
g_model:
    .incbin MODEL_PATH
g_model_end:
    .balign 4
    .global g_model_len
g_model_len:
    .long g_model_end - g_model
    .section .note.GNU-stack,"",@progbits
