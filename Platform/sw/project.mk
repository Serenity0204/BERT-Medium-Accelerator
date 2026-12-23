# Select a bundled model from MODEL_DIR and its model profile.
MODEL_DIR := models
# original model graph with no fusion applied
# MODEL_FILE := bert_medium_int8.tflite
MODEL_FILE := bert_npu.tflite
MODEL_PROFILE := bert_stream_fe
# Common bring-up knobs.
TENSOR_ARENA_SIZE := 8000000

# No small-data sections: the linker script does not place .sbss inside the range
# that crt0 clears, so zero-initialized variables there would start out undefined.
override ARCH_FLAGS := -march=rv32im -mabi=ilp32 -mcmodel=medany -msmall-data-limit=0

# Embedded toolchain prefix.
TARGET_PREFIX := riscv64-unknown-elf

# Use software Cfu() fallback instead of CUSTOM-0 instructions.
USE_SOFTWARE_CFU := 0

# Add local source files or preprocessor definitions when needed.
# APP_EXTRA_SRCS += project/my_extra_file.cc
# APP_DEFINES += -DMY_FLAG=1
