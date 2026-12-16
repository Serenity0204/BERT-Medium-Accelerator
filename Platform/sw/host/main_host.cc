// x86 test build entry: runs the same TFLM verification as menu key 't'.
#include <stdio.h>

#include <stdlib.h>
#include "tflm_runner.h"
#include "npu_selftest.h"

extern "C" void npu_emu_report(void);

int main()
{
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (getenv("NPU_SELFTEST")) npu_selftest();
    else tflm_run_inference();
    npu_emu_report();
    return 0;
}

#include "runtime.h"
char uart_getc(void) { return static_cast<char>(getchar()); }
void uart_putc(char c) { putchar(c); }
