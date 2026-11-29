// ============================================================================
// os_constants.inc — Bare-metal AArch64 OS constants (QEMU virt)
// ============================================================================

// --- PL011 UART0 (0x09000000) ---
.equ UART_BASE,         0x09000000
.equ UART_DR,           0x00
.equ UART_FR,           0x18
.equ UART_IBRD,         0x24
.equ UART_FBRD,         0x28
.equ UART_LCRH,         0x2C
.equ UART_CR,           0x30
.equ UART_IMSC,         0x38
.equ UART_FR_TXFF,      0x20
.equ UART_FR_RXFE,      0x10

// --- QEMU virt syscon (poweroff) ---
.equ SYSCON_BASE,       0x09000010
.equ SYSCON_POWEROFF,   0x5555

// --- PSCI ---
.equ PSCI_SYSTEM_OFF,   0x84000008

// --- SMP / Stack sizing ---
.equ OS_MAX_CPUS,       64
.equ BSP_STACK_SIZE,    65536
.equ CMDLINE_BUF_SIZE,  1024
.equ LINE_BUF_SIZE,     1024
