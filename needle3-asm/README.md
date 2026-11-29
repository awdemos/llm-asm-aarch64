# needle3-asm — MOVED

This project now lives at **https://github.com/awdemos/needle3-asm**
(extracted with full history via `git subtree split`).

A from-scratch AArch64 (NEON) inference engine for Cactus Compute Needle 3:
full forward pass + KV-cached greedy decode + confidence head in one
no-libc binary, verified token-for-token against the JAX reference, with a
QEMU bare-metal (semihosting) harness. See the new repo for code, docs, and
`verify.sh`.
