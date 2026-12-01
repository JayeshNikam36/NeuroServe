# GPU allocation latency: pool against cudaMalloc/cudaFree

- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU. **What:** the host time of one allocation and one free (microseconds), every operation followed by a synchronization of the legacy stream, as a step boundary.
- **Busy:** a ~100 us kernel launched on another (non-blocking) stream right before every operation.
- **Design:** 3 measured rounds after 1 discarded, the path order rotating; the measured rounds' samples pooled. Percentiles are of every operation.

## block tables: 256 B, 32 live, GPU idle

| path | ops | alloc P50 | P90 | P99 | P99.9 | max | free P50 | P90 | P99 | P99.9 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cudaMalloc / cudaFree | 15000 | 1.59 | 1.89 | 3.27 | 11.6 | 96.4 | 1.27 | 1.51 | 2.57 | 7.47 | 415.1 |
| raw pool (64 MiB kept) | 15000 | 0.26 | 0.36 | 0.45 | 0.58 | 10.00 | 0.37 | 0.53 | 0.62 | 1.24 | 53.9 |
| GpuMemoryManager (64 MiB kept) | 15000 | 0.32 | 0.40 | 0.50 | 0.91 | 32.7 | 0.43 | 0.53 | 0.65 | 1.37 | 22.1 |
| GpuMemoryManager (0 kept) | 15000 | 0.31 | 0.45 | 0.83 | 1.47 | 96.3 | 0.41 | 0.59 | 1.06 | 1.84 | 14.3 |

## block tables: 256 B, 32 live, GPU busy

| path | ops | alloc P50 | P90 | P99 | P99.9 | max | free P50 | P90 | P99 | P99.9 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cudaMalloc / cudaFree | 15000 | 2.63 | 4.78 | 15.5 | 67.1 | 286.3 | 97.5 | 120.6 | 181.3 | 495.0 | 2909 |
| raw pool (64 MiB kept) | 15000 | 0.59 | 1.31 | 4.44 | 23.2 | 65.9 | 0.98 | 2.22 | 10.1 | 41.9 | 68.9 |
| GpuMemoryManager (64 MiB kept) | 15000 | 0.63 | 1.33 | 4.37 | 17.6 | 252.6 | 0.95 | 2.03 | 8.76 | 27.9 | 76.2 |
| GpuMemoryManager (0 kept) | 15000 | 0.66 | 1.34 | 4.92 | 20.9 | 162.0 | 1.01 | 2.12 | 9.70 | 29.8 | 120.3 |

## scratch: 64 KiB-4 MiB, 4 live, GPU idle

| path | ops | alloc P50 | P90 | P99 | P99.9 | max | free P50 | P90 | P99 | P99.9 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cudaMalloc / cudaFree | 6000 | 3.71 | 260.3 | 399.9 | 759.4 | 9438 | 2.96 | 181.9 | 246.4 | 454.4 | 1027 |
| raw pool (64 MiB kept) | 6000 | 0.38 | 0.72 | 1.17 | 2.27 | 28.8 | 0.35 | 0.53 | 0.73 | 3.16 | 38.7 |
| GpuMemoryManager (64 MiB kept) | 6000 | 0.45 | 0.84 | 1.50 | 6.53 | 82.7 | 0.42 | 0.73 | 0.95 | 3.69 | 17.6 |
| GpuMemoryManager (0 kept) | 6000 | 0.42 | 0.77 | 1.19 | 2.17 | 10.7 | 0.42 | 0.56 | 0.75 | 2.66 | 64.8 |

## scratch: 64 KiB-4 MiB, 4 live, GPU busy

| path | ops | alloc P50 | P90 | P99 | P99.9 | max | free P50 | P90 | P99 | P99.9 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cudaMalloc / cudaFree | 6000 | 5.07 | 280.9 | 494.2 | 791.2 | 12013 | 119.1 | 314.8 | 440.3 | 632.7 | 823.7 |
| raw pool (64 MiB kept) | 6000 | 0.76 | 1.72 | 5.21 | 28.9 | 60.4 | 0.81 | 1.57 | 8.50 | 43.0 | 79.8 |
| GpuMemoryManager (64 MiB kept) | 6000 | 0.94 | 2.51 | 7.80 | 35.4 | 178.1 | 0.97 | 2.51 | 12.8 | 44.8 | 472.0 |
| GpuMemoryManager (0 kept) | 6000 | 0.98 | 2.31 | 7.41 | 38.1 | 55.0 | 0.98 | 2.29 | 11.3 | 25.8 | 76.3 |

## large: 64 MiB, 1 live, GPU idle

| path | ops | alloc P50 | P90 | P99 | P99.9 | max | free P50 | P90 | P99 | P99.9 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cudaMalloc / cudaFree | 600 | 325.7 | 567.5 | 5107 | 9014 | 13970 | 1757 | 2005 | 2736 | 3232 | 3268 |
| raw pool (64 MiB kept) | 600 | 0.21 | 0.38 | 0.42 | 0.89 | 1.30 | 0.34 | 0.59 | 0.76 | 5.30 | 9.40 |
| GpuMemoryManager (64 MiB kept) | 600 | 0.32 | 0.43 | 0.56 | 1.77 | 2.07 | 0.46 | 0.61 | 0.69 | 4.96 | 6.38 |
| GpuMemoryManager (0 kept) | 600 | 0.26 | 0.27 | 0.33 | 1.22 | 1.47 | 0.37 | 0.38 | 0.51 | 4.61 | 10.7 |

## large: 64 MiB, 1 live, GPU busy

| path | ops | alloc P50 | P90 | P99 | P99.9 | max | free P50 | P90 | P99 | P99.9 | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cudaMalloc / cudaFree | 600 | 310.4 | 460.0 | 1956 | 5134 | 10126 | 1978 | 2153 | 2430 | 2924 | 3134 |
| raw pool (64 MiB kept) | 600 | 0.57 | 1.06 | 4.13 | 4.67 | 9.53 | 0.92 | 1.73 | 8.96 | 12.3 | 19.4 |
| GpuMemoryManager (64 MiB kept) | 600 | 0.55 | 2.07 | 5.73 | 47.4 | 118.5 | 0.82 | 3.71 | 27.1 | 63.0 | 76.9 |
| GpuMemoryManager (0 kept) | 600 | 0.66 | 1.53 | 5.15 | 21.3 | 60.8 | 0.92 | 2.49 | 14.3 | 30.7 | 34.8 |

Times in microseconds, measured on the host around each call.
