# Intel Arc B580 Specifications

**Source:** [TechPowerUp GPU Database](https://www.techpowerup.com/gpu-specs/arc-b580.c4244)

---

## Overview

| Property | Value |
|----------|-------|
| **Graphics Processor** | BMG-G21 (SRPMF variant) |
| **Architecture** | Xe2-HPG (Battlemage / Arc 5) |
| **Process** | TSMC 5 nm |
| **Transistors** | 19.6 billion |
| **Die Size** | 272 mm² |
| **Density** | 72.1M / mm² |
| **Chip Package** | FCBGA-2362 (41.5 mm × 34 mm) |
| **Release Date** | Dec 13th, 2024 |
| **Launch Price** | $249 USD |
| **Bus Interface** | PCIe 4.0 x8 |
| **TDP** | 190 W |
| **Suggested PSU** | 450 W |
| **Power Connectors** | 1× 8-pin |

---

## Core Configuration

| Component | Count |
|-----------|-------|
| **Shading Units (Cores)** | 2560 |
| **Execution Units (Xe-Cores)** | 20 |
| **TMUs** | 160 |
| **ROPs** | 80 |
| **XMX Cores** | 160 |
| **RT Cores** | 20 |

---

## Clock Speeds

| Clock | Frequency |
|-------|-----------|
| **Base Clock** | 2670 MHz |
| **Boost Clock** | 2670 MHz |
| **Memory Clock** | 2375 MHz (19 Gbps effective) |

---

## Memory

| Property | Value |
|----------|-------|
| **Memory Size** | 12 GB |
| **Memory Type** | GDDR6 |
| **Bus Width** | 192-bit |
| **Bandwidth** | 456.0 GB/s |

---

## Cache Hierarchy

| Cache | Size |
|-------|------|
| **L1 Cache** | 256 KB (per EU) |
| **L2 Cache** | 18 MB |

---

## Theoretical Compute Performance

### Vector Performance
| Precision | Performance | Ratio |
|-----------|-------------|-------|
| **FP16 (Half)** | 27.34 TFLOPS | 2:1 |
| **FP32 (Single)** | 13.67 TFLOPS | 1:1 |
| **FP64 (Double)** | 854.4 GFLOPS | 1:16 |

### Matrix Performance (XMX)
| Precision | Performance |
|-----------|-------------|
| **INT2** | 437.5 TOPS |
| **INT4** | 437.5 TOPS |
| **INT8** | 218.7 TOPS |
| **FP16** | 109.4 TFLOPS |
| **BF16** | 109.4 TFLOPS |
| **TF32** | 54.68 TFLOPS |

---

## Fill Rates

| Metric | Value |
|--------|-------|
| **Pixel Rate** | 213.6 GPixel/s |
| **Texture Rate** | 427.2 GTexel/s |

---

## Numeric Format Support

### Vector Formats
- ✓ INT8, INT16, INT32
- ✓ FP16, BF16, FP32, FP64
- ✗ INT4

### Matrix Formats (XMX)
- ✓ INT2, INT4
- ✓ FP16, BF16, TF32
- ✗ INT1, INT8, FP8, MXFP4, MXFP6, MXFP8, NVFP4, FP32, FP64

---

## Graphics Features

| API | Version |
|-----|---------|
| **DirectX** | 12 Ultimate (12_2) |
| **OpenGL** | 4.6 |
| **OpenCL** | 3.0 |
| **Vulkan** | 1.4 |
| **Shader Model** | 6.9 |

### XeSS / Frame Gen
- **Super Resolution:** XeSS 3, FSR 3.1.5
- **Frame Generation:** XeSS 3 (4×), FSR 3.1.6
- **Ray Regeneration:** Not supported

---

## Board Design

| Property | Value |
|----------|-------|
| **Slot Width** | Dual-slot |
| **Length** | 272 mm (10.7 in) |
| **Height** | 115 mm (4.5 in) |
| **Width** | 45 mm (1.8 in) |
| **Outputs** | 1× HDMI 2.1a, 3× DisplayPort 2.1 |

---

## Relative Performance (TPU Review Data @ 1920x1080)

The Arc B580 sits at **100% baseline** (24.38% of RTX 5090).

**Comparable to:**
- Radeon RX 7600 XT (~100%)
- GeForce RTX 4060 (~100%)
- **~11% faster than Arc A770** (89%)
- **~22% faster than Arc A750** (82%)
- **~35% faster than Arc A580** (74%)

**Behind:**
- RTX 4070 (165%)
- RTX 4060 Ti 8GB (125%)
- RTX 3070 (127%)
- RX 7700 XT (140%)

---

## Key Takeaways for intfer (2× B580)

- **24 GB total VRAM** (2 × 12 GB) — sufficient for 27B INT2/INT4 models
- **912 GB/s aggregate bandwidth** (2 × 456 GB/s)
- **XMX 2nd Gen** — INT2/INT4 437.5 TOPS per GPU → **875 TOPS aggregate**
- **PCIe 4.0 x8** per GPU — consider NVLink / Xe Link alternatives for TP
- **190 W TDP** × 2 = 380 W + system — ensure adequate cooling/PSU