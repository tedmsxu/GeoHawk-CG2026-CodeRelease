# GeoHawk Binary File Format Specification (v1.0)

**Extensions:** `.GH32` (Float32), `.GH64` (Float64)  
**Endianness:** Little Endian (`<`)  
**Header Size:** Fixed 1024 bytes  
**Data Layout:** C-Order (Row-Major)

## 1. Overview

The GeoHawk binary format is designed for high-performance storage of 4D wavefield data `(nt, nx, ny, nz)`. It consists of a fixed **1024-byte header** followed immediately by the raw binary payload.

This design ensures:
1.  **Cross-Language Compatibility:** Can be read directly by C/C++, Fortran, and Python.
2.  **Memory Mapping:** Data is aligned to allow efficient `mmap` or `numpy.memmap` usage.
3.  **Self-Contained:** All necessary physical dimensions and grid parameters are embedded.

## 2. Header Specification

The header occupies the first **1024 bytes** of the file.

| Offset (Bytes) | C Type | Name | Description |
| :--- | :--- | :--- | :--- |
| **0 - 3** | `char[4]` | `magic` | Fixed string identifier: **"GHWK"** |
| **4 - 5** | `uint16_t` | `version` | File format version. Currently **1**. |
| **6 - 7** | `uint16_t` | `data_type`| **0**: Float32, **1**: Float64 |
| **8 - 15** | `uint64_t` | `nt` | Number of time steps (frames) |
| **16 - 23** | `uint64_t` | `nx` | Grid size in X dimension |
| **24 - 31** | `uint64_t` | `ny` | Grid size in Y dimension |
| **32 - 39** | `uint64_t` | `nz` | Grid size in Z dimension |
| **40 - 47** | `double` | `dt` | Temporal sampling interval (seconds) |
| **48 - 55** | `double` | `dx` | Spatial sampling interval X (meters) |
| **56 - 63** | `double` | `dy` | Spatial sampling interval Y (meters) |
| **64 - 71** | `double` | `dz` | Spatial sampling interval Z (meters) |
| **72 - 79** | `uint64_t` | `offset` | Byte offset to raw data. Fixed at **1024**. |
| **80 - 1023** | `uint8_t[]`| `padding` | Reserved space. Filled with zeros. |

## 3. C/C++ Struct Definition

Developers using C or C++ can use the following struct to parse the header. Note the usage of the `packed` attribute to prevent compiler padding.

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// Define the header structure
// __attribute__((packed)) ensures no compiler-added padding between fields
typedef struct __attribute__((packed)) {
    char magic[4];        // "GHWK"
    uint16_t version;     // 1
    uint16_t data_type;   // 0 = float32, 1 = float64
    uint64_t nt;          // Time steps
    uint64_t nx;          // X size
    uint64_t ny;          // Y size
    uint64_t nz;          // Z size
    double dt;            // Time interval
    double dx;            // X spacing
    double dy;            // Y spacing
    double dz;            // Z spacing
    uint64_t data_offset; // Always 1024
    // The remaining bytes up to 1024 are padding and should be skipped.
} GH_Header;

void read_geohawk_file(const char* filename) {
    FILE* f = fopen(filename, "rb");
    if (!f) {
        printf("Error opening file.\n");
        return;
    }
    
    GH_Header header;
    // Read the first 80 bytes into the struct (size of defined fields)
    if (fread(&header, 80, 1, f) != 1) {
        printf("Error reading header.\n");
        fclose(f);
        return;
    }
    
    // Check Magic
    if (header.magic[0] == 'G' && header.magic[3] == 'K') {
        printf("Valid GeoHawk file.\n");
        printf("Dimensions: %llu x %llu x %llu\n", header.nx, header.ny, header.nz);
        printf("Time steps: %llu\n", header.nt);
    } else {
        printf("Invalid file format.\n");
    }
    
    // Jump to data section (usually byte 1024)
    fseek(f, header.data_offset, SEEK_SET);
    
    // Example: Read data here...
    
    fclose(f);
}