// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KaliforniaGator and the Rokaiko LB Engine contributors
// Shared declarations for the LittleBit Vulkan kernels (LB-9). Buffers are
// passed as device addresses in push constants, so no descriptor sets are used.
#extension GL_EXT_buffer_reference : require

layout(buffer_reference, std430, buffer_reference_align = 4) buffer FBuf { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer UBuf { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer IBuf { int v[]; };

// Little-endian byte and 16-bit reads from a word buffer (byte offsets; 16-bit reads must be 2-aligned).
uint rd8(UBuf b, uint byte_off) { return (b.v[byte_off >> 2] >> ((byte_off & 3u) * 8u)) & 0xffu; }
uint rd16(UBuf b, uint byte_off) { return (b.v[byte_off >> 2] >> ((byte_off & 2u) * 8u)) & 0xffffu; }
int  rd8s(UBuf b, uint byte_off) { return int(rd8(b, byte_off) << 24) >> 24; }
float half_at(UBuf b, uint byte_off) { return unpackHalf2x16(rd16(b, byte_off)).x; }
float bf16_to_f32(uint h) { return uintBitsToFloat(h << 16); }
