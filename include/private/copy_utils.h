/*
 * Copyright 2023 Hans-Kristian Arntzen for Valve Corporation
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA 02110-1301, USA
 */

#ifndef __VKD3D_COPY_UTILS_H
#define __VKD3D_COPY_UTILS_H

#ifdef __AVX2__
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif
#include <stdint.h>
#include <memory.h>

#ifdef __SSE2__

#ifdef __AVX2__

#define vkd3d_memcpy_aligned_64_non_temporal(dst, src) do { \
    __m256i a, b; \
    a = _mm256_load_si256((const __m256i *)(src) + 0); \
    b = _mm256_load_si256((const __m256i *)(src) + 1); \
    _mm256_stream_si256((__m256i *)(dst) + 0, a); \
    _mm256_stream_si256((__m256i *)(dst) + 1, b); \
} while(0)

#define vkd3d_memcpy_aligned_32_non_temporal(dst, src) do { \
    __m256i a; \
    a = _mm256_load_si256((const __m256i *)(src)); \
    _mm256_stream_si256((__m256i *)(dst), a); \
} while(0)

#define vkd3d_memcpy_aligned_64_cached(dst, src) do { \
    __m256i a, b; \
    a = _mm256_load_si256((const __m256i *)(src) + 0); \
    b = _mm256_load_si256((const __m256i *)(src) + 1); \
    _mm256_store_si256((__m256i *)(dst) + 0, a); \
    _mm256_store_si256((__m256i *)(dst) + 1, b); \
} while(0)

#define vkd3d_memcpy_aligned_32_cached(dst, src) do { \
    __m256i a; \
    a = _mm256_load_si256((const __m256i *)(src)); \
    _mm256_store_si256((__m256i *)(dst), a); \
} while(0)

#else

#define vkd3d_memcpy_aligned_64_non_temporal(dst, src) do { \
    __m128i a, b, c, d; \
    a = _mm_load_si128((const __m128i *)(src) + 0); \
    b = _mm_load_si128((const __m128i *)(src) + 1); \
    c = _mm_load_si128((const __m128i *)(src) + 2); \
    d = _mm_load_si128((const __m128i *)(src) + 3); \
    _mm_stream_si128((__m128i *)(dst) + 0, a); \
    _mm_stream_si128((__m128i *)(dst) + 1, b); \
    _mm_stream_si128((__m128i *)(dst) + 2, c); \
    _mm_stream_si128((__m128i *)(dst) + 3, d); \
} while(0)

#define vkd3d_memcpy_aligned_32_non_temporal(dst, src) do { \
    __m128i a, b; \
    a = _mm_load_si128((const __m128i *)(src) + 0); \
    b = _mm_load_si128((const __m128i *)(src) + 1); \
    _mm_stream_si128((__m128i *)(dst) + 0, a); \
    _mm_stream_si128((__m128i *)(dst) + 1, b); \
} while(0)

#define vkd3d_memcpy_aligned_64_cached(dst, src) do { \
    __m128i a, b, c, d; \
    a = _mm_load_si128((const __m128i *)(src) + 0); \
    b = _mm_load_si128((const __m128i *)(src) + 1); \
    c = _mm_load_si128((const __m128i *)(src) + 2); \
    d = _mm_load_si128((const __m128i *)(src) + 3); \
    _mm_store_si128((__m128i *)(dst) + 0, a); \
    _mm_store_si128((__m128i *)(dst) + 1, b); \
    _mm_store_si128((__m128i *)(dst) + 2, c); \
    _mm_store_si128((__m128i *)(dst) + 3, d); \
} while(0)

#define vkd3d_memcpy_aligned_32_cached(dst, src) do { \
    __m128i a, b; \
    a = _mm_load_si128((const __m128i *)(src) + 0); \
    b = _mm_load_si128((const __m128i *)(src) + 1); \
    _mm_store_si128((__m128i *)(dst) + 0, a); \
    _mm_store_si128((__m128i *)(dst) + 1, b); \
} while(0)

#endif

#define vkd3d_memcpy_aligned_16_non_temporal(dst, src) do { \
    __m128i a; \
    a = _mm_load_si128((const __m128i *)(src)); \
    _mm_stream_si128((__m128i *)(dst), a); \
} while(0)

#define vkd3d_memcpy_aligned_16_cached(dst, src) do { \
    __m128i a; \
    a = _mm_load_si128((const __m128i *)(src)); \
    _mm_store_si128((__m128i *)(dst), a); \
} while(0)

static inline void vkd3d_memcpy_aligned_non_temporal(void *dst_, const void *src_, size_t size)
{
    const uint8_t *src = src_;
    uint8_t *dst = dst_;

#ifdef __AVX2__
    if ((((uintptr_t)dst | (uintptr_t)src) & 31u) == 0)
    {
        while (size >= 64)
        {
            vkd3d_memcpy_aligned_64_non_temporal(dst, src);
            dst += 64;
            src += 64;
            size -= 64;
        }
        if (size >= 32)
        {
            vkd3d_memcpy_aligned_32_non_temporal(dst, src);
            dst += 32;
            src += 32;
            size -= 32;
        }
    }
    else
#endif
    while (size >= 64)
    {
        __m128i a = _mm_load_si128((const __m128i *)src + 0);
        __m128i b = _mm_load_si128((const __m128i *)src + 1);
        __m128i c = _mm_load_si128((const __m128i *)src + 2);
        __m128i d = _mm_load_si128((const __m128i *)src + 3);
        _mm_stream_si128((__m128i *)dst + 0, a);
        _mm_stream_si128((__m128i *)dst + 1, b);
        _mm_stream_si128((__m128i *)dst + 2, c);
        _mm_stream_si128((__m128i *)dst + 3, d);
        dst += 64;
        src += 64;
        size -= 64;
    }

    while (size >= 16)
    {
        vkd3d_memcpy_aligned_16_non_temporal(dst, src);
        dst += 16;
        src += 16;
        size -= 16;
    }
}

static inline void vkd3d_memcpy_aligned_cached(void *dst_, const void *src_, size_t size)
{
    const uint8_t *src = src_;
    uint8_t *dst = dst_;

#ifdef __AVX2__
    if ((((uintptr_t)dst | (uintptr_t)src) & 31u) == 0)
    {
        while (size >= 64)
        {
            vkd3d_memcpy_aligned_64_cached(dst, src);
            dst += 64;
            src += 64;
            size -= 64;
        }
        if (size >= 32)
        {
            vkd3d_memcpy_aligned_32_cached(dst, src);
            dst += 32;
            src += 32;
            size -= 32;
        }
    }
    else
#endif
    while (size >= 64)
    {
        __m128i a = _mm_load_si128((const __m128i *)src + 0);
        __m128i b = _mm_load_si128((const __m128i *)src + 1);
        __m128i c = _mm_load_si128((const __m128i *)src + 2);
        __m128i d = _mm_load_si128((const __m128i *)src + 3);
        _mm_store_si128((__m128i *)dst + 0, a);
        _mm_store_si128((__m128i *)dst + 1, b);
        _mm_store_si128((__m128i *)dst + 2, c);
        _mm_store_si128((__m128i *)dst + 3, d);
        dst += 64;
        src += 64;
        size -= 64;
    }

    while (size >= 16)
    {
        vkd3d_memcpy_aligned_16_cached(dst, src);
        dst += 16;
        src += 16;
        size -= 16;
    }
}

#define vkd3d_memcpy_non_temporal_barrier() _mm_sfence()
#else
#define vkd3d_memcpy_aligned_64_non_temporal(dst, src) memcpy((uint8_t *)(dst), (const uint8_t *)(src), 64)
#define vkd3d_memcpy_aligned_32_non_temporal(dst, src) memcpy((uint8_t *)(dst), (const uint8_t *)(src), 32)
#define vkd3d_memcpy_aligned_16_non_temporal(dst, src) memcpy((uint8_t *)(dst), (const uint8_t *)(src), 16)
#define vkd3d_memcpy_aligned_non_temporal(dst, src, size) memcpy((uint8_t *)(dst), (const uint8_t *)(src), size)
#define vkd3d_memcpy_aligned_64_cached(dst, src) memcpy((uint8_t *)(dst), (const uint8_t *)(src), 64)
#define vkd3d_memcpy_aligned_32_cached(dst, src) memcpy((uint8_t *)(dst), (const uint8_t *)(src), 32)
#define vkd3d_memcpy_aligned_16_cached(dst, src) memcpy((uint8_t *)(dst), (const uint8_t *)(src), 16)
#define vkd3d_memcpy_aligned_cached(dst, src, size) memcpy((uint8_t *)(dst), (const uint8_t *)(src), size)
#define vkd3d_memcpy_non_temporal_barrier() ((void)0)
#endif

#endif
