#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "cuda_handle_error.h" // gcc 13 error, compile using gcc 11
#include "excitation_cuda.h"
#include "hamiltonian_cuda.h"
#include "kernel.h"
#include "onstate_cuda.h"
#include <curand_kernel.h>
#include <c10/cuda/CUDAStream.h>

#include "../common/default.h"

template <const int _len>
__global__ void packbits_kernel(const uint8_t *bra, uint8_t *states,
                                     const int sorb, const int packed_bytes,
                                     const size_t n) {
  constexpr int out_bytes = _len * 8;
  size_t idn = blockIdx.x * blockDim.x + threadIdx.x;
  if (idn >= n)
    return;
  int64_t idx = idn % packed_bytes, idy = idn / packed_bytes;
  uint8_t packed = 0;
  if (idx < packed_bytes) {
    const int base = idx * 8;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const int bit = base + i;
      if (bit < sorb) {
        packed |= static_cast<uint8_t>((bra[sorb * idy + bit] & 1u) << i);
      }
    }
  }
  states[idy * out_bytes + idx] = packed;

  if (idx == packed_bytes - 1) {
    for (int i = packed_bytes; i < out_bytes; i++) {
      states[idy * out_bytes + i] = 0;
    }
  }
}

// tensor(uint8): [1, 1, 0, 0] -> onv(uint8): 0b0011, 1 occupied, 0 unoccupied
__host__ void squant::packbits_cuda(uint8_t *states, const uint8_t *bra,
                                         const int sorb, const int nbatch,
                                         const int bra_len) {
  (void)bra_len;
  dim3 blockDim(256);
  const int packed_bytes = (sorb + 7) / 8;
  const size_t n = static_cast<size_t>(nbatch) * packed_bytes;
  dim3 gridDim((n + blockDim.x - 1) / blockDim.x);
  packbits_kernel<MAX_SORB_LEN>
      <<<gridDim, blockDim>>>(bra, states, sorb, packed_bytes, n);
  cudaError_t cudaStatus = cudaGetLastError();
  HANDLE_ERROR(cudaStatus);
}

template <typename T, const int _len>
__global__ void unpackbits_kernel(T *comb, const unsigned long *bra,
                                  const int sorb, const size_t m) {
  size_t idn = blockIdx.x * blockDim.x + threadIdx.x;
  if (idn >= m)
    return;
  size_t idm = idn / sorb;
  int bit = idn % sorb;
  unsigned long value = bra[idm * _len + (bit >> 6)];
  comb[idn] = static_cast<T>((value >> (bit & 63)) & 1ULL);
}

// onv bytes: 0b0011 -> tensor(float/double): [1.0, 1.0, 0.0, 0.0],
// matching numpy.unpackbits(..., bitorder="little")[:, :sorb].
template <typename T>
__host__ void squant::unpackbits_cuda(T *comb, const unsigned long *bra,
                                      const int sorb, const int bra_len,
                                      const int nbatch, const size_t numel) {
  (void)nbatch;
  (void)bra_len;
  dim3 blockDim(256);
  dim3 gridDim((numel + blockDim.x - 1) / blockDim.x);
  unpackbits_kernel<T, MAX_SORB_LEN>
      <<<gridDim, blockDim>>>(comb, bra, sorb, numel);
  cudaError_t cudaStatus = cudaGetLastError();
  HANDLE_ERROR(cudaStatus);
}

template <const int _len, typename T>
__global__ void get_Hij_kernel_2D(T *Hmat, const unsigned long *bra,
                                  const unsigned long *ket, const T *h1e,
                                  const T *h2e, const size_t sorb,
                                  const size_t nele, const int n, const int m) {
  size_t idn = blockIdx.x * blockDim.x + threadIdx.x;
  size_t idm = blockIdx.y * blockDim.y + threadIdx.y;
  // // XXX: error when _len >= 2, why?
  // __shared__ unsigned long _bra_sh[_len * THREAD];
  // __shared__ unsigned long _ket_sh[_len * THREAD];
  // #pragma unroll
  //   for (int i = 0; i < _len; i++) {
  //     _bra_sh[threadIdx.x + i] = bra[idn * _len + i];
  //     _ket_sh[threadIdx.y + i] = ket[idm * _len + i];
  //   }
  //   __syncthreads();
  //   if (idn >= n || idm >= m)
  //     return;
  //   Hmat[idn * m + idm] = squant::get_Hij_cuda(&_bra_sh[threadIdx.x * _len],
  //                                              &_ket_sh[threadIdx.y * _len],
  //                                              h1e, h2e, sorb, nele, _len);
  if (idn >= n || idm >= m)
    return;
  Hmat[idn * m + idm] = squant::get_Hij_cuda(&bra[idn * _len], &ket[idm * _len],
                                             h1e, h2e, sorb, nele, _len);
}

template <const int _len, typename T>
__global__ void get_Hij_kernel_3D(T *Hmat, const unsigned long *bra,
                                  const unsigned long *ket, const T *h1e,
                                  const T *h2e, const size_t sorb,
                                  const size_t nele, const int n, const int m) {
  // size_t idn = blockIdx.x * blockDim.x + threadIdx.x;
  // size_t idm = blockIdx.y * blockDim.y + threadIdx.y;
  // if (idn >= n || idm >= m)
  //   return;
  // Hmat[idn * m + idm] =
  //     squant::get_Hij_cuda(&bra[idn * _len], &ket[idn * m * _len + idm *
  //     _len],
  //                          h1e, h2e, sorb, nele, _len);
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= (size_t)n * m)
    return;
  int idn = gid / m;
  int idm = gid % m;

  Hmat[idn * m + idm] =
      squant::get_Hij_cuda(&bra[idn * _len], &ket[idn * m * _len + idm * _len],
                           h1e, h2e, sorb, nele, _len);
}

// <i|H|j> i: 2D(nbatch, onv), j: 3D(nbatch, ncomb, onv)
// local energy -> (nbatch, ncomb)
template <typename T>
__host__ void squant::get_Hij_3D_cuda(T *Hmat, const unsigned long *bra,
                                      const unsigned long *ket, const T *h1e,
                                      const T *h2e, const int sorb,
                                      const int nele, const int bra_len,
                                      const int nbatch, const int ncomb) {
  // dim3 blockDim(THREAD, THREAD);
  // dim3 gridDim((nbatch + blockDim.x - 1) / blockDim.x,
  //              (ncomb + blockDim.y - 1) / blockDim.y);
  size_t total = nbatch * ncomb;
  dim3 blockDim(256);
  dim3 gridDim(((total + blockDim.x - 1) / blockDim.x));
  get_Hij_kernel_3D<MAX_SORB_LEN, T><<<gridDim, blockDim>>>(
      Hmat, bra, ket, h1e, h2e, sorb, nele, nbatch, ncomb);
  cudaError_t cudaStatus = cudaGetLastError();
  HANDLE_ERROR(cudaStatus);
}

// <i|H|j> matrix, i,j: 2D (nbatch, onv)
// construct Hij matrix -> (nbatch1, nbatch2)
template <typename T>
__host__ void squant::get_Hij_2D_cuda(T *Hmat, const unsigned long *bra,
                                      const unsigned long *ket, const T *h1e,
                                      const T *h2e, const int sorb,
                                      const int nele, const int bra_len,
                                      const int n, const int m) {
  dim3 blockDim(THREAD, THREAD);
  dim3 gridDim((n + blockDim.x - 1) / blockDim.x,
               (m + blockDim.y - 1) / blockDim.y);
  get_Hij_kernel_2D<MAX_SORB_LEN, T>
      <<<gridDim, blockDim>>>(Hmat, bra, ket, h1e, h2e, sorb, nele, n, m);
  cudaError_t cudaStatus = cudaGetLastError();
  HANDLE_ERROR(cudaStatus);
}

template <const int _len>
__global__ void get_merged_ovlst_kernel(const unsigned long *bra,
                                        int16_t *merged, int sorb, int nele,
                                        int n) {
  size_t idm = blockIdx.x * blockDim.x + threadIdx.x;
  if (idm >= n)
    return;
  // squant::get_ovlst_lut_cuda(&bra[idm * _len], &merged[idm * sorb], sorb,
  // nele,
  //                        _len);
  squant::get_ovlst_cuda(&bra[idm * _len], &merged[idm * sorb], sorb, nele,
                         _len);
}

__host__ void squant::get_merged_cuda(const unsigned long *bra, int16_t *merged,
                                      const int sorb, const int nele,
                                      const int bra_len, const int nbatch) {
  dim3 blockDim(256);
  dim3 gridDim((nbatch + blockDim.x - 1) / blockDim.x);
  get_merged_ovlst_kernel<MAX_SORB_LEN>
      <<<gridDim, blockDim, 0, c10::cuda::getCurrentCUDAStream()>>>(
          bra, merged, sorb, nele, nbatch);
  cudaError_t cudaStatus = cudaGetLastError();
  HANDLE_ERROR(cudaStatus);
}

template <const int _len, typename T>
__global__ void get_comb_SD_kernel(unsigned long *comb, T *comb_bit,
                                   const int16_t *merged, int sorb, int noA,
                                   int noB, int nbatch, int ncomb) {
  // int idn = blockIdx.x * blockDim.x + threadIdx.x;
  // int idm = blockIdx.y * blockDim.y + threadIdx.y;
  // if (idn >= nbatch || idm >= ncomb || idm == 0)
  //   return;
  __shared__ int _merged_sh[MAX_SORB_LEN * 64];
  int64_t idn = blockIdx.x * blockDim.x + threadIdx.x;
  const int _comb_thread = (ncomb - 1) / blockDim.x + 1;
  const int idx = blockIdx.x / _comb_thread;
  if (idx >= nbatch)
    return;
  if (threadIdx.x < sorb) {
    _merged_sh[threadIdx.x] = merged[idx * sorb + threadIdx.x];
  }
  __syncthreads();
  int idy = idn - idx * (_comb_thread * blockDim.x);
  if (idy >= ncomb || idy == 0)
    return;
  // comb[idx, idy], merged[idx], comb_bit[idx, idy]
  squant::get_comb_SD_cuda<T>(&comb[idx * ncomb * _len + idy * _len],
                              &comb_bit[idx * ncomb * sorb + idy * sorb],
                              _merged_sh, idy - 1, sorb, noA, noB);
}

template <const int _len>
__global__ void get_comb_SD_kernel(unsigned long *comb, const int16_t *merged,
                                   const int sorb, const int noA, const int noB,
                                   const int nbatch, const int ncomb) {
  // const int idn = blockIdx.x * blockDim.x + threadIdx.x;
  // const int idm = blockIdx.y * blockDim.y + threadIdx.y;
  // if (idn >= nbatch || idm >= ncomb || idm == 0)
  //   return;
  __shared__ int _merged_sh[MAX_SORB_LEN * 64];
  int64_t idn = blockIdx.x * blockDim.x + threadIdx.x;
  const int _comb_thread = (ncomb - 1) / blockDim.x + 1;
  const int idx = blockIdx.x / _comb_thread;
  if (idx >= nbatch)
    return;
  if (threadIdx.x < sorb) {
    _merged_sh[threadIdx.x] = merged[idx * sorb + threadIdx.x];
  }
  __syncthreads();

  int64_t idy = idn - idx * (_comb_thread * blockDim.x);
  if (idy >= ncomb || idy == 0)
    return;
  // if(idx == 1)
  //   printf("idn: %ld idx: %d idy: %d\n", idn, idx, idy);
  // comb[idx, idy], merged[idx]
  squant::get_comb_SD_cuda(&comb[idx * ncomb * _len + idy * _len], _merged_sh,
                           idy - 1, sorb, noA, noB);
}

template <const int _len, typename T>
__global__ void
get_comb_SD_fused_kernel(unsigned long *bra, unsigned long *comb,
                         const int16_t *merged, const T *h1e, const T *h2e,
                         T *Hmat, const int sorb, const int noA, const int noB,
                         const int nbatch, const int ncomb) {
  __shared__ int _merged_sh[MAX_SORB_LEN * 64];
  __shared__ unsigned long n0[MAX_SORB_LEN];
  const int blocks = (ncomb - 1) / blockDim.x + 1;
  const int64_t row = blockIdx.x / blocks;
  if (row >= nbatch)
    return;
  if (threadIdx.x < sorb)
    _merged_sh[threadIdx.x] = merged[row * sorb + threadIdx.x];
  if (threadIdx.x < _len)
    n0[threadIdx.x] = bra[row * _len + threadIdx.x];
  __syncthreads();

  const int col = (blockIdx.x % blocks) * blockDim.x + threadIdx.x;
  if (col >= ncomb)
    return;
  const int64_t slot = row * ncomb + col;
  auto *out = comb ? comb + slot * _len : nullptr;
  if (col == 0) {
    if (out) {
#pragma unroll
      for (int i = 0; i < _len; i++)
        out[i] = n0[i];
    }
    Hmat[slot] = squant::get_Hii_cuda(n0, n0, h1e, h2e, sorb, noA + noB, _len);
  } else {
    Hmat[slot] = squant::get_comb_SD_fused_cuda(
        out, _merged_sh, h1e, h2e, n0, col - 1, sorb, _len, noA, noB);
  }
}

// Same flat slot numbering as the fused enumeration. Column zero is the bra.
__global__ void reconstruct_kets_kernel(
    const unsigned long *bra, const int16_t *merged, const int64_t *slots,
    unsigned long *out, int sorb, int noA, int noB, int ncomb, int64_t rows, int64_t count) {
  const int64_t t = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= count)
    return;
  if (slots[t] < 0 || slots[t] >= rows * ncomb) {
    CUDA_KERNEL_ASSERT(false);
    return;
  }
  const int64_t row = slots[t] / ncomb;
  const int col = slots[t] % ncomb;
  unsigned long ket[MAX_SORB_LEN];
#pragma unroll
  for (int i = 0; i < MAX_SORB_LEN; ++i)
    ket[i] = bra[row * MAX_SORB_LEN + i];
  if (col) {
    int ids[5] = {};
    squant::unpack_SinglesDoubles_cuda(sorb, noA, noB, col - 1, ids);
    // The last two indices coincide for a single excitation.
    for (int j = 0; j < 4; ++j) {
      const int orb = merged[row * sorb + ids[j]];
      BIT_FLIP(ket[orb / 64], orb % 64);
    }
  }
#pragma unroll
  for (int i = 0; i < MAX_SORB_LEN; ++i)
    out[t * MAX_SORB_LEN + i] = ket[i];
}

__host__ void squant::reconstruct_kets_cuda(
    const unsigned long *bra, const int16_t *merged, const int64_t *slots,
    unsigned long *out, int sorb, int noA, int noB, int64_t rows, int64_t count) {
  const int ncomb = get_Num_SinglesDoubles_cuda(sorb, noA, noB) + 1;
  reconstruct_kets_kernel<<<(count + 255) / 256, 256, 0,
                            c10::cuda::getCurrentCUDAStream()>>>(
      bra, merged, slots, out, sorb, noA, noB, ncomb, rows, count);
  HANDLE_ERROR(cudaGetLastError());
}

template <typename T>
__host__ void squant::get_comb_fused_cuda(
    unsigned long *bra, unsigned long *comb, const int16_t *merged,
    const T *h1e, const T *h2e, T *Hmat, const int sorb, const int len,
    const int noA, const int noB, const int nbatch, const int ncomb) {
  dim3 blockDim(256);
  dim3 gridDim(nbatch * ((ncomb - 1) / blockDim.x + 1));
  get_comb_SD_fused_kernel<MAX_SORB_LEN, T>
      <<<gridDim, blockDim, 0, c10::cuda::getCurrentCUDAStream()>>>(
          bra, comb, merged, h1e, h2e, Hmat, sorb, noA, noB, nbatch, ncomb);
  cudaError_t cudaStatus = cudaGetLastError();
  HANDLE_ERROR(cudaStatus);
}

// get all Singles-Doubles for given onv(2D)
__host__ void squant::get_comb_cuda(unsigned long *comb,
                                    const int16_t *merged_ovlst, const int sorb,
                                    const int bra_len, const int noA,
                                    const int noB, const int nbatch,
                                    const int ncomb) {
  // comb: (nbatch, ncomb, bra_len) merged: (nbatch, sorb)
  // dim3 blockDim(THREAD, THREAD);
  // dim3 gridDim((nbatch + blockDim.x - 1) / blockDim.x,
  //              (ncomb + blockDim.y - 1) / blockDim.y);
  // get_comb_SD_kernel<<<gridDim, blockDim>>>(comb, merged_ovlst, sorb,
  // bra_len,
  //                                           noA, noB, nbatch, ncomb);
  // cudaError_t cudaStatus = cudaGetLastError();
  // HANDLE_ERROR(cudaStatus);
  dim3 blockDim(256);
  dim3 gridDim(nbatch * ((ncomb - 1) / blockDim.x + 1));
  // printf("grid-num: %d, nbatch: %d, ncomb: %d\n", gridDim.x, nbatch, ncomb);
  get_comb_SD_kernel<MAX_SORB_LEN><<<gridDim, blockDim>>>(
      comb, merged_ovlst, sorb, noA, noB, nbatch, ncomb);
  cudaError_t cudaStatus = cudaGetLastError();
  HANDLE_ERROR(cudaStatus);
}

// get all Singles-Doubles and states(3D: nbatch, ncomb, sorb) for given onv(2D)
template <typename T>
__host__ void squant::get_comb_cuda(T *comb_bit, unsigned long *comb,
                                    const int16_t *merged_ovlst, const int sorb,
                                    const int bra_len, const int noA,
                                    const int noB, const int nbatch,
                                    const int ncomb) {
  // comb: (nbatch, ncomb, bra_len), comb_bit: (nbatch, ncomb, sorb)
  // merged: [nbatch, sorb]
  // dim3 blockDim(THREAD, THREAD);
  // dim3 gridDim((nbatch + blockDim.x - 1) / blockDim.x,
  //              (ncomb + blockDim.y - 1) / blockDim.y);
  dim3 blockDim(256);
  dim3 gridDim(nbatch * ((ncomb - 1) / blockDim.x + 1));
  get_comb_SD_kernel<MAX_SORB_LEN, T><<<gridDim, blockDim>>>(
      comb, comb_bit, merged_ovlst, sorb, noA, noB, nbatch, ncomb);
  cudaError_t cudaStatus = cudaGetLastError();
  HANDLE_ERROR(cudaStatus);
}

__global__ void permuate_sgn_kernel(const int64_t *image2,
                                    const int64_t *onstate, int64_t *index,
                                    int64_t *sgn, const int size,
                                    const size_t nbatch) {
  int64_t idm = blockIdx.x * blockDim.x + threadIdx.x;
  if (idm >= nbatch)
    return;
  sgn[idm] = squant::permute_sgn_cuda(image2, &onstate[idm * size],
                                      &index[idm * size], size);
}

__host__ void squant::permute_sng_batch_cuda(const int64_t *image2,
                                             const int64_t *onstate,
                                             int64_t *index, int64_t *sgn,
                                             const int size,
                                             const int64_t nbatch) {
  dim3 blockDim(256);
  dim3 gridDim((nbatch + blockDim.x - 1) / blockDim.x);
  permuate_sgn_kernel<<<gridDim, blockDim>>>(image2, onstate, index, sgn, size,
                                             nbatch);
  cudaError_t cudaStatus = cudaGetLastError();
  HANDLE_ERROR(cudaStatus);
}

template __host__ void
squant::get_Hij_3D_cuda<double>(double *, const unsigned long *,
                                const unsigned long *, const double *,
                                const double *, int, int, int, int, int);
template __host__ void
squant::get_Hij_2D_cuda<double>(double *, const unsigned long *,
                                const unsigned long *, const double *,
                                const double *, int, int, int, int, int);
template __host__ void squant::get_comb_fused_cuda<double>(
    unsigned long *, unsigned long *, const int16_t *, const double *,
    const double *, double *, int, int, int, int, int, int);

template __host__ void
squant::unpackbits_cuda<double>(double *comb, const unsigned long *bra,
                                const int sorb, const int bra_len,
                                const int nbatch, const size_t numel);

template __host__ void squant::get_comb_cuda<double>(
    double *comb_bit, unsigned long *comb, const int16_t *merged_ovlst,
    const int sorb, const int bra_len, const int noA, const int noB,
    const int nbatch, const int ncomb);

template __host__ void
squant::get_Hij_3D_cuda<float>(float *, const unsigned long *,
                               const unsigned long *, const float *,
                               const float *, int, int, int, int, int);
template __host__ void
squant::get_Hij_2D_cuda<float>(float *, const unsigned long *,
                               const unsigned long *, const float *,
                               const float *, int, int, int, int, int);
template __host__ void squant::get_comb_fused_cuda<float>(
    unsigned long *, unsigned long *, const int16_t *, const float *,
    const float *, float *, int, int, int, int, int, int);

template __host__ void
squant::unpackbits_cuda<float>(float *comb, const unsigned long *bra,
                               const int sorb, const int bra_len,
                               const int nbatch, const size_t numel);

template __host__ void squant::get_comb_cuda<float>(
    float *comb_bit, unsigned long *comb, const int16_t *merged_ovlst,
    const int sorb, const int bra_len, const int noA, const int noB,
    const int nbatch, const int ncomb);

__global__ void array_index_kernel(double *data_ptr, int64_t *index,
                                   int64_t length, int64_t offset,
                                   double **ptr_array) {
  int64_t idn = blockIdx.x * blockDim.x + threadIdx.x;
  if (idn >= length)
    return;
  ptr_array[idn] = data_ptr + index[idn] + offset;
  // printf("idn: %ld, index %ld, ptr_array: %p\n", idn, index[idn], (void
  // *)ptr_array[idn]);
}

__host__ void array_index_cuda(double *data_ptr, int64_t *index, int64_t length,
                               int64_t offset, double **ptr_array) {
  dim3 blockDim(1024);
  dim3 gridDim((length + blockDim.x - 1) / blockDim.x);
  array_index_kernel<<<gridDim, blockDim>>>(data_ptr, index, length, offset,
                                            ptr_array);
  cudaError_t cudaStatus = cudaGetLastError();
  HANDLE_ERROR(cudaStatus);
}

__global__ void get_array_kernel(double *data_ptr, int64_t *index,
                                 int64_t length, int64_t offset,
                                 double *array) {
  int64_t idn = blockIdx.x * blockDim.x + threadIdx.x;
  if (idn >= length)
    return;
  array[idn] = *(data_ptr + index[idn] + offset);
}

__host__ void get_array_cuda(double *data_ptr, int64_t *index, int64_t length,
                             int64_t offset, double *array) {
  dim3 blockDim(1024);
  dim3 gridDim((length + blockDim.x - 1) / blockDim.x);
  get_array_kernel<<<gridDim, blockDim>>>(data_ptr, index, length, offset,
                                          array);
  cudaError_t cudaStatus = cudaGetLastError();
  HANDLE_ERROR(cudaStatus);
}

__global__ void ones_array_kernel(double *data_ptr, int64_t length,
                                  int64_t stride, int64_t offset) {
  int64_t idn = blockIdx.x * blockDim.x + threadIdx.x;
  if (idn >= length)
    return;
  data_ptr[idn * stride + offset] = 1.0;
}

__host__ void ones_array_cuda(double *data_ptr, int64_t length, int64_t stride,
                              int64_t offset) {
  dim3 blockDim(1024);
  dim3 gridDim((length + blockDim.x - 1) / blockDim.x);
  ones_array_kernel<<<gridDim, blockDim>>>(data_ptr, length, stride, offset);
  cudaError_t cudaStatus = cudaGetLastError();
  HANDLE_ERROR(cudaStatus);
}

__global__ void print_ptr_ptr_kernel(double *data_ptr, double **ptr_array,
                                     int64_t *dr, int64_t *dc, size_t nbatch) {
  for (size_t i = 0; i < nbatch; i++) {
    printf("%ld-th:(%li, %li) \n", i, dr[i], dc[i]);
    for (size_t j = 0; j < dr[i]; j++) {
      for (size_t k = 0; k < dc[i]; k++) {
        printf("%f ", ptr_array[i][j * dc[i] + k]);
      }
      printf(" \n");
    }
  }
}

__global__ void print_ptr_ptr_kernel(double *data_ptr, double **ptr_array,
                                     int64_t *dr, size_t nbatch) {
  for (size_t i = 0; i < nbatch; i++) {
    printf("%ld-th:%li \n", i, dr[i]);
    for (size_t j = 0; j < dr[i]; j++) {
      printf("%f ", ptr_array[i][j]);
    }
    printf(" \n");
  }
}

__host__ void print_ptr_ptr_cuda(double *data_ptr, double **ptr_array,
                                 int64_t *dr, int64_t *dc, size_t nbatch) {
  print_ptr_ptr_kernel<<<1, 1>>>(data_ptr, ptr_array, dr, dc, nbatch);
}

__host__ void print_ptr_ptr_cuda(double *data_ptr, double **ptr_array,
                                 int64_t *dr, size_t nbatch) {
  print_ptr_ptr_kernel<<<1, 1>>>(data_ptr, ptr_array, dr, nbatch);
}

__global__ void swap_pointers_kernel(double **ptr_ptr, double **ptr_ptr_1) {
  double **tmp = ptr_ptr_1;
  tmp = ptr_ptr_1;
  ptr_ptr_1 = ptr_ptr;
  ptr_ptr = tmp;
  tmp = nullptr;
}

__host__ void swap_pointers_cuda(double **ptr_ptr, double **ptr_ptr_1) {
  swap_pointers_kernel<<<1, 1>>>(ptr_ptr, ptr_ptr_1);
}

__global__ void convert_sites_kernel(
    const int64_t *onstate, const int nphysical, const int64_t *data_index,
    const int64_t *qrow_qcol, const int64_t *qrow_qcol_index,
    const int64_t *qrow_qcol_shape, const int64_t *ista,
    const int64_t *ista_index, const int64_t *image2, const int64_t nbatch,
    int64_t *data_info, bool *sym_array) {
  int64_t idn = blockIdx.x * blockDim.x + threadIdx.x;
  if (idn >= nbatch)
    return;
  // onstate: [nbatch, nphysical * 2]
  // data_info [nbatch, nphysical, 3]
  squant::sites_sym_index(&onstate[idn * nphysical * 2], nphysical, data_index,
                          qrow_qcol, qrow_qcol_index, qrow_qcol_shape, ista,
                          ista_index, image2, nbatch, &data_info[idn],
                          &sym_array[idn]);
}

__host__ void convert_sites_cuda(const int64_t *onstate, const int nphysical,
                                 const int64_t *data_index,
                                 const int64_t *qrow_qcol,
                                 const int64_t *qrow_qcol_index,
                                 const int64_t *qrow_qcol_shape,
                                 const int64_t *ista, const int64_t *ista_index,
                                 const int64_t *image2, const int64_t nbatch,
                                 int64_t *data_info, bool *sym_array) {
  // XXX: how to allocate blockDim???, register overflow if blockDim = 1024
  dim3 blockDim(256);
  dim3 gridDim((nbatch + blockDim.x - 1) / blockDim.x);
  convert_sites_kernel<<<gridDim, blockDim>>>(
      onstate, nphysical, data_index, qrow_qcol, qrow_qcol_index,
      qrow_qcol_shape, ista, ista_index, image2, nbatch, data_info, sym_array);
  cudaError_t cudaStatus = cudaGetLastError();
  HANDLE_ERROR(cudaStatus);
}

__global__ void merge_idx_kernel(int64_t *merge_counts, const int64_t *idx,
                                 const int64_t *counts, const int64_t batch) {
  int64_t idn = blockIdx.x * blockDim.x + threadIdx.x;
  if (idn >= batch)
    return;
  // Notice: atomicadd
  merge_counts[idx[idn]] += counts[idn];
}

__host__ void merge_idx_cuda(int64_t *merge_counts, const int64_t *idx,
                             const int64_t *counts, const int64_t batch) {
  dim3 blockDim(1024);
  dim3 gridDim((batch + blockDim.x - 1) / blockDim.x);
  merge_idx_kernel<<<gridDim, blockDim>>>(merge_counts, idx, counts, batch);
  cudaError_t cudaStatus = cudaGetLastError();
  HANDLE_ERROR(cudaStatus);
}

__device__ void constrain_charts(const int64_t key, double *result) {
  // {10, 6, 14, 9, 5, 13, 11, 7, 15};
  if (key == 10) {
    result[0] = 1;
    result[1] = 0;
    result[2] = 0;
    result[3] = 0;
  } else if (key == 6) {
    result[0] = 0;
    result[1] = 0;
    result[2] = 1;
    result[3] = 0;
  } else if (key == 14) {
    result[0] = 1;
    result[1] = 0;
    result[2] = 1;
    result[3] = 0;
  } else if (key == 9) {
    result[0] = 0;
    result[1] = 1;
    result[2] = 0;
    result[3] = 0;
  } else if (key == 5) {
    result[0] = 0;
    result[1] = 0;
    result[2] = 0;
    result[3] = 1;
  } else if (key == 13) {
    result[0] = 0;
    result[1] = 1;
    result[2] = 0;
    result[3] = 1;
  } else if (key == 11) {
    result[0] = 1;
    result[1] = 1;
    result[2] = 0;
    result[3] = 0;
  } else if (key == 7) {
    result[0] = 0;
    result[1] = 0;
    result[2] = 1;
    result[3] = 1;
  } else if (key == 15) {
    result[0] = 1;
    result[1] = 1;
    result[2] = 1;
    result[3] = 1;
  }
}

__global__ void constrain_lookup_table_kernel(const int64_t *sym_index,
                                              double *result,
                                              const int64_t nbatch) {
  int64_t idn = blockIdx.x * blockDim.x + threadIdx.x;
  if (idn >= nbatch)
    return;
  constrain_charts(sym_index[idn], &result[idn * 4]);
}

__host__ void constrain_lookup_table(const int64_t *sym_index, double *result,
                                     const int64_t nbatch) {
  dim3 blockDim(1024);
  dim3 gridDim((nbatch + blockDim.x - 1) / blockDim.x);
  constrain_lookup_table_kernel<<<gridDim, blockDim>>>(sym_index, result,
                                                       nbatch);
  cudaError_t cudaStatus = cudaGetLastError();
  HANDLE_ERROR(cudaStatus);
  // cudaDeviceSynchronize();
}

template <typename IntType, int _len>
__device__ inline int compare(const IntType *mid_element, const IntType *target,
                              bool little_endian) {
  if (little_endian) {
#pragma unroll
    for (int64_t i = _len - 1; i >= 0; i--) {
      if (mid_element[i] < target[i]) {
        return -1;
      } else if (mid_element[i] > target[i]) {
        return 1;
      }
    }
  } else {
#pragma unroll
    for (int64_t i = 0; i < _len; ++i) {
      if (mid_element[i] < target[i]) {
        return -1;
      } else if (mid_element[i] > target[i]) {
        return 1;
      }
    }
  }
  return 0;
}

template <typename IntType, int _len>
__device__ int64_t BigInteger_device(const IntType *arr, const IntType *target,
                                     const int64_t arr_length,
                                     bool little_endian = true) {
  // arr: [arr_length, targe_length] 2D array but arr is point not point-point
  // arr is array of the great uint64 or others [12, 13] => 2**64 + 12
  // target: [targe_length]
  // little_endian: [12, 13] => 13 * 2**64 + 12
  // big_endian: [12, 13] => 12 * 2**64 + 12
  int64_t left = 0;
  int64_t right = arr_length - 1;

  while (left <= right) {
    int64_t mid = left + (right - left) / 2;
    int64_t mid_index = mid * _len;
    const IntType *mid_element = &arr[mid_index];
    int result = compare<IntType, _len>(mid_element, target, little_endian);

    if (result == 0) {
      return mid;
    } else if (result < 0) {
      left = mid + 1;
    } else {
      right = mid - 1;
    }
  }

  return -1;
}

template <int _len>
__global__ void
BigInteger_kernel(const unsigned long *arr, const unsigned long *target,
                  int64_t *result, bool *mask, const int64_t nbatch,
                  const int64_t arr_length, const int64_t target_length,
                  bool little_endian) {
  int64_t idn = blockIdx.x * blockDim.x + threadIdx.x;
  if (idn >= nbatch)
    return;
  int64_t x = BigInteger_device<unsigned long, MAX_SORB_LEN>(
      arr, &target[idn * _len], arr_length, little_endian);
  result[idn] = x;
  if (x == -1) {
    mask[idn] = false;
  }
};

__host__ void binary_search_BigInteger_cuda(
    const unsigned long *arr, const unsigned long *target, int64_t *result,
    bool *mask, const int64_t nbatch, const int64_t arr_length,
    const int64_t target_length = 1, bool little_endian = true) {
  dim3 blockDim(256);
  dim3 gridDim((nbatch + blockDim.x - 1) / blockDim.x);
  BigInteger_kernel<MAX_SORB_LEN>
      <<<gridDim, blockDim>>>(arr, target, result, mask, nbatch, arr_length,
                              target_length, little_endian);
  cudaError_t cudaStatus = cudaGetLastError();
  HANDLE_ERROR(cudaStatus);
}

__device__ int uniform_int(curandState *state, int ncomb) {
  unsigned int threshold = -ncomb % ncomb;
  unsigned int r;
  do {
    r = curand(state);
  } while (r < threshold);
  return r % ncomb;
}

// This is pretty slower using philox method
// aten/src/ATen/native/cuda/Randperm.cuh
template <int _len>
__global__ void
spin_flip_rand_kernel(unsigned long *bra, const int32_t *merged, const int sorb,
                      const int nele, const int noA, const int noB,
                      const int64_t nbatch, const int ncomb, const int seed) {
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= nbatch) {
    return;
  }
  curandStateXORWOW state;
  curand_init(seed, idx, 0, &state);
  int r0 = uniform_int(&state, ncomb + 1); // [0, ncomb]
  int idx_lst[5] = {0};
  auto offset0 = idx * sorb;
  auto offset1 = idx * _len;
  // printf("idx: %d seed: %d\n", idx, r0);
  if (r0 == 0) {
    return;
  }
  squant::unpack_SinglesDoubles_cuda(sorb, noA, noB, r0 - 1, idx_lst);
  for (int j = 0; j < 4; j++) {
    auto idy = merged[offset0 + idx_lst[j]];
    BIT_FLIP(bra[offset1 + idy / 64], idy % 64);
  }
}

__host__ void
squant::spin_flip_rand_cuda_impl(unsigned long *bra, const int32_t *merged,
                                 const int sorb, const int nele, const int noA,
                                 const int noB, const int64_t nbatch,
                                 const int ncomb, const int seed) {
  dim3 blockDim(256);
  dim3 gridDim((nbatch + blockDim.x - 1) / blockDim.x);
  spin_flip_rand_kernel<MAX_SORB_LEN><<<gridDim, blockDim>>>(
      bra, merged, sorb, nele, noA, noB, nbatch, ncomb, seed);
  cudaError_t cudaStatus = cudaGetLastError();
  HANDLE_ERROR(cudaStatus);
}
