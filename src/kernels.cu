#include "kernels.cuh"
#include <algorithm>
#include <iostream>
#include <mma.h>
#include <vector>

__global__ void dequantizeProjectionKernel(const int8_t* matrix, const float* scales, bf16* scratch, int count, int cols) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < count) {
    scratch[i] = __float2bfloat16_rn(static_cast<float>(matrix[i]) * scales[i / cols]);
  }
}

void dequantizeProjection(const int8_t* matrix, const float* scales, bf16* scratch, int rows, int cols, cudaStream_t stream) {
  constexpr int threads = 256;
  const int count = rows * cols;
  dequantizeProjectionKernel<<<(count + threads - 1) / threads, threads, 0, stream>>>(matrix, scales, scratch, count, cols);

  cudaError error = cudaGetLastError();
  if(error != cudaError::cudaSuccess) {
    std::cerr << "CUDA last error in dequantizeProjection: " << cudaGetErrorString(error) << std::endl;
  }
}

__global__ void embeddingGatherKernel(int* gpu_input_tokens, bf16* gpu_input_embeds, bf16* embed_tokens, int num_input_tokens) {
  int workIdx = blockIdx.x*E_DIM + threadIdx.x;
  if(workIdx < num_input_tokens*E_DIM) {
    gpu_input_embeds[workIdx] = embed_tokens[gpu_input_tokens[blockIdx.x]*E_DIM + threadIdx.x];
    gpu_input_embeds[workIdx + E_DIM/2] = embed_tokens[gpu_input_tokens[blockIdx.x]*E_DIM + threadIdx.x + E_DIM/2];
  }
}

void embeddingGather(int* gpu_input_tokens, bf16* gpu_input_embeds, bf16* embed_tokens, int num_input_tokens) {
  embeddingGatherKernel<<<num_input_tokens, E_DIM/2>>>(gpu_input_tokens, gpu_input_embeds, embed_tokens, num_input_tokens);

  cudaError error = cudaGetLastError();
  if(error!=cudaError::cudaSuccess) {
    std::cerr << "CUDA last error: " << cudaGetErrorString(error) << std::endl;
  }
}

static float h_rms_norm_eps = 1e-5f;

void setRmsNormEps(float eps) {
  if(eps > 0.0f) h_rms_norm_eps = eps;
}

__global__ void rmsNormKernel(bf16* input, bf16* output, bf16* norm_weights, int num_tokens, float eps) {
  __shared__ float rms_vector[E_DIM/2]; // array shared among all threads of a block

  int workIdx = threadIdx.x + blockIdx.x*E_DIM;
  if(workIdx < num_tokens*E_DIM) {
    rms_vector[threadIdx.x] = (float)input[workIdx]*(float)input[workIdx] + (float)input[workIdx+E_DIM/2]*(float)input[workIdx+E_DIM/2];
    __syncthreads(); // threads block untill all have reached this point

    for(int i=1; i < E_DIM/2; i*=2) {
      if(threadIdx.x % (i*2) == 0) {
        rms_vector[threadIdx.x] = rms_vector[threadIdx.x] + rms_vector[threadIdx.x+i];
      }
      __syncthreads();
    }

    if(threadIdx.x==0) rms_vector[0] = sqrtf( (rms_vector[0] / E_DIM) + eps);
    __syncthreads();

    output[workIdx] = (bf16)( ((float)input[workIdx]/rms_vector[0]) * (float)norm_weights[threadIdx.x]);
    output[workIdx+E_DIM/2] = (bf16)(((float)input[workIdx+E_DIM/2]/rms_vector[0]) * (float)norm_weights[threadIdx.x+E_DIM/2]);
  }

}

void rmsNorm(bf16* input, bf16* output, bf16* norm_weights, int num_tokens) {
  rmsNormKernel<<<num_tokens, E_DIM/2>>>(input, output, norm_weights, num_tokens, h_rms_norm_eps);
  cudaError error = cudaGetLastError();
  if(error != cudaError::cudaSuccess) {
    std::cerr << "CUDA last error : " << cudaGetErrorString(error) << std::endl;
  }
}

__global__ void softmaxKernel(bf16* input, int num_tokens) {
  // parallel reduction
  __shared__ float m[MAX_NUM_THREAD];
  __shared__ float d[MAX_NUM_THREAD];

  int workIdx = blockIdx.x*num_tokens + threadIdx.x;
  float token = (float)input[workIdx];

  m[threadIdx.x] = token;
  d[threadIdx.x] = 1.0f;
  __syncthreads();

  // binary tree types
  for(int i=1; i<num_tokens; i*=2) {
    if(threadIdx.x % (i*2) == 0 && threadIdx.x + i < num_tokens) {
      float m_a = m[threadIdx.x];
      float d_a = d[threadIdx.x];
      float m_b = m[threadIdx.x+i];
      float d_b = d[threadIdx.x+i];

      float m_new = fmaxf(m_a, m_b);
      float d_new = d_a*expf(m_a-m_new) + d_b*expf(m_b - m_new);

      m[threadIdx.x] = m_new;
      d[threadIdx.x] = d_new;
    }
    __syncthreads();
  }

  input[workIdx] = (bf16)(expf(token - m[0]) / d[0]);
}

void softmax(bf16* input, int num_tokens) {
  if(num_tokens > MAX_NUM_THREAD) {
    std::cerr << "Can't launch more than " << MAX_NUM_THREAD << " threads on current GPU";
    return;
  }

  // each attention head has a (num_tokens, num_tokens) matrix (Q * Kt)
  // each row of each matrix gets its own block containing num_tokens threads
  softmaxKernel<<<num_tokens*NUM_Q_HEADS, num_tokens>>>(input, num_tokens);
  cudaError error = cudaGetLastError();
  if (error != cudaError::cudaSuccess)
  {
    std::cerr << "CUDA last error: " << cudaGetErrorString(error) << std::endl;
  }
}

__global__ void residualKernel(bf16* input, bf16* residual) {
  int workIdx = threadIdx.x + blockIdx.x*E_DIM;
  input[workIdx] += residual[workIdx];
  input[workIdx+E_DIM/2] += residual[workIdx+E_DIM/2];
}

void residualAdd(bf16* input, bf16* residual, int num_tokens) {
  residualKernel<<<num_tokens, E_DIM/2>>>(input, residual);
  cudaError error = cudaGetLastError();
  if(error != cudaError::cudaSuccess) std::cerr << "CUDA last error : " << cudaGetErrorString(error) << std::endl;
}

__global__ void siluKernel(bf16* a, bf16* b) {
  int workIdx = blockIdx.x*INTERMEDIATE_DIM + threadIdx.x;
  for(int i=0; i<INTERMEDIATE_DIM; i += MAX_NUM_THREAD) {
    a[workIdx+i] = (bf16)((float)a[workIdx + i]*(1/(1 + expf(-(float)a[workIdx + i]))) * (float)b[workIdx + i]);
  }
}

void silu(bf16* a, bf16* b, int num_tokens) {
  siluKernel<<<num_tokens, MAX_NUM_THREAD>>>(a, b);
  cudaError error = cudaGetLastError();
  if(error != cudaError::cudaSuccess) std::cerr << "CUDA last error : " << cudaGetErrorString(error) << std::endl;

}

__global__ void causalMaskKernel(bf16* input, int num_tokens) {
  if( threadIdx.x + blockIdx.x*blockDim.x >= num_tokens*num_tokens*NUM_Q_HEADS) return;

  int column = threadIdx.x;
  int row = blockIdx.x%num_tokens;
  int workIdx = threadIdx.x + blockIdx.x*num_tokens;
  if(column > row) input[workIdx] = -INF;
}

void causalMask(bf16* input, int num_tokens) {
  if(num_tokens > MAX_NUM_THREAD) {
    std::cerr << "Can't launch more than " << MAX_NUM_THREAD << " threads on this GPU, Causal mask kernel not launched";
    return;
  }

  causalMaskKernel<<<num_tokens * NUM_Q_HEADS, num_tokens>>>(input, num_tokens);
  cudaError error = cudaGetLastError();
  if(error != cudaError::cudaSuccess) std::cerr << "CUDA last error : " << cudaGetErrorString(error) << std::endl;

}

__global__ void flashAttentionPrefillKernel(const bf16* __restrict__ q,
                                            const bf16* __restrict__ k,
                                            const bf16* __restrict__ v,
                                            bf16* __restrict__ out,
                                            int num_tokens, float scale) {
  __shared__ bf16  Qs[FA_BR][HEAD_DIM];
  __shared__ bf16  Ks[FA_BC][HEAD_DIM + 2]; // padded, an unpadded row stride is exactly 32 banks
  __shared__ bf16  Vs[FA_BC][HEAD_DIM];
  __shared__ float Ss[FA_BR][FA_BC];        // the score tile, never written to HBM
  __shared__ float Os[FA_BR][HEAD_DIM];     // output accumulator, normalized only at the end
  __shared__ float ms[FA_BR];               // running max per query row
  __shared__ float ds[FA_BR];               // running sum of exp per query row
  __shared__ float as[FA_BR];               // exp(m_old - m_new), this tile's rescale factor

  const int q0     = blockIdx.x*FA_BR;
  const int q_head = blockIdx.y;
  const int k_head = q_head / GQA_Q_TO_K_RATIO;

  const int tx  = threadIdx.x;
  const int ty  = threadIdx.y;
  const int tid = ty*32 + tx;

  const bf16* q_base = q + (size_t)q0*E_DIM + q_head*HEAD_DIM;
  const bf16* k_base = k + k_head*HEAD_DIM;
  const bf16* v_base = v + k_head*HEAD_DIM;

  for(int e=tid; e<FA_BR*HEAD_DIM; e+=FA_THREADS) {
    int i = e/HEAD_DIM, c = e%HEAD_DIM;
    Qs[i][c] = (q0+i < num_tokens) ? q_base[(size_t)i*E_DIM + c] : (bf16)0.0f;
    Os[i][c] = 0.0f;
  }
  if(tid < FA_BR) {
    ms[tid] = -INF;
    ds[tid] = 0.0f;
  }
  __syncthreads();

  const int kv_end = (q0 + FA_BR < num_tokens) ? q0 + FA_BR : num_tokens;

  for(int kv0=0; kv0<kv_end; kv0+=FA_BC) {
    for(int e=tid; e<FA_BC*HEAD_DIM; e+=FA_THREADS) {
      int j = e/HEAD_DIM, c = e%HEAD_DIM;
      bool live = (kv0+j) < num_tokens;
      Ks[j][c] = live ? k_base[(size_t)(kv0+j)*KV_DIM + c] : (bf16)0.0f;
      Vs[j][c] = live ? v_base[(size_t)(kv0+j)*KV_DIM + c] : (bf16)0.0f;
    }
    __syncthreads();

    // S = Q @ Kt * scale, masked. the scale cublas used to fold into alpha lives here now
    for(int i=ty; i<FA_BR; i+=FA_THREADS/32) {
      float acc = 0.0f;
      for(int c=0; c<HEAD_DIM; c++) acc += (float)Qs[i][c] * (float)Ks[tx][c];

      int q_pos = q0 + i, k_pos = kv0 + tx;
      Ss[i][tx] = (q_pos < num_tokens && k_pos <= q_pos) ? acc*scale : -INF;
    }
    __syncthreads();

    for(int i=ty; i<FA_BR; i+=FA_THREADS/32) {
      float s = Ss[i][tx];

      float tile_max = s;
      for(int off=16; off>0; off>>=1) tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, off));

      float m_old = ms[i];
      float m_new = fmaxf(m_old, tile_max);

      float p = (m_new == -INF) ? 0.0f : expf(s - m_new);
      Ss[i][tx] = p;

      float tile_sum = p;
      for(int off=16; off>0; off>>=1) tile_sum += __shfl_xor_sync(0xffffffff, tile_sum, off);

      if(tx == 0) {
        float alpha = (m_new == -INF) ? 1.0f : expf(m_old - m_new);
        as[i] = alpha;                        // Os still needs it after ms[i] is overwritten
        ds[i] = ds[i]*alpha + tile_sum;
        ms[i] = m_new;
      }
    }
    __syncthreads();

    for(int e=tid; e<FA_BR*HEAD_DIM; e+=FA_THREADS) {
      int i = e/HEAD_DIM, c = e%HEAD_DIM;
      float acc = 0.0f;
      for(int j=0; j<FA_BC; j++) acc += Ss[i][j] * (float)Vs[j][c];
      Os[i][c] = Os[i][c]*as[i] + acc;
    }
    __syncthreads();
  }

  bf16* o_base = out + (size_t)q0*E_DIM + q_head*HEAD_DIM;
  for(int e=tid; e<FA_BR*HEAD_DIM; e+=FA_THREADS) {
    int i = e/HEAD_DIM, c = e%HEAD_DIM;
    if(q0+i >= num_tokens) continue;
    o_base[(size_t)i*E_DIM + c] = (bf16)(Os[i][c] / ds[i]);
  }
}

void flashAttentionPrefill(const bf16* q, const bf16* k, const bf16* v,
                           bf16* out, int num_tokens) {
  if(num_tokens < 1) return;

  dim3 grid((num_tokens + FA_BR - 1)/FA_BR, NUM_Q_HEADS);
  dim3 block(32, FA_THREADS/32);
  flashAttentionPrefillKernel<<<grid, block>>>(q, k, v, out, num_tokens, 1.0f/SQRT_HEAD_DIM);

  cudaError error = cudaGetLastError();
  if(error != cudaError::cudaSuccess) {
    std::cerr << "CUDA last error in flashAttentionPrefill: " << cudaGetErrorString(error) << std::endl;
  }
}

__global__ void flashAttentionPrefillWmmaKernel(const bf16* __restrict__ q,
                                                const bf16* __restrict__ k,
                                                const bf16* __restrict__ v,
                                                bf16* __restrict__ out,
                                                int num_tokens, float scale) {
  using namespace nvcuda;

  __shared__ bf16  Qs[FA_BR][HEAD_DIM];
  __shared__ bf16  Ks[FA_BC][HEAD_DIM];
  __shared__ bf16  Vs[FA_BC][HEAD_DIM];
  __shared__ float Ss[FA_BR][FA_BC];
  __shared__ bf16  Ps[FA_BR][FA_BC];
  __shared__ float Os[FA_BR][HEAD_DIM];
  __shared__ float ms[FA_BR];
  __shared__ float ds[FA_BR];
  __shared__ float as[FA_BR];

  const int q0     = blockIdx.x*FA_BR;
  const int q_head = blockIdx.y;
  const int k_head = q_head / GQA_Q_TO_K_RATIO;

  const int tx  = threadIdx.x;
  const int ty  = threadIdx.y;
  const int tid = ty*32 + tx;

  const bf16* q_base = q + (size_t)q0*E_DIM + q_head*HEAD_DIM;
  const bf16* k_base = k + k_head*HEAD_DIM;
  const bf16* v_base = v + k_head*HEAD_DIM;

  for(int e=tid; e<FA_BR*HEAD_DIM; e+=FA_THREADS) {
    int i = e/HEAD_DIM, c = e%HEAD_DIM;
    Qs[i][c] = (q0+i < num_tokens) ? q_base[(size_t)i*E_DIM + c] : (bf16)0.0f;
    Os[i][c] = 0.0f;
  }
  if(tid < FA_BR) {
    ms[tid] = -INF;
    ds[tid] = 0.0f;
  }
  __syncthreads();

  const int kv_end = (q0 + FA_BR < num_tokens) ? q0 + FA_BR : num_tokens;

  for(int kv0=0; kv0<kv_end; kv0+=FA_BC) {
    for(int e=tid; e<FA_BC*HEAD_DIM; e+=FA_THREADS) {
      int j = e/HEAD_DIM, c = e%HEAD_DIM;
      bool live = (kv0+j) < num_tokens;
      Ks[j][c] = live ? k_base[(size_t)(kv0+j)*KV_DIM + c] : (bf16)0.0f;
      Vs[j][c] = live ? v_base[(size_t)(kv0+j)*KV_DIM + c] : (bf16)0.0f;
    }
    __syncthreads();

    if(ty < (FA_BR/16)*(FA_BC/16)) {
      int i_tile = ty / (FA_BC/16);
      int j_tile = ty % (FA_BC/16);

      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      wmma::fill_fragment(acc, 0.0f);

      for(int kt=0; kt<HEAD_DIM/16; kt++) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> b;
        wmma::load_matrix_sync(a, &Qs[i_tile*16][kt*16], HEAD_DIM);
        wmma::load_matrix_sync(b, &Ks[j_tile*16][kt*16], HEAD_DIM);
        wmma::mma_sync(acc, a, b, acc);
      }
      wmma::store_matrix_sync(&Ss[i_tile*16][j_tile*16], acc, FA_BC, wmma::mem_row_major);
    }
    __syncthreads();

    for(int i=ty; i<FA_BR; i+=FA_THREADS/32) {
      int q_pos = q0 + i, k_pos = kv0 + tx;
      float s = (q_pos < num_tokens && k_pos <= q_pos) ? Ss[i][tx]*scale : -INF;

      float tile_max = s;
      for(int off=16; off>0; off>>=1) tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, off));

      float m_old = ms[i];
      float m_new = fmaxf(m_old, tile_max);
      float p = (m_new == -INF) ? 0.0f : expf(s - m_new);
      Ps[i][tx] = (bf16)p;

      float tile_sum = p;
      for(int off=16; off>0; off>>=1) tile_sum += __shfl_xor_sync(0xffffffff, tile_sum, off);

      if(tx == 0) {
        float alpha = (m_new == -INF) ? 1.0f : expf(m_old - m_new);
        as[i] = alpha;
        ds[i] = ds[i]*alpha + tile_sum;
        ms[i] = m_new;
      }
    }
    __syncthreads();

    for(int e=tid; e<FA_BR*HEAD_DIM; e+=FA_THREADS) {
      int i = e/HEAD_DIM, c = e%HEAD_DIM;
      Os[i][c] *= as[i];
    }
    __syncthreads();

    {
      int i_tile = ty / (HEAD_DIM/16);
      int c_tile = ty % (HEAD_DIM/16);

      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      wmma::load_matrix_sync(acc, &Os[i_tile*16][c_tile*16], HEAD_DIM, wmma::mem_row_major);

      for(int jt=0; jt<FA_BC/16; jt++) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> b;
        wmma::load_matrix_sync(a, &Ps[i_tile*16][jt*16], FA_BC);
        wmma::load_matrix_sync(b, &Vs[jt*16][c_tile*16], HEAD_DIM);
        wmma::mma_sync(acc, a, b, acc);
      }
      wmma::store_matrix_sync(&Os[i_tile*16][c_tile*16], acc, HEAD_DIM, wmma::mem_row_major);
    }
    __syncthreads();
  }

  bf16* o_base = out + (size_t)q0*E_DIM + q_head*HEAD_DIM;
  for(int e=tid; e<FA_BR*HEAD_DIM; e+=FA_THREADS) {
    int i = e/HEAD_DIM, c = e%HEAD_DIM;
    if(q0+i >= num_tokens) continue;
    o_base[(size_t)i*E_DIM + c] = (bf16)(Os[i][c] / ds[i]);
  }
}

void flashAttentionPrefillWmma(const bf16* q, const bf16* k, const bf16* v,
                               bf16* out, int num_tokens) {
  if(num_tokens < 1) return;

  dim3 grid((num_tokens + FA_BR - 1)/FA_BR, NUM_Q_HEADS);
  dim3 block(32, FA_THREADS/32);
  flashAttentionPrefillWmmaKernel<<<grid, block>>>(q, k, v, out, num_tokens, 1.0f/SQRT_HEAD_DIM);

  cudaError error = cudaGetLastError();
  if(error != cudaError::cudaSuccess) {
    std::cerr << "CUDA last error in flashAttentionPrefillWmma: " << cudaGetErrorString(error) << std::endl;
  }
}

__global__ void pagedFlashAttentionPrefillWmmaKernel(roPtr<bf16> kv_cache, roPtr<int> block_table, roPtr<bf16> q,
                                                     bf16* __restrict__ out, int layer, int slot, int start_pos,
                                                     int chunk_len, int total_blocks, float scale) {
  using namespace nvcuda;

  __shared__ bf16  Qs[FA_BR][HEAD_DIM];
  __shared__ bf16  Ks[FA_BC][HEAD_DIM];
  __shared__ bf16  Vs[FA_BC][HEAD_DIM];
  __shared__ float Ss[FA_BR][FA_BC];
  __shared__ bf16  Ps[FA_BR][FA_BC];
  __shared__ float Os[FA_BR][HEAD_DIM];
  __shared__ float ms[FA_BR];
  __shared__ float ds[FA_BR];
  __shared__ float as[FA_BR];

  const int q0     = blockIdx.x*FA_BR;
  const int q_head = blockIdx.y;
  const int k_head = q_head / GQA_Q_TO_K_RATIO;

  const int tx  = threadIdx.x;
  const int ty  = threadIdx.y;
  const int tid = ty*32 + tx;

  const bf16* q_base = q + (size_t)q0*E_DIM + q_head*HEAD_DIM;

  for(int e=tid; e<FA_BR*HEAD_DIM; e+=FA_THREADS) {
    int i = e/HEAD_DIM, c = e%HEAD_DIM;
    Qs[i][c] = (q0+i < chunk_len) ? q_base[(size_t)i*E_DIM + c] : (bf16)0.0f;
    Os[i][c] = 0.0f;
  }
  if(tid < FA_BR) {
    ms[tid] = -INF;
    ds[tid] = 0.0f;
  }
  __syncthreads();

  const int chunk_end = start_pos + chunk_len;
  const int kv_end = (start_pos + q0 + FA_BR < chunk_end) ? (start_pos + q0 + FA_BR) : chunk_end;

  for(int kv0=0; kv0<kv_end; kv0+=FA_BC) {
    for(int e=tid; e<FA_BC*HEAD_DIM; e+=FA_THREADS) {
      int j = e/HEAD_DIM, c = e%HEAD_DIM;
      int k_pos = kv0 + j;
      if (k_pos < kv_end) {
        int logical_block = k_pos / BLOCK_TOKEN_COUNT;
        int token_in_block = k_pos % BLOCK_TOKEN_COUNT;
        int physical_block = block_table[(size_t)slot * MAX_BLOCKS_PER_SEQ + logical_block];
        const bf16* block_base = kv_cache + ((size_t)layer * total_blocks + physical_block) * 2 * KV_SLAB_ELEMS;
        size_t in_slab_offset = ((size_t)k_head * BLOCK_TOKEN_COUNT + token_in_block) * HEAD_DIM + c;
        Ks[j][c] = block_base[in_slab_offset];
        Vs[j][c] = block_base[KV_SLAB_ELEMS + in_slab_offset];
      } else {
        Ks[j][c] = (bf16)0.0f;
        Vs[j][c] = (bf16)0.0f;
      }
    }
    __syncthreads();

    if(ty < (FA_BR/16)*(FA_BC/16)) {
      int i_tile = ty / (FA_BC/16);
      int j_tile = ty % (FA_BC/16);

      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      wmma::fill_fragment(acc, 0.0f);

      for(int kt=0; kt<HEAD_DIM/16; kt++) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::col_major> b;
        wmma::load_matrix_sync(a, &Qs[i_tile*16][kt*16], HEAD_DIM);
        wmma::load_matrix_sync(b, &Ks[j_tile*16][kt*16], HEAD_DIM);
        wmma::mma_sync(acc, a, b, acc);
      }
      wmma::store_matrix_sync(&Ss[i_tile*16][j_tile*16], acc, FA_BC, wmma::mem_row_major);
    }
    __syncthreads();

    for(int i=ty; i<FA_BR; i+=FA_THREADS/32) {
      int q_pos = start_pos + q0 + i, k_pos = kv0 + tx;
      float s = (q0 + i < chunk_len && k_pos <= q_pos) ? Ss[i][tx] * scale : -INF;

      float tile_max = s;
      for(int off=16; off>0; off>>=1) tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, off));

      float m_old = ms[i];
      float m_new = fmaxf(m_old, tile_max);
      float p = (m_new == -INF) ? 0.0f : expf(s - m_new);
      Ps[i][tx] = (bf16)p;

      float tile_sum = p;
      for(int off=16; off>0; off>>=1) tile_sum += __shfl_xor_sync(0xffffffff, tile_sum, off);

      if(tx == 0) {
        float alpha = (m_new == -INF) ? 1.0f : expf(m_old - m_new);
        as[i] = alpha;
        ds[i] = ds[i]*alpha + tile_sum;
        ms[i] = m_new;
      }
    }
    __syncthreads();

    for(int e=tid; e<FA_BR*HEAD_DIM; e+=FA_THREADS) {
      int i = e/HEAD_DIM, c = e%HEAD_DIM;
      Os[i][c] *= as[i];
    }
    __syncthreads();

    {
      int i_tile = ty / (HEAD_DIM/16);
      int c_tile = ty % (HEAD_DIM/16);

      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      wmma::load_matrix_sync(acc, &Os[i_tile*16][c_tile*16], HEAD_DIM, wmma::mem_row_major);

      for(int jt=0; jt<FA_BC/16; jt++) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, bf16, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, bf16, wmma::row_major> b;
        wmma::load_matrix_sync(a, &Ps[i_tile*16][jt*16], FA_BC);
        wmma::load_matrix_sync(b, &Vs[jt*16][c_tile*16], HEAD_DIM);
        wmma::mma_sync(acc, a, b, acc);
      }
      wmma::store_matrix_sync(&Os[i_tile*16][c_tile*16], acc, HEAD_DIM, wmma::mem_row_major);
    }
    __syncthreads();
  }

  bf16* o_base = out + (size_t)q0*E_DIM + q_head*HEAD_DIM;
  for(int e=tid; e<FA_BR*HEAD_DIM; e+=FA_THREADS) {
    int i = e/HEAD_DIM, c = e%HEAD_DIM;
    if(q0+i >= chunk_len) continue;
    o_base[(size_t)i*E_DIM + c] = (bf16)(Os[i][c] / ds[i]);
  }
}

void pagedFlashAttentionPrefillWmma(roPtr<bf16> kv_cache, roPtr<int> block_table, roPtr<bf16> q,
                                    bf16* out, int layer, int slot, int start_pos,
                                    int chunk_len, int total_blocks) {
  if(chunk_len < 1) return;

  dim3 grid((chunk_len + FA_BR - 1)/FA_BR, NUM_Q_HEADS);
  dim3 block(32, FA_THREADS/32);
  pagedFlashAttentionPrefillWmmaKernel<<<grid, block>>>(kv_cache, block_table, q, out, layer, slot, start_pos, chunk_len,
                                                        total_blocks, 1.0f / SQRT_HEAD_DIM);

  cudaError error = cudaGetLastError();
  if(error != cudaError::cudaSuccess) {
    std::cerr << "CUDA last error in pagedflashAttentionPrefillWmma: " << cudaGetErrorString(error) << std::endl;
  }
}

void init_rope_frequencies(
  int head_dim, int max_seq_len, float rope_theta, // usually 10000
  float factor, float low_freq_factor,
  float high_freq_factor, int original_max_len) {

  int half_dim = head_dim/2;
  std::vector<float> inv_freq(half_dim);
  for(int i=0; i<half_dim; i++) {
    inv_freq[i] = 1.0f / std::pow(rope_theta, (2.0f*i)/head_dim);
  }

  // RoPE frequency scaling for extended context.
  float low_freq_wavelen = (float)original_max_len / low_freq_factor;
  float high_freq_wavelen = (float)original_max_len / high_freq_factor;

  std::vector<float> inv_freq_llama = inv_freq;

  for(int i=0; i<half_dim; i++) {
    float wavelen = 2.0f*M_PI / inv_freq[i];
    if(wavelen > low_freq_wavelen) inv_freq_llama[i] = inv_freq[i] / factor;
    else if(wavelen >= high_freq_wavelen) {
      float smooth = ((float)original_max_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
      inv_freq_llama[i] = (1.0f - smooth) * (inv_freq[i] / factor) + smooth * inv_freq[i];
    }
  }

  std::vector<float> cos_table(max_seq_len * head_dim);
    std::vector<float> sin_table(max_seq_len * head_dim);

  for (int pos = 0; pos < max_seq_len; pos++) {
    for (int i = 0; i < half_dim; i++) {
      float angle = pos * inv_freq_llama[i];
      float c = std::cos(angle);
      float s = std::sin(angle);
      cos_table[pos * head_dim + 2 * i] = c;
      cos_table[pos * head_dim + 2 * i + 1] = c;
      sin_table[pos * head_dim + 2 * i] = s;
      sin_table[pos * head_dim + 2 * i + 1] = s;
    }
  }

  cudaMalloc(&d_cos_table, max_seq_len * head_dim * sizeof(float));
  cudaMalloc(&d_sin_table, max_seq_len * head_dim * sizeof(float));
  cudaMemcpy(d_cos_table, cos_table.data(), max_seq_len * head_dim * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_sin_table, sin_table.data(), max_seq_len * head_dim * sizeof(float), cudaMemcpyHostToDevice);

}

void free_rope_frequencies(void)
{
  if (d_cos_table) {
     cudaFree(d_cos_table);
     d_cos_table = nullptr;
  }
  if (d_sin_table) {
     cudaFree(d_sin_table);
     d_sin_table = nullptr;
  }
}

__global__ void ropeKernel(bf16* input, int num_tokens, int proj_dim,
                                  int head_dim, const float* cos_table, const float* sin_table)
{
    int token_idx = blockIdx.x;
    int tid = threadIdx.x;
    int half_proj = proj_dim / 2;
    int half_dim = head_dim / 2;

    if (tid >= half_proj) return;

    int head_idx = tid / half_dim;
    int pair_idx = tid % half_dim;

    int base = token_idx * proj_dim + head_idx * head_dim;
    int idx1 = base + pair_idx;
    int idx2 = base + pair_idx + half_dim;

    float x1 = (float)input[idx1];
    float x2 = (float)input[idx2];

    int table_idx = token_idx * head_dim + pair_idx * 2;
    float c = cos_table[table_idx];
    float s = sin_table[table_idx];

    input[idx1] = (bf16)(x1 * c - x2 * s);
    input[idx2] = (bf16)(x1 * s + x2 * c);
}

void rope(bf16* input, int num_tokens, int proj_dim) {
  int num_threads = proj_dim / 2;
  if(num_threads > MAX_NUM_THREAD) {
    std::cerr << "Can't launch more than " << MAX_NUM_THREAD << " threads on this GPU, RoPE kernel not launched";
    return;
  }

  ropeKernel<<<num_tokens, num_threads>>>(input, num_tokens, proj_dim, HEAD_DIM, d_cos_table, d_sin_table);
  cudaError error = cudaGetLastError();
  if(error != cudaError::cudaSuccess) std::cerr << "CUDA last error : " << cudaGetErrorString(error) << std::endl;

}


__global__ void kvCacheScatterKernel(bf16* kv_cache, roPtr<int> block_table, roPtr<bf16> k_proj, roPtr<bf16> v_proj,
                                     roPtr<int> slots, roPtr<int> positions, int layer, int total_blocks) {
  // one block works to copy one layer's kv cache of one token
  // each thread copies 16 contiguous bytes for k cache and 16 contiguous bytes for v cache
  // thus kv_dim bf16s are divided into (kv_dim * 2 / 16) 16-byte groups which equals the thread count in a block

  int batch_token_idx  = blockIdx.x;
  const int byte_group = threadIdx.x;

  constexpr int VECS_PER_HEAD = HEAD_DIM / 8;               // no. of threads per kv head
  const int head_idx          = byte_group / VECS_PER_HEAD; // index of the kv head from which the thread will copy
  const int dim_offset        = (byte_group % VECS_PER_HEAD) * 8;

  const int slot           = slots[batch_token_idx];
  const int position       = positions[batch_token_idx];
  const int logical_block  = position / BLOCK_TOKEN_COUNT;
  const int token_in_block = position % BLOCK_TOKEN_COUNT;
  const int physical_block = block_table[(size_t)slot * MAX_BLOCKS_PER_SEQ + logical_block];

  bf16* physical_block_base = kv_cache + ((size_t)layer * total_blocks + physical_block) * 2 * KV_SLAB_ELEMS;

  const size_t in_slab_offset = ((size_t)head_idx * BLOCK_TOKEN_COUNT + token_in_block) * HEAD_DIM + dim_offset;

  bf16* dst_k = physical_block_base + in_slab_offset;
  bf16* dst_v = physical_block_base + KV_SLAB_ELEMS + in_slab_offset;

  const size_t src_offset = (size_t)batch_token_idx * KV_DIM + byte_group * 8;
  const bf16* src_k = k_proj + src_offset;
  const bf16* src_v = v_proj + src_offset;

  *reinterpret_cast<uint4*>(dst_k) = *reinterpret_cast<const uint4*>(src_k);
  *reinterpret_cast<uint4*>(dst_v) = *reinterpret_cast<const uint4*>(src_v);
}

void kvCacheScatter(bf16* kv_cache, roPtr<int> block_table, roPtr<bf16> k_proj, roPtr<bf16> v_proj,
                    int layer, roPtr<int> slots, roPtr<int> positions, int num_rows, int total_blocks) {
  if(num_rows < 1) return;

  kvCacheScatterKernel<<<num_rows, KV_DIM/8>>>(kv_cache, block_table, k_proj, v_proj, slots, positions, layer, total_blocks);
  cudaError error = cudaGetLastError();
  if(error != cudaError::cudaSuccess) {
    std::cerr << "CUDA last error in kvCacheScatter: " << cudaGetErrorString(error) << std::endl;
  }
}

__global__ void pagedGQAKernel(roPtr<bf16> kv_cache, roPtr<int> block_table, roPtr<bf16> q_proj, bf16* attn_out,
                               int layer, roPtr<int> slots, roPtr<int> positions, int total_blocks) {
  int batch_idx = blockIdx.z;
  int group = blockIdx.y; // which group out of the NUM_K_HEADS gqa groups this block works on
  int seq_len = positions[batch_idx] + 1; // add 1 since decode updates seq_len later but the token has already been added to the kv cache
  const int slot = slots[batch_idx];

  const bf16* q_group_ptr = q_proj + batch_idx * E_DIM + group * GQA_Q_TO_K_RATIO * HEAD_DIM;
  const int q_head = threadIdx.y;
  const int lane = threadIdx.x;

  float m = -INF;
  float d = 0.0f;
  float scale = 1.0f / SQRT_HEAD_DIM;
  float qv[HEAD_DIM / 32], acc[HEAD_DIM / 32];

  #pragma unroll
  for(int i = 0; i < HEAD_DIM / 32; i++) {
    qv[i] = float(*(q_group_ptr + q_head * HEAD_DIM + lane + 32 * i));
    acc[i] = 0.0f;
  }

  for(int i = 0; i < seq_len; i++) {
    const int block_idx = block_table[(size_t)slot * MAX_BLOCKS_PER_SEQ + i / BLOCK_TOKEN_COUNT];
    const bf16* physical_block_base = kv_cache + ((size_t)layer * total_blocks + block_idx) * 2 * KV_SLAB_ELEMS;

    float dot = 0.0f;
    const bf16* k_ptr = physical_block_base + (group * BLOCK_TOKEN_COUNT + i % BLOCK_TOKEN_COUNT) * HEAD_DIM + lane;

    #pragma unroll
    for(int j = 0; j < HEAD_DIM / 32; j++) {
      float k_val = float(*(k_ptr + 32 * j));
      dot += qv[j] * k_val;
    }

    dot += __shfl_down_sync(0xffffffff, dot, 16);
    dot += __shfl_down_sync(0xffffffff, dot, 8);
    dot += __shfl_down_sync(0xffffffff, dot, 4);
    dot += __shfl_down_sync(0xffffffff, dot, 2);
    dot += __shfl_down_sync(0xffffffff, dot, 1);
    dot *= scale;
    dot =  __shfl_sync(0xffffffff, dot, 0);

    float m_new = fmaxf(dot, m);
    float correction_factor = expf(m - m_new);
    float newVal = expf(dot - m_new);
    d = d * correction_factor + newVal;
    m = m_new;

    const bf16* v_ptr = k_ptr + KV_SLAB_ELEMS;
    for(int j = 0; j < HEAD_DIM / 32; j++) {
      float v_val = float(*(v_ptr + 32 * j));
      acc[j] = acc[j] * correction_factor + newVal * v_val;
    }
  }

  const int out_idx = batch_idx * E_DIM + (group * GQA_Q_TO_K_RATIO + q_head) * HEAD_DIM + lane;
  for(int j = 0; j < HEAD_DIM / 32; j++) {
    acc[j] /= d;
    attn_out[out_idx + 32 * j] = bf16(acc[j]);
  }

}

void pagedGQA(roPtr<bf16> kv_cache, roPtr<int> block_table, roPtr<bf16> q_proj, bf16* attn_out, int layer,
              roPtr<int> slots, roPtr<int> positions, int batch_size, int total_blocks) {
  if(batch_size < 1) return;
  dim3 grid_dimensions(1, NUM_K_HEADS, batch_size);
  dim3 block_dimensions(32, GQA_Q_TO_K_RATIO, 1);
  pagedGQAKernel<<<grid_dimensions, block_dimensions>>>(kv_cache, block_table, q_proj, attn_out, layer, slots, positions, total_blocks);
  cudaError error = cudaGetLastError();
  if(error != cudaError::cudaSuccess) {
    std::cerr << "CUDA last error in pagedGQA: " << cudaGetErrorString(error) << std::endl;
  }
}

__global__ void ropeKernelDecode(bf16* input, const int* positions, int proj_dim,
                                 const float* cos_table, const float* sin_table)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int half_dim = HEAD_DIM / 2;

    if (tid >= proj_dim / 2) return;

    int head_idx = tid / half_dim;
    int pair_idx = tid % half_dim;

    int base = row * proj_dim + head_idx * HEAD_DIM;
    int idx1 = base + pair_idx;
    int idx2 = base + pair_idx + half_dim;

    float x1 = (float)input[idx1];
    float x2 = (float)input[idx2];

    int table_idx = positions[row] * HEAD_DIM + pair_idx * 2;
    float c = cos_table[table_idx];
    float s = sin_table[table_idx];

    input[idx1] = (bf16)(x1 * c - x2 * s);
    input[idx2] = (bf16)(x1 * s + x2 * c);
}

void ropeDecode(bf16* input, const int* positions, int num_rows, int proj_dim)
{
    int num_threads = proj_dim / 2;
    if (num_threads > MAX_NUM_THREAD) {
        std::cerr << "Can't launch more than " << MAX_NUM_THREAD << " threads on this GPU, RoPE kernel not launched";
        return;
    }

    ropeKernelDecode<<<num_rows, num_threads>>>(input, positions, proj_dim, d_cos_table, d_sin_table);
    cudaError error = cudaGetLastError();
    if (error != cudaError::cudaSuccess) {
        std::cerr << "CUDA last error: " << cudaGetErrorString(error) << std::endl;
    }
}

__device__ inline bool ranksHigher(float v, int i, float v_ref, int i_ref) {
  if(i < 0) return false;
  if(i_ref < 0) return true;
  if(v != v_ref) return v > v_ref;
  return i < i_ref;
}

__global__ void topKSampleKernel(const bf16* logits, int* sampled_tokens,
                                 const float* uniform_rand, int k, float temperature) {
  __shared__ float s_val[MAX_NUM_THREAD];
  __shared__ int   s_idx[MAX_NUM_THREAD];
  __shared__ float s_top_val[MAX_TOP_K];
  __shared__ int   s_top_idx[MAX_TOP_K];

  const bf16* row = logits + (size_t)blockIdx.x * VOCAB_SIZE;
  int tid = threadIdx.x;

  float best = -INF;
  int best_idx = -1;
  for(int i=tid; i<VOCAB_SIZE; i+=blockDim.x) {
    float v = (float)row[i];
    if(ranksHigher(v, i, best, best_idx)) { best = v; best_idx = i; }
  }

  for(int n=0; n<k; n++) {
    s_val[tid] = best;
    s_idx[tid] = best_idx;
    __syncthreads();

    for(int stride=blockDim.x/2; stride>0; stride>>=1) {
      if(tid < stride && ranksHigher(s_val[tid+stride], s_idx[tid+stride], s_val[tid], s_idx[tid])) {
        s_val[tid] = s_val[tid+stride];
        s_idx[tid] = s_idx[tid+stride];
      }
      __syncthreads();
    }

    float win_val = s_val[0];
    int win_idx = s_idx[0];
    if(tid == 0) {
      s_top_val[n] = win_val;
      s_top_idx[n] = win_idx;
    }

    if(best_idx == win_idx) {
      float next = -INF;
      int next_idx = -1;
      for(int i=tid; i<VOCAB_SIZE; i+=blockDim.x) {
        float v = (float)row[i];
        if(!ranksHigher(win_val, win_idx, v, i)) continue;
        if(ranksHigher(v, i, next, next_idx)) { next = v; next_idx = i; }
      }
      best = next;
      best_idx = next_idx;
    }
    __syncthreads();
  }

  if(tid == 0) {
    float max_val = s_top_val[0];
    float sum = 0.0f;
    for(int n=0; n<k; n++) {
      s_top_val[n] = expf((s_top_val[n] - max_val) / temperature);
      sum += s_top_val[n];
    }

    float r = uniform_rand[blockIdx.x] * sum;
    float acc = 0.0f;
    int chosen = s_top_idx[k-1];
    for(int n=0; n<k; n++) {
      acc += s_top_val[n];
      if(r < acc) { chosen = s_top_idx[n]; break; }
    }
    sampled_tokens[blockIdx.x] = chosen;
  }
}

void topKSample(const bf16* logits, int* sampled_tokens, const float* uniform_rand,
                int num_rows, int k, float temperature) {
  if(k > MAX_TOP_K) k = MAX_TOP_K;
  if(k > VOCAB_SIZE) k = VOCAB_SIZE;
  if(k < 1 || temperature <= 0.0f) {
    k = 1;
    temperature = 1.0f;
  }

  topKSampleKernel<<<num_rows, MAX_NUM_THREAD>>>(logits, sampled_tokens, uniform_rand, k, temperature);
  cudaError error = cudaGetLastError();
  if(error != cudaError::cudaSuccess) {
    std::cerr << "CUDA last error in topKSample: " << cudaGetErrorString(error) << std::endl;
  }
}

__global__ void logProbsKernel(const bf16* logits, const int* targets, float* out_logprobs) {
  __shared__ float s[MAX_NUM_THREAD];

  const bf16* row = logits + (size_t)blockIdx.x * VOCAB_SIZE;
  int tid = threadIdx.x;

  float local_max = -INF;
  for(int i=tid; i<VOCAB_SIZE; i+=blockDim.x) {
    local_max = fmaxf(local_max, (float)row[i]);
  }
  s[tid] = local_max;
  __syncthreads();

  for(int stride=blockDim.x/2; stride>0; stride>>=1) {
    if(tid < stride) s[tid] = fmaxf(s[tid], s[tid+stride]);
    __syncthreads();
  }
  float max_val = s[0];
  __syncthreads();

  float local_sum = 0.0f;
  for(int i=tid; i<VOCAB_SIZE; i+=blockDim.x) {
    local_sum += expf((float)row[i] - max_val);
  }
  s[tid] = local_sum;
  __syncthreads();

  for(int stride=blockDim.x/2; stride>0; stride>>=1) {
    if(tid < stride) s[tid] += s[tid+stride];
    __syncthreads();
  }

  if(tid == 0) {
    int target = targets[blockIdx.x];
    out_logprobs[blockIdx.x] = (float)row[target] - max_val - logf(s[0]);
  }
}

void logProbs(const bf16* logits, const int* targets, float* out_logprobs, int num_rows) {
  if(num_rows < 1) return;

  logProbsKernel<<<num_rows, MAX_NUM_THREAD>>>(logits, targets, out_logprobs);
  cudaError error = cudaGetLastError();
  if(error != cudaError::cudaSuccess) {
    std::cerr << "CUDA last error in logProbs: " << cudaGetErrorString(error) << std::endl;
  }
}
