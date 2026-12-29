#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>
#include <immintrin.h>

#include "ffnvcodec/dynlink_cuda.h"
#include "ffnvcodec/nvEncodeAPI.h"
#include "nvdoom.h"

/* ============================================================================
 * NVDOOM 1080p NVENC ME-Only 3D Hardware Vertex Shader (ZERO CUDA Kernels!)
 *
 * Transforms all DOOM.WAD 3D wall, floor, ceiling, door & sprite vertices
 * strictly on GA102 1080p H.264 NVENC Motion Estimation silicon using the
 * 4x4 Walsh-Hadamard SATD identity with dual-corner Gold-code pilots:
 *   - 13-bit signed base-64 (hi + lo) fixed-point vertex encoding (0.38 DOOM-unit res!)
 *   - Automatic float (x,y,z) VBO vertex deduplication (cuts ~6,000 -> ~1,600 verts = 2 batches!)
 *   - 16-buffer back-to-back async NVENC FIFO pipelining (0 mid-loop DtoH stalls!)
 *   - Persistent VRAM d_ref slot caching (0 PCIe vertex upload when camera moves!)
 * ============================================================================ */

#define VS_W           1920
#define VS_H           1080
#define VS_MBW         120
#define VS_FULL_MBH    67
#define VS_NMBS        (VS_MBW * VS_FULL_MBH) /* 8,040 full 16x16 MBs */
#define VS_FLT_CAP     1005                   /* 1,005 3D verts * 2 (hi/lo) * 4 MVP rows = 8,040 MBs */
#define VS_MAX_SLOTS   16
#define VS_MAX_MV_BUFS 16

typedef CUresult (*p_cuMemAlloc_v2)(CUdeviceptr *, size_t);
typedef CUresult (*p_cuMemAllocPitch_v2)(CUdeviceptr *, size_t *, size_t, size_t, unsigned int);
typedef CUresult (*p_cuMemAllocHost_v2)(void **, size_t);
typedef CUresult (*p_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*p_cuMemFreeHost)(void *);
typedef CUresult (*p_cuMemcpyHtoD_v2)(CUdeviceptr, const void *, size_t);
typedef CUresult (*p_cuMemcpyDtoH_v2)(void *, CUdeviceptr, size_t);
typedef CUresult (*p_cuMemsetD8_v2)(CUdeviceptr, unsigned char, size_t);
typedef NVENCSTATUS (*p_NvEncodeAPICreateInstance)(NV_ENCODE_API_FUNCTION_LIST *);

typedef struct {
    CUdeviceptr d_ref;
    NV_ENC_REGISTERED_PTR rr_ref;
    NV_ENC_INPUT_PTR mr_ref;
    uint64_t cached_ver;
    uint32_t cached_bidx;
    float    cached_vscale;
} DoomVsSlot;

struct DoomNvencVS {
    void *libcuda;
    void *libnvenc;
    CUcontext cu_ctx;

    p_cuMemAlloc_v2      cuMemAlloc;
    p_cuMemAllocPitch_v2 cuMemAllocPitch;
    p_cuMemAllocHost_v2  cuMemAllocHost;
    p_cuMemFree_v2       cuMemFree;
    p_cuMemFreeHost      cuMemFreeHost;
    p_cuMemcpyHtoD_v2    cuMemcpyHtoD;
    p_cuMemcpyDtoH_v2    cuMemcpyDtoH;
    p_cuMemsetD8_v2      cuMemsetD8;

    NV_ENCODE_API_FUNCTION_LIST nv;
    void *enc;
    size_t pitch;

    DoomVsSlot slots[VS_MAX_SLOTS];
    uint8_t *h_pilots;
    uint8_t *h_ref_stage;

    CUdeviceptr d_inp[2];
    NV_ENC_REGISTERED_PTR rr_inp[2];
    NV_ENC_INPUT_PTR mr_inp[2];
    uint8_t *h_inp[2];
    uint8_t *h_inp_cache[2];

    CUdeviceptr d_mv[VS_MAX_MV_BUFS];
    NV_ENC_REGISTERED_PTR rr_mv[VS_MAX_MV_BUFS];
    NV_ENC_OUTPUT_PTR mr_mv[VS_MAX_MV_BUFS];
    NV_ENC_H264_MV_DATA *h_mv[VS_MAX_MV_BUFS];

    /* Deduplicated unique (x,y,z) VBO table */
    uint64_t    dedup_ver;
    uint32_t    dedup_orig_cnt;
    uint32_t    dedup_uniq_cnt;
    DoomVert3D *dedup_verts;
    uint32_t   *dedup_remap;
    float     (*dedup_clip)[4];
    uint32_t    dedup_cap;

    int   has_last_mvp;
    float last_mvp[16];
    float last_row_scale[4];
    int   sabotage;
};

static uint32_t vs_xr32(uint32_t *st) {
    uint32_t x = *st; x ^= x << 13; x ^= x >> 17; x ^= x << 5; *st = x; return x;
}

static void vs_wht4(const int in[16], int out[16]) {
    int m[16];
    for (int i = 0; i < 4; i++) {
        int a0 = in[i*4+0]+in[i*4+3], a1 = in[i*4+1]+in[i*4+2];
        int a2 = in[i*4+1]-in[i*4+2], a3 = in[i*4+0]-in[i*4+3];
        m[i*4+0] = a0+a1; m[i*4+1] = a2+a3; m[i*4+2] = a0-a1; m[i*4+3] = a3-a2;
    }
    for (int j = 0; j < 4; j++) {
        int b0 = m[0+j]+m[12+j], b1 = m[4+j]+m[8+j];
        int b2 = m[4+j]-m[8+j],  b3 = m[0+j]-m[12+j];
        out[0+j] = b0+b1; out[4+j] = b2+b3; out[8+j] = b0-b1; out[12+j] = b3-b2;
    }
}

static uint8_t g_coeff_lut[17][16];
static int g_coeff_ready = 0;

static void init_coeff_lut(void) {
    if (g_coeff_ready) return;
    for (int c = -8; c <= 8; c++) {
        int s[16], bs[16], n_pos = 8 + c;
        for (int i = 0; i < 16; i++) s[i] = (i < n_pos) ? 1 : -1;
        vs_wht4(s, bs);
        for (int i = 0; i < 16; i++) g_coeff_lut[c + 8][i] = (uint8_t)(128 + 7 * bs[i]);
    }
    g_coeff_ready = 1;
}

static void split_base49_2(int32_t q, int d[2]) {
    int32_t rem = q % 49;
    if (rem > 24) rem -= 49;
    if (rem < -24) rem += 49;
    d[0] = (int)rem;
    d[1] = (int)((q - rem) / 49);
    if (d[1] > 24) d[1] = 24; else if (d[1] < -24) d[1] = -24;
}

static void split_3blocks(int val, int c[3]) {
    c[0] = val / 3; int rem = val - c[0]; c[1] = rem / 2; c[2] = rem - c[1];
}

DoomNvencVS *doom_vs_create(void *libcuda, CUcontext cu_ctx) {
    init_coeff_lut();
    DoomNvencVS *vs = (DoomNvencVS *)calloc(1, sizeof(DoomNvencVS));
    if (!vs) return NULL;
    vs->libcuda = libcuda; vs->cu_ctx = cu_ctx;
    vs->cuMemAlloc      = (p_cuMemAlloc_v2)dlsym(libcuda, "cuMemAlloc_v2");
    vs->cuMemAllocPitch = (p_cuMemAllocPitch_v2)dlsym(libcuda, "cuMemAllocPitch_v2");
    vs->cuMemAllocHost  = (p_cuMemAllocHost_v2)dlsym(libcuda, "cuMemAllocHost_v2");
    vs->cuMemFree       = (p_cuMemFree_v2)dlsym(libcuda, "cuMemFree_v2");
    vs->cuMemFreeHost   = (p_cuMemFreeHost)dlsym(libcuda, "cuMemFreeHost");
    vs->cuMemcpyHtoD    = (p_cuMemcpyHtoD_v2)dlsym(libcuda, "cuMemcpyHtoD_v2");
    vs->cuMemcpyDtoH    = (p_cuMemcpyDtoH_v2)dlsym(libcuda, "cuMemcpyDtoH_v2");
    vs->cuMemsetD8      = (p_cuMemsetD8_v2)dlsym(libcuda, "cuMemsetD8_v2");

    vs->libnvenc = dlopen("libnvidia-encode.so.1", RTLD_LAZY);
    if (!vs->libnvenc) { free(vs); return NULL; }
    p_NvEncodeAPICreateInstance fn_create = (p_NvEncodeAPICreateInstance)dlsym(vs->libnvenc, "NvEncodeAPICreateInstance");
    vs->nv.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    if (!fn_create || fn_create(&vs->nv) != NV_ENC_SUCCESS) { free(vs); return NULL; }

    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS sp; memset(&sp, 0, sizeof(sp));
    sp.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    sp.deviceType = NV_ENC_DEVICE_TYPE_CUDA; sp.device = cu_ctx; sp.apiVersion = NVENCAPI_VERSION;
    if (vs->nv.nvEncOpenEncodeSessionEx(&sp, &vs->enc) != NV_ENC_SUCCESS) { free(vs); return NULL; }

    NV_ENC_CONFIG cfg; memset(&cfg, 0, sizeof(cfg));
    cfg.version = NV_ENC_CONFIG_VER;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition8x16 = 1;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition16x8 = 1;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disablePartition8x8  = 1;
    cfg.encodeCodecConfig.h264MeOnlyConfig.disableIntraSearch   = 1;

    NV_ENC_INITIALIZE_PARAMS ip; memset(&ip, 0, sizeof(ip));
    ip.version = NV_ENC_INITIALIZE_PARAMS_VER;
    ip.encodeGUID = NV_ENC_CODEC_H264_GUID; ip.presetGUID = NV_ENC_PRESET_P1_GUID;
    ip.encodeWidth = VS_W; ip.encodeHeight = VS_H; ip.darWidth = VS_W; ip.darHeight = VS_H;
    ip.frameRateNum = 60; ip.frameRateDen = 1; ip.enablePTD = 0;
    ip.enableMEOnlyMode = 1; ip.enableOutputInVidmem = 1; ip.encodeConfig = &cfg;
    if (vs->nv.nvEncInitializeEncoder(vs->enc, &ip) != NV_ENC_SUCCESS) {
        vs->nv.nvEncDestroyEncoder(vs->enc); free(vs); return NULL;
    }

    NV_ENC_REGISTER_RESOURCE rr; NV_ENC_MAP_INPUT_RESOURCE mr;
    for (int s = 0; s < VS_MAX_SLOTS; s++) {
        size_t pitch = 0;
        vs->cuMemAllocPitch(&vs->slots[s].d_ref, &pitch, VS_W, (size_t)VS_H * 3 / 2, 16);
        vs->pitch = pitch;
        vs->cuMemsetD8(vs->slots[s].d_ref, 128, pitch * (size_t)VS_H * 3 / 2);
        memset(&rr, 0, sizeof(rr)); rr.version = NV_ENC_REGISTER_RESOURCE_VER;
        rr.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        rr.width = VS_W; rr.height = VS_H; rr.pitch = (uint32_t)pitch;
        rr.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12; rr.bufferUsage = NV_ENC_INPUT_IMAGE;
        rr.resourceToRegister = (void *)vs->slots[s].d_ref;
        vs->nv.nvEncRegisterResource(vs->enc, &rr); vs->slots[s].rr_ref = rr.registeredResource;
        memset(&mr, 0, sizeof(mr)); mr.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
        mr.registeredResource = vs->slots[s].rr_ref;
        vs->nv.nvEncMapInputResource(vs->enc, &mr); vs->slots[s].mr_ref = mr.mappedResource;
    }

    size_t y_bytes = vs->pitch * (size_t)VS_H;
    vs->h_pilots = (uint8_t *)malloc(y_bytes);
    memset(vs->h_pilots, 128, y_bytes);
    for (int mb = 0; mb < VS_NMBS; mb++) {
        int mby = mb / VS_MBW, mbx = mb % VS_MBW;
        uint32_t prng = 0x9E3779B9u ^ ((uint32_t)mb * 2654435761u);
        for (int y = 0; y < 4; y++)
            for (int x = 0; x < 4; x++)
                vs->h_pilots[(size_t)(mby*16 + y)*vs->pitch + mbx*16 + x] = (vs_xr32(&prng) & 1u) ? 255 : 0;
        for (int y = 0; y < 4; y++)
            for (int x = 0; x < 4; x++)
                vs->h_pilots[(size_t)(mby*16 + 12 + y)*vs->pitch + mbx*16 + 12 + x] = (vs_xr32(&prng) & 1u) ? 255 : 0;
    }
    if (vs->cuMemAllocHost((void **)&vs->h_ref_stage, y_bytes) != CUDA_SUCCESS) vs->h_ref_stage = (uint8_t *)malloc(y_bytes);

    for (int p = 0; p < 2; p++) {
        size_t pitch = 0;
        vs->cuMemAllocPitch(&vs->d_inp[p], &pitch, VS_W, (size_t)VS_H * 3 / 2, 16);
        vs->cuMemsetD8(vs->d_inp[p], 128, pitch * (size_t)VS_H * 3 / 2);
        if (vs->cuMemAllocHost((void **)&vs->h_inp[p], y_bytes) != CUDA_SUCCESS) vs->h_inp[p] = (uint8_t *)malloc(y_bytes);
        vs->h_inp_cache[p] = (uint8_t *)malloc(y_bytes);
        memcpy(vs->h_inp_cache[p], vs->h_pilots, y_bytes);
        memcpy(vs->h_inp[p], vs->h_pilots, y_bytes);
        memset(&rr, 0, sizeof(rr)); rr.version = NV_ENC_REGISTER_RESOURCE_VER;
        rr.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        rr.width = VS_W; rr.height = VS_H; rr.pitch = (uint32_t)vs->pitch;
        rr.bufferFormat = NV_ENC_BUFFER_FORMAT_NV12; rr.bufferUsage = NV_ENC_INPUT_IMAGE;
        rr.resourceToRegister = (void *)vs->d_inp[p];
        vs->nv.nvEncRegisterResource(vs->enc, &rr); vs->rr_inp[p] = rr.registeredResource;
        memset(&mr, 0, sizeof(mr)); mr.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
        mr.registeredResource = vs->rr_inp[p];
        vs->nv.nvEncMapInputResource(vs->enc, &mr); vs->mr_inp[p] = mr.mappedResource;
    }

    for (int m = 0; m < VS_MAX_MV_BUFS; m++) {
        vs->cuMemAlloc(&vs->d_mv[m], 1048576);
        if (vs->cuMemAllocHost((void **)&vs->h_mv[m], (size_t)VS_NMBS * sizeof(NV_ENC_H264_MV_DATA)) != CUDA_SUCCESS)
            vs->h_mv[m] = (NV_ENC_H264_MV_DATA *)malloc((size_t)VS_NMBS * sizeof(NV_ENC_H264_MV_DATA));
        memset(&rr, 0, sizeof(rr)); rr.version = NV_ENC_REGISTER_RESOURCE_VER;
        rr.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        rr.width = 1048576; rr.height = 1; rr.pitch = 1048576;
        rr.bufferFormat = NV_ENC_BUFFER_FORMAT_U8; rr.bufferUsage = NV_ENC_OUTPUT_MOTION_VECTOR;
        rr.resourceToRegister = (void *)vs->d_mv[m];
        vs->nv.nvEncRegisterResource(vs->enc, &rr); vs->rr_mv[m] = rr.registeredResource;
        memset(&mr, 0, sizeof(mr)); mr.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
        mr.registeredResource = vs->rr_mv[m];
        vs->nv.nvEncMapInputResource(vs->enc, &mr); vs->mr_mv[m] = mr.mappedResource;
    }
    return vs;
}

void doom_vs_destroy(DoomNvencVS *vs) {
    if (!vs) return;
    for (int p = 0; p < 2; p++) {
        vs->nv.nvEncUnmapInputResource(vs->enc, vs->mr_inp[p]);
        vs->nv.nvEncUnregisterResource(vs->enc, vs->rr_inp[p]);
        vs->cuMemFree(vs->d_inp[p]); vs->cuMemFreeHost(vs->h_inp[p]); free(vs->h_inp_cache[p]);
    }
    for (int m = 0; m < VS_MAX_MV_BUFS; m++) {
        vs->nv.nvEncUnmapInputResource(vs->enc, vs->mr_mv[m]);
        vs->nv.nvEncUnregisterResource(vs->enc, vs->rr_mv[m]);
        vs->cuMemFree(vs->d_mv[m]); vs->cuMemFreeHost(vs->h_mv[m]);
    }
    for (int s = 0; s < VS_MAX_SLOTS; s++) {
        vs->nv.nvEncUnmapInputResource(vs->enc, vs->slots[s].mr_ref);
        vs->nv.nvEncUnregisterResource(vs->enc, vs->slots[s].rr_ref);
        vs->cuMemFree(vs->slots[s].d_ref);
    }
    vs->nv.nvEncDestroyEncoder(vs->enc);
    vs->cuMemFreeHost(vs->h_ref_stage);
    free(vs->h_pilots); free(vs->dedup_verts); free(vs->dedup_remap); free(vs->dedup_clip);
    if (vs->libnvenc) dlclose(vs->libnvenc);
    free(vs);
}

void doom_vs_set_sabotage(DoomNvencVS *vs, int enable) { if (vs) vs->sabotage = enable ? 1 : 0; }
int  doom_vs_get_sabotage(const DoomNvencVS *vs) { return vs ? vs->sabotage : 0; }

static void prepare_mvp_inp(DoomNvencVS *vs, const float mvp_rm[16]) {
    if (vs->has_last_mvp && memcmp(vs->last_mvp, mvp_rm, 16 * sizeof(float)) == 0) return;

    int32_t mvp_q[4][4];
    for (int r = 0; r < 4; r++) {
        float mx = 1e-6f;
        for (int c = 0; c < 4; c++) {
            float a = fabsf(mvp_rm[r * 4 + c]);
            if (c == 3) a *= 0.45f;
            if (a > mx) mx = a;
        }
        vs->last_row_scale[r] = 1180.0f / mx;
        for (int c = 0; c < 3; c++) mvp_q[r][c] = (int32_t)llroundf(mvp_rm[r * 4 + c] * vs->last_row_scale[r]);
        mvp_q[r][3] = (int32_t)llroundf(mvp_rm[r * 4 + 3] * vs->last_row_scale[r] * 0.25f);
    }

    uint8_t tpl[4][2][16][16];
    for (int r = 0; r < 4; r++) {
        for (int p = 0; p < 2; p++) {
            memset(tpl[r][p], 128, 256);
            for (int b = 1; b <= 14; b++) {
                int by = (b >> 2) * 4, bx = (b & 3) * 4;
                for (int y = 0; y < 4; y++) memcpy(&tpl[r][p][by + y][bx], g_coeff_lut[8] + y * 4, 4);
            }
            for (int c = 0; c < 4; c++) {
                int dig[2]; split_base49_2(mvp_q[r][c], dig);
                int cb[3]; split_3blocks(dig[p], cb);
                for (int k = 0; k < 3; k++) {
                    int b = 1 + c * 3 + k;
                    int by = (b >> 2) * 4, bx = (b & 3) * 4;
                    const uint8_t *src4 = g_coeff_lut[cb[k] + 8];
                    for (int y = 0; y < 4; y++) memcpy(&tpl[r][p][by + y][bx], src4 + y * 4, 4);
                }
            }
        }
    }

    const int quad_mbs = VS_NMBS / 4;
    const size_t pitch = vs->pitch;
    const __m128i m_top = _mm_setr_epi8(0,0,0,0, -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1);
    const __m128i m_bot = _mm_setr_epi8(-1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1, 0,0,0,0);
    for (int p = 0; p < 2; p++) {
        uint8_t *dst = vs->h_inp_cache[p];
        const uint8_t *pil = vs->h_pilots;
        for (int r = 0; r < 4; r++) {
            __m128i tr[16];
            for (int y = 0; y < 16; y++) tr[y] = _mm_loadu_si128((const __m128i *)&tpl[r][p][y][0]);
            int mb0 = r * quad_mbs, mb1 = mb0 + quad_mbs;
            for (int mb = mb0; mb < mb1; mb++) {
                int mby = mb / VS_MBW, mbx = mb % VS_MBW;
                size_t off = (size_t)(mby * 16) * pitch + (size_t)(mbx * 16);
                uint8_t *base = dst + off;
                const uint8_t *pbase = pil + off;
                for (int y = 0; y < 4; y++) {
                    __m128i pv = _mm_loadu_si128((const __m128i *)(pbase + (size_t)y * pitch));
                    _mm_storeu_si128((__m128i *)(base + (size_t)y * pitch), _mm_blendv_epi8(pv, tr[y], m_top));
                }
                for (int y = 4; y < 12; y++) {
                    _mm_storeu_si128((__m128i *)(base + (size_t)y * pitch), tr[y]);
                }
                for (int y = 12; y < 16; y++) {
                    __m128i pv = _mm_loadu_si128((const __m128i *)(pbase + (size_t)y * pitch));
                    _mm_storeu_si128((__m128i *)(base + (size_t)y * pitch), _mm_blendv_epi8(pv, tr[y], m_bot));
                }
            }
        }
        memcpy(vs->h_inp[p], dst, pitch * (size_t)VS_H);
        vs->cuMemcpyHtoD(vs->d_inp[p], vs->h_inp[p], pitch * (size_t)VS_H);
    }
    memcpy(vs->last_mvp, mvp_rm, 16 * sizeof(float));
    vs->has_last_mvp = 1;
}

static DoomVsSlot *acquire_slot(DoomNvencVS *vs, uint64_t mesh_ver, uint32_t bidx,
                                const DoomVert3D *verts, uint32_t count,
                                float ox, float oy, float oz, float *out_vscale) {
    if (mesh_ver != 0) {
        for (int s = 0; s < VS_MAX_SLOTS; s++) {
            if (vs->slots[s].cached_ver == mesh_ver && vs->slots[s].cached_bidx == bidx) {
                *out_vscale = vs->slots[s].cached_vscale;
                return &vs->slots[s];
            }
        }
    }
    int slot_idx = (mesh_ver != 0) ? (int)(bidx % (VS_MAX_SLOTS - 1)) : (VS_MAX_SLOTS - 1);
    DoomVsSlot *sl = &vs->slots[slot_idx];
    const size_t pitch = vs->pitch;
    memcpy(vs->h_ref_stage, vs->h_pilots, pitch * (size_t)VS_H);
    const int quad_mbs = VS_NMBS / 4;

    float mx = 4.0f;
    for (uint32_t v = 0; v < count; v++) {
        float ax = fabsf(verts[v].x - ox), ay = fabsf(verts[v].y - oy), az = fabsf(verts[v].z - oz);
        if (ax > mx) mx = ax;
        if (ay > mx) mx = ay;
        if (az > mx) mx = az;
    }
    float vscale = 6000.0f / mx; /* Max |hi| <= 94 <= 108, 4*vscale <= 6000 => 0.38 DOOM-unit precision! */
    for (uint32_t v = 0; v < count; v++) {
        int32_t q[4] = {
            (int32_t)llroundf((verts[v].x - ox) * vscale),
            (int32_t)llroundf((verts[v].y - oy) * vscale),
            (int32_t)llroundf((verts[v].z - oz) * vscale),
            (int32_t)llroundf(4.0f * vscale)
        };
        int hi[4], lo[4];
        for (int c = 0; c < 4; c++) {
            int32_t l = q[c] % 64;
            if (l > 32) l -= 64;
            if (l < -32) l += 64;
            int32_t h = (q[c] - l) / 64;
            if (h < -108) h = -108; else if (h > 108) h = 108;
            hi[c] = (int)h; lo[c] = (int)l;
        }
        for (int r = 0; r < 4; r++) {
            for (int is_lo = 0; is_lo < 2; is_lo++) {
                int mb = r * quad_mbs + (int)v * 2 + is_lo;
                int mby = mb / VS_MBW, mbx = mb % VS_MBW;
                uint8_t *base = vs->h_ref_stage + (size_t)(mby * 16) * pitch + (size_t)(mbx * 16);
                for (int c = 0; c < 4; c++) {
                    uint8_t pv = (uint8_t)(128 + (is_lo ? lo[c] : hi[c]));
                    for (int k = 0; k < 3; k++) {
                        int b = 1 + c * 3 + k;
                        base[(size_t)((b >> 2) * 4) * pitch + (size_t)((b & 3) * 4)] = pv;
                    }
                }
            }
        }
    }
    vs->cuMemcpyHtoD(sl->d_ref, vs->h_ref_stage, pitch * (size_t)VS_H);
    sl->cached_ver = mesh_ver; sl->cached_bidx = bidx; sl->cached_vscale = vscale;
    *out_vscale = vscale;
    return sl;
}

/* Deduplicate shared float (x,y,z) vertices ONCE per mesh version (cuts ~6,000 -> ~1,600 verts!) */
static void ensure_dedup(DoomNvencVS *vs, uint64_t mesh_ver, const DoomVert3D *verts, uint32_t count) {
    if (mesh_ver != 0 && vs->dedup_ver == mesh_ver && vs->dedup_orig_cnt == count) return;
    if (count > vs->dedup_cap) {
        vs->dedup_cap   = count * 2;
        vs->dedup_verts = (DoomVert3D *)realloc(vs->dedup_verts, (size_t)vs->dedup_cap * sizeof(DoomVert3D));
        vs->dedup_remap = (uint32_t *)realloc(vs->dedup_remap, (size_t)vs->dedup_cap * sizeof(uint32_t));
        vs->dedup_clip  = (float (*)[4])realloc(vs->dedup_clip, (size_t)vs->dedup_cap * sizeof(float[4]));
    }
    const uint32_t hsz = 32768u;
    int32_t *ht_idx = (int32_t *)malloc(hsz * sizeof(int32_t));
    uint64_t *ht_key = (uint64_t *)malloc(hsz * sizeof(uint64_t));
    memset(ht_idx, -1, hsz * sizeof(int32_t));
    uint32_t ucnt = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint64_t kx = (uint64_t)((int32_t)llroundf(verts[i].x * 32.0f) + 65536) & 0xFFFFFULL;
        uint64_t ky = (uint64_t)((int32_t)llroundf(verts[i].y * 32.0f) + 65536) & 0xFFFFFULL;
        uint64_t kz = (uint64_t)((int32_t)llroundf(verts[i].z * 32.0f) + 65536) & 0xFFFFFULL;
        uint64_t key = (kx << 40) | (ky << 20) | kz;
        uint32_t h = (uint32_t)((key * 11400714819323198485ULL) >> 49) & (hsz - 1u);
        while (ht_idx[h] >= 0 && ht_key[h] != key) h = (h + 1u) & (hsz - 1u);
        if (ht_idx[h] < 0) {
            ht_key[h] = key; ht_idx[h] = (int32_t)ucnt;
            vs->dedup_verts[ucnt] = verts[i];
            vs->dedup_remap[i] = ucnt;
            ucnt++;
        } else {
            vs->dedup_remap[i] = (uint32_t)ht_idx[h];
        }
    }
    free(ht_idx); free(ht_key);
    vs->dedup_ver = mesh_ver; vs->dedup_orig_cnt = count; vs->dedup_uniq_cnt = ucnt;
}

void doom_vs_transform(DoomNvencVS *vs, uint64_t mesh_ver,
                       const DoomVert3D *verts, uint32_t count,
                       float ox, float oy, float oz,
                       const float mvp_rm[16],
                       float (*out_clip)[4],
                       uint32_t *out_uniq, uint32_t *out_batches, uint32_t *out_mv_errs) {
    if (!vs || count == 0) return;
    ensure_dedup(vs, mesh_ver, verts, count);
    const DoomVert3D *src = vs->dedup_verts;
    uint32_t src_cnt = vs->dedup_uniq_cnt;
    float (*dst)[4] = vs->dedup_clip;

    float m_local[16];
    memcpy(m_local, mvp_rm, sizeof(m_local));
    for (int r = 0; r < 4; r++) {
        m_local[r * 4 + 3] = mvp_rm[r * 4 + 0] * ox + mvp_rm[r * 4 + 1] * oy +
                             mvp_rm[r * 4 + 2] * oz + mvp_rm[r * 4 + 3];
    }
    prepare_mvp_inp(vs, m_local);

    const uint32_t cap = VS_FLT_CAP;
    const int quad_mbs = VS_NMBS / 4;
    const size_t mv_bytes = (size_t)VS_NMBS * sizeof(NV_ENC_H264_MV_DATA);
    const int64_t SATD_BASE_14 = 14LL * 896LL;

    uint32_t n_batches = (src_cnt + cap - 1u) / cap;
    uint32_t batches = 0, mv_errs = 0;
    const uint32_t max_pipe = VS_MAX_MV_BUFS / 2;

    for (uint32_t b0 = 0; b0 < n_batches; b0 += max_pipe) {
        uint32_t nb = n_batches - b0;
        if (nb > max_pipe) nb = max_pipe;
        float b_vscale[VS_MAX_MV_BUFS / 2];

        for (uint32_t k = 0; k < nb; k++) {
            uint32_t bidx = b0 + k;
            uint32_t off = bidx * cap;
            uint32_t n = src_cnt - off; if (n > cap) n = cap;
            DoomVsSlot *sl = acquire_slot(vs, mesh_ver, bidx, src + off, n, ox, oy, oz, &b_vscale[k]);
            for (int p = 0; p < 2; p++) {
                NV_ENC_MEONLY_PARAMS me; memset(&me, 0, sizeof(me));
                me.version = NV_ENC_MEONLY_PARAMS_VER;
                me.inputWidth = VS_W; me.inputHeight = VS_H;
                me.inputBuffer = vs->mr_inp[p];
                me.referenceFrame = sl->mr_ref;
                me.mvBuffer = vs->mr_mv[k * 2 + p];
                me.bufferFmt = NV_ENC_BUFFER_FORMAT_NV12;
                vs->nv.nvEncRunMotionEstimationOnly(vs->enc, &me);
            }
            batches++;
        }

        for (uint32_t k = 0; k < nb; k++) {
            uint32_t bidx = b0 + k;
            uint32_t off = bidx * cap;
            uint32_t n = src_cnt - off; if (n > cap) n = cap;
            NV_ENC_H264_MV_DATA *mv0 = vs->h_mv[k * 2 + 0];
            NV_ENC_H264_MV_DATA *mv1 = vs->h_mv[k * 2 + 1];
            vs->cuMemcpyDtoH(mv0, vs->d_mv[k * 2 + 0], mv_bytes);
            vs->cuMemcpyDtoH(mv1, vs->d_mv[k * 2 + 1], mv_bytes);
            if (vs->sabotage) { memset(mv0, 0, mv_bytes); memset(mv1, 0, mv_bytes); }

            for (int r = 0; r < 4; r++) {
                float inv_s = 1.0f / (vs->last_row_scale[r] * b_vscale[k]);
                int r_base = r * quad_mbs;
                for (uint32_t v = 0; v < n; v++) {
                    int mb_hi = r_base + (int)v * 2;
                    int mb_lo = mb_hi + 1;
                    int64_t shi0 = mv0[mb_hi].mbCost, shi1 = mv1[mb_hi].mbCost;
                    int64_t slo0 = mv0[mb_lo].mbCost, slo1 = mv1[mb_lo].mbCost;
                    if (mv0[mb_hi].mv[0].mvx | mv0[mb_hi].mv[0].mvy) mv_errs++;
                    if (mv1[mb_hi].mv[0].mvx | mv1[mb_hi].mv[0].mvy) mv_errs++;
                    if (mv0[mb_lo].mv[0].mvx | mv0[mb_lo].mv[0].mvy) mv_errs++;
                    if (mv1[mb_lo].mv[0].mvx | mv1[mb_lo].mv[0].mvy) mv_errs++;
                    int64_t dot_hi = (SATD_BASE_14 - shi0) + 49LL * (SATD_BASE_14 - shi1);
                    int64_t dot_lo = (SATD_BASE_14 - slo0) + 49LL * (SATD_BASE_14 - slo1);
                    dst[off + v][r] = (float)(dot_hi * 64LL + dot_lo) * inv_s;
                }
            }
        }
    }

    for (uint32_t i = 0; i < count; i++) {
        const float *c = dst[vs->dedup_remap[i]];
        out_clip[i][0] = c[0]; out_clip[i][1] = c[1];
        out_clip[i][2] = c[2]; out_clip[i][3] = c[3];
    }
    if (out_uniq)    *out_uniq    = src_cnt;
    if (out_batches) *out_batches = batches;
    if (out_mv_errs) *out_mv_errs = mv_errs;
}
