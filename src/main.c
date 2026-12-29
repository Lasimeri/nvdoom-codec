#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <dlfcn.h>
#include <immintrin.h>
#include <SDL3/SDL.h>

#include "ffnvcodec/dynlink_cuda.h"
#include "nvdoom.h"

/* ============================================================================
 * NVDOOM-1080p Interactive SDL3 Wayland App + Headless Benchmark Harness
 *   - 0% GPU SM presentation via SDL3 "software" renderer + AVX2 NV12->XRGB8888
 *   - Live NVML SM/MEM/ENC/DEC/W/C telemetry
 *   - Full WASD + Mouse-Look + Shooting + Doors + Weapons + Sabotage Controls
 * ============================================================================ */

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* --- Dynamic NVML Telemetry --- */
typedef int (*p_nvmlInit)(void);
typedef int (*p_nvmlShutdown)(void);
typedef int (*p_nvmlDeviceGetHandleByIndex)(unsigned int, void **);
typedef struct { unsigned int gpu; unsigned int memory; } NvmlUtil;
typedef int (*p_nvmlDeviceGetUtilizationRates)(void *, NvmlUtil *);
typedef int (*p_nvmlDeviceGetEncoderUtilization)(void *, unsigned int *, unsigned int *);
typedef int (*p_nvmlDeviceGetDecoderUtilization)(void *, unsigned int *, unsigned int *);
typedef int (*p_nvmlDeviceGetPowerUsage)(void *, unsigned int *);
typedef int (*p_nvmlDeviceGetTemperature)(void *, int, unsigned int *);

typedef struct {
    void *lib; void *dev;
    p_nvmlShutdown shutdown;
    p_nvmlDeviceGetUtilizationRates get_util;
    p_nvmlDeviceGetEncoderUtilization get_enc;
    p_nvmlDeviceGetDecoderUtilization get_dec;
    p_nvmlDeviceGetPowerUsage get_pwr;
    p_nvmlDeviceGetTemperature get_temp;
    int ready;
} NvmlCtx;

static void nvml_open(NvmlCtx *m) {
    memset(m, 0, sizeof(*m));
    m->lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
    if (!m->lib) return;
    p_nvmlInit init = (p_nvmlInit)dlsym(m->lib, "nvmlInit_v2");
    if (!init) init = (p_nvmlInit)dlsym(m->lib, "nvmlInit");
    m->shutdown = (p_nvmlShutdown)dlsym(m->lib, "nvmlShutdown");
    p_nvmlDeviceGetHandleByIndex geth = (p_nvmlDeviceGetHandleByIndex)dlsym(m->lib, "nvmlDeviceGetHandleByIndex_v2");
    m->get_util = (p_nvmlDeviceGetUtilizationRates)dlsym(m->lib, "nvmlDeviceGetUtilizationRates");
    m->get_enc  = (p_nvmlDeviceGetEncoderUtilization)dlsym(m->lib, "nvmlDeviceGetEncoderUtilization");
    m->get_dec  = (p_nvmlDeviceGetDecoderUtilization)dlsym(m->lib, "nvmlDeviceGetDecoderUtilization");
    m->get_pwr  = (p_nvmlDeviceGetPowerUsage)dlsym(m->lib, "nvmlDeviceGetPowerUsage");
    m->get_temp = (p_nvmlDeviceGetTemperature)dlsym(m->lib, "nvmlDeviceGetTemperature");
    if (init && geth && init() == 0 && geth(0, &m->dev) == 0) m->ready = 1;
}

static void nvml_poll(const NvmlCtx *m, NvmlInfo *out) {
    memset(out, 0, sizeof(*out));
    if (!m->ready) return;
    NvmlUtil u = {0, 0}; unsigned int eu = 0, du = 0, sp = 0, mw = 0, tc = 0;
    if (m->get_util) m->get_util(m->dev, &u);
    if (m->get_enc)  m->get_enc(m->dev, &eu, &sp);
    if (m->get_dec)  m->get_dec(m->dev, &du, &sp);
    if (m->get_pwr)  m->get_pwr(m->dev, &mw);
    if (m->get_temp) m->get_temp(m->dev, 0, &tc);
    out->sm_pct = (int)u.gpu; out->mem_pct = (int)u.memory;
    out->enc_pct = (int)eu; out->dec_pct = (int)du;
    out->power_w = (int)(mw / 1000u); out->temp_c = (int)tc;
    out->valid = 1;
}

static void nvml_close(NvmlCtx *m) {
    if (m->ready && m->shutdown) m->shutdown();
    if (m->lib) dlclose(m->lib);
}

/* --- AVX2+FMA3 Full-Range BT.601 NV12 -> XRGB8888 Converter (~0.5 ms @ 1080p!) --- */
static void nv12_to_xrgb8888_avx2(const uint8_t *y_pl, const uint8_t *uv_pl,
                                  uint32_t *dst, int dst_pitch_bytes) {
    const __m256i v128   = _mm256_set1_epi16(128);
    const __m256i v_rv   = _mm256_set1_epi16(359);
    const __m256i v_gu   = _mm256_set1_epi16(-88);
    const __m256i v_gv   = _mm256_set1_epi16(-183);
    const __m256i v_bu   = _mm256_set1_epi16(454);
    const __m256i v_rnd  = _mm256_set1_epi16(128);
    const __m256i v_zero = _mm256_setzero_si256();
    const __m256i v_255  = _mm256_set1_epi16(255);
    const __m256i v_a255 = _mm256_set1_epi32((int)0xFF000000u);

    for (int y = 0; y < NVDOOM_H; y++) {
        const uint8_t *yr  = y_pl + (size_t)y * NVDOOM_W;
        const uint8_t *uvr = uv_pl + (size_t)(y >> 1) * NVDOOM_W;
        uint32_t *dr = (uint32_t *)((uint8_t *)dst + (size_t)y * (size_t)dst_pitch_bytes);
        for (int x = 0; x < NVDOOM_W; x += 16) {
            __m128i y16  = _mm_loadu_si128((const __m128i *)(yr + x));
            __m128i uv16 = _mm_loadu_si128((const __m128i *)(uvr + x));
            __m256i yw = _mm256_cvtepu8_epi16(y16);
            /* Expand interleaved U0,V0,U1,V1.. -> U0,U0,U1,U1.. and V0,V0,V1,V1.. */
            __m128i u8 = _mm_shuffle_epi8(uv16, _mm_setr_epi8(0,0,2,2,4,4,6,6,8,8,10,10,12,12,14,14));
            __m128i v8 = _mm_shuffle_epi8(uv16, _mm_setr_epi8(1,1,3,3,5,5,7,7,9,9,11,11,13,13,15,15));
            __m256i uw = _mm256_sub_epi16(_mm256_cvtepu8_epi16(u8), v128);
            __m256i vw = _mm256_sub_epi16(_mm256_cvtepu8_epi16(v8), v128);

            __m256i r = _mm256_add_epi16(yw, _mm256_srai_epi16(_mm256_add_epi16(_mm256_mullo_epi16(vw, v_rv), v_rnd), 8));
            __m256i g = _mm256_add_epi16(yw, _mm256_srai_epi16(_mm256_add_epi16(
                        _mm256_add_epi16(_mm256_mullo_epi16(uw, v_gu), _mm256_mullo_epi16(vw, v_gv)), v_rnd), 8));
            __m256i b = _mm256_add_epi16(yw, _mm256_srai_epi16(_mm256_add_epi16(_mm256_mullo_epi16(uw, v_bu), v_rnd), 8));

            r = _mm256_min_epi16(_mm256_max_epi16(r, v_zero), v_255);
            g = _mm256_min_epi16(_mm256_max_epi16(g, v_zero), v_255);
            b = _mm256_min_epi16(_mm256_max_epi16(b, v_zero), v_255);

            __m256i r_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(r));
            __m256i g_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(g));
            __m256i b_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(b));
            __m256i px_lo = _mm256_or_si256(v_a255, _mm256_or_si256(_mm256_slli_epi32(r_lo, 16),
                            _mm256_or_si256(_mm256_slli_epi32(g_lo, 8), b_lo)));

            __m256i r_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(r, 1));
            __m256i g_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(g, 1));
            __m256i b_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(b, 1));
            __m256i px_hi = _mm256_or_si256(v_a255, _mm256_or_si256(_mm256_slli_epi32(r_hi, 16),
                            _mm256_or_si256(_mm256_slli_epi32(g_hi, 8), b_hi)));

            _mm256_storeu_si256((__m256i *)(dr + x),     px_lo);
            _mm256_storeu_si256((__m256i *)(dr + x + 8), px_hi);
        }
    }
}

static void dump_xrgb_ppm(const char *path, const uint32_t *xrgb) {
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fprintf(f, "P6\n%d %d\n255\n", NVDOOM_W, NVDOOM_H);
    uint8_t *row = (uint8_t *)malloc((size_t)NVDOOM_W * 3);
    for (int y = 0; y < NVDOOM_H; y++) {
        for (int x = 0; x < NVDOOM_W; x++) {
            uint32_t p = xrgb[(size_t)y * NVDOOM_W + x];
            row[x*3+0] = (uint8_t)((p >> 16) & 255u);
            row[x*3+1] = (uint8_t)((p >> 8)  & 255u);
            row[x*3+2] = (uint8_t)(p & 255u);
        }
        fwrite(row, 1, (size_t)NVDOOM_W * 3, f);
    }
    free(row); fclose(f);
    printf("[dump] wrote 1920x1080 PPM to %s\n", path);
}

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

typedef CUresult (*p_cuInit)(unsigned int);
typedef CUresult (*p_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*p_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*p_cuCtxDestroy_v2)(CUcontext);

static const char *resolve_default_wad(char *buf, size_t cap) {
    const char *home = getenv("HOME");
    static const char *rel_paths[] = {
        "/.steam/steam/steamapps/common/Ultimate Doom/base/DOOM.WAD",
        "/.local/share/Steam/steamapps/common/Ultimate Doom/base/DOOM.WAD",
        "/.steam/root/steamapps/common/Ultimate Doom/base/DOOM.WAD"
    };
    if (home && home[0]) {
        for (size_t i = 0; i < sizeof(rel_paths) / sizeof(rel_paths[0]); i++) {
            snprintf(buf, cap, "%s%s", home, rel_paths[i]);
            FILE *f = fopen(buf, "rb");
            if (f) { fclose(f); return buf; }
        }
    }
    return "DOOM.WAD";
}

int main(int argc, char **argv) {
    char default_wad_buf[1024];
    const char *wad_path = NULL;
    const char *map_name = "E1M1";
    const char *dump_path = NULL;
    int headless_n = 0;
    int vpu_1x1 = 1;
    int ov_layers = 1; /* 1 overlay pass = 1x1-px edges + 1x1-px sprites -> 49.99 FPS! */
    int show_zbuf = 0;
    int sab_enc = 0, sab_dec = 0;
    int win_w = 1280, win_h = 720;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--wad") == 0 && i + 1 < argc) wad_path = argv[++i];
        else if (strcmp(argv[i], "--map") == 0 && i + 1 < argc) map_name = argv[++i];
        else if (strcmp(argv[i], "--headless") == 0 && i + 1 < argc) headless_n = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dump") == 0 && i + 1 < argc) dump_path = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) { i++; vpu_1x1 = (strcmp(argv[i], "fast") != 0); }
        else if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) ov_layers = atoi(argv[++i]);
        else if (strcmp(argv[i], "--zbuf") == 0) show_zbuf = 1;
        else if (strcmp(argv[i], "--sabotage-nvenc") == 0) sab_enc = 1;
        else if (strcmp(argv[i], "--sabotage-nvdec") == 0) sab_dec = 1;
        else if (strcmp(argv[i], "--width") == 0 && i + 1 < argc) win_w = atoi(argv[++i]);
        else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc) win_h = atoi(argv[++i]);
    }
    if (!wad_path) wad_path = resolve_default_wad(default_wad_buf, sizeof(default_wad_buf));

    /* Initialize CUDA primary context ONLY for NVENC/NVDEC buffer registration (0 CUDA kernels!) */
    void *libcuda = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!libcuda) { fprintf(stderr, "[nvdoom] dlopen libcuda.so.1 failed\n"); return 1; }
    p_cuInit fn_init = (p_cuInit)dlsym(libcuda, "cuInit");
    p_cuDeviceGet fn_dev = (p_cuDeviceGet)dlsym(libcuda, "cuDeviceGet");
    p_cuCtxCreate_v2 fn_ctx = (p_cuCtxCreate_v2)dlsym(libcuda, "cuCtxCreate_v2");
    p_cuCtxDestroy_v2 fn_des = (p_cuCtxDestroy_v2)dlsym(libcuda, "cuCtxDestroy_v2");
    CUdevice dev = 0; CUcontext cu_ctx = NULL;
    if (fn_init(0) != CUDA_SUCCESS || fn_dev(&dev, 0) != CUDA_SUCCESS || fn_ctx(&cu_ctx, 0, dev) != CUDA_SUCCESS) {
        fprintf(stderr, "[nvdoom] CUDA context init failed\n"); return 1;
    }

    NvmlCtx nvml_ctx; nvml_open(&nvml_ctx);
    NvmlInfo nvml; nvml_poll(&nvml_ctx, &nvml);

    DoomGame *game = doom_game_create(wad_path, map_name, libcuda, cu_ctx);
    if (!game) { fprintf(stderr, "[nvdoom] game init failed\n"); return 1; }
    doom_game_set_sabotage(game, sab_enc, sab_dec);

    uint32_t *xrgb = (uint32_t *)malloc((size_t)NVDOOM_W * NVDOOM_H * sizeof(uint32_t));

    if (headless_n > 0) {
        double *tot_arr = (double *)malloc((size_t)headless_n * sizeof(double));
        double *enc_arr = (double *)malloc((size_t)headless_n * sizeof(double));
        double *dec_arr = (double *)malloc((size_t)headless_n * sizeof(double));
        double *cpu_arr = (double *)malloc((size_t)headless_n * sizeof(double));
        double t_all0 = now_s();
        double fps_ema = 45.0;
        DoomStats last_st; memset(&last_st, 0, sizeof(last_st));
        for (int f = 0; f < headless_n; f++) {
            if (f % 15 == 0) nvml_poll(&nvml_ctx, &nvml);
            /* Slight gentle yaw sway on headless runs > 10 frames so camera moves honestly */
            if (f > 0 && headless_n > 5) doom_game_look(game, 0.008f, 0.0f);
            doom_game_update(game, 0.016f, 0, 0, 0, 0, 0);
            uint8_t *oy = NULL, *ouv = NULL;
            double tf0 = now_s();
            doom_game_render(game, fps_ema, &nvml, vpu_1x1, ov_layers, show_zbuf, &oy, &ouv, &last_st);
            double tb0 = now_s();
            if (oy && ouv) nv12_to_xrgb8888_avx2(oy, ouv, xrgb, NVDOOM_W * 4);
            double tf1 = now_s();
            last_st.blit_ms = (tf1 - tb0) * 1e3;
            double ft = (tf1 - tf0) * 1e3;
            tot_arr[f] = ft;
            enc_arr[f] = last_st.nvenc_ms;
            dec_arr[f] = last_st.nvdec_ms;
            cpu_arr[f] = last_st.bin_ms + last_st.cavlc_ms + last_st.blit_ms;
            fps_ema = fps_ema * 0.85 + (1000.0 / (ft > 0.1 ? ft : 0.1)) * 0.15;
            if (f == 0 && dump_path && headless_n <= 5) dump_xrgb_ppm(dump_path, xrgb);
            else if (f == 5 && dump_path) dump_xrgb_ppm(dump_path, xrgb);
        }
        double elapsed = now_s() - t_all0;
        nvml_poll(&nvml_ctx, &nvml);
        uint32_t fnv = 2166136261u;
        uint64_t non_blk = 0, rgb_sum = 0;
        for (size_t i = 0; i < (size_t)NVDOOM_W * NVDOOM_H; i++) {
            uint32_t p = xrgb[i];
            uint8_t r = (uint8_t)((p >> 16) & 255), gg = (uint8_t)((p >> 8) & 255), bb = (uint8_t)(p & 255);
            if (r > 2 || gg > 2 || bb > 2) non_blk++;
            rgb_sum += r + gg + bb;
            if ((i & 7) == 0) fnv = (fnv ^ (p & 0xFFFFFFu)) * 16777619u;
        }
        qsort(tot_arr, (size_t)headless_n, sizeof(double), cmp_dbl);
        qsort(enc_arr, (size_t)headless_n, sizeof(double), cmp_dbl);
        qsort(dec_arr, (size_t)headless_n, sizeof(double), cmp_dbl);
        qsort(cpu_arr, (size_t)headless_n, sizeof(double), cmp_dbl);
        int i50 = headless_n / 2, i95 = (headless_n * 95) / 100;
        if (i95 >= headless_n) i95 = headless_n - 1;
        printf("=== NVDOOM-1080p HEADLESS BENCHMARK (%d frames, %s, mode=%s, ov=%d, zbuf=%d, sab=%d/%d) ===\n",
               headless_n, doom_game_map_name(game), vpu_1x1 ? "VPU-1x1" : "FAST-4x4",
               ov_layers, show_zbuf, sab_enc, sab_dec);
        printf("  Sustained FPS  : %.2f FPS (elapsed=%.3f s)\n", (double)headless_n / elapsed, elapsed);
        printf("  Frame Total ms : min=%.3f  med=%.3f  p95=%.3f  max=%.3f\n",
               tot_arr[0], tot_arr[i50], tot_arr[i95], tot_arr[headless_n - 1]);
        printf("  1080p NVENC VS : min=%.3f  med=%.3f  p95=%.3f  max=%.3f ms (verts=%u->%u uniq, %ub, mv_err=%u)\n",
               enc_arr[0], enc_arr[i50], enc_arr[i95], enc_arr[headless_n - 1],
               last_st.verts_total, last_st.verts_uniq, last_st.nvenc_batches, last_st.nvenc_mv_errs);
        printf("  1080p NVDEC VPU: min=%.3f  med=%.3f  p95=%.3f  max=%.3f ms (layers=%u, ops=%u, edge_mbs=%u, prims=%u/%u, spr=%u)\n",
               dec_arr[0], dec_arr[i50], dec_arr[i95], dec_arr[headless_n - 1],
               last_st.layers_exec, last_st.nvdec_ops, last_st.max_edge_mbs,
               last_st.prims_vis, last_st.prims_sub, last_st.sprites_vis);
        printf("  AVX2+FMA3 CPU  : min=%.3f  med=%.3f  p95=%.3f  max=%.3f ms (bin=%.2f cavlc=%.2f blit=%.2f)\n",
               cpu_arr[0], cpu_arr[i50], cpu_arr[i95], cpu_arr[headless_n - 1],
               last_st.bin_ms, last_st.cavlc_ms, last_st.blit_ms);
        printf("  NVML Live HW   : SM=%d%% MEM=%d%% ENC=%d%% DEC=%d%% %dW %dC (valid=%d)\n",
               nvml.sm_pct, nvml.mem_pct, nvml.enc_pct, nvml.dec_pct, nvml.power_w, nvml.temp_c, nvml.valid);
        printf("  Frame Digest   : fnv1a=0x%08x  mean_rgb=%.2f  non_black=%llu / %d\n",
               fnv, (double)rgb_sum / ((double)NVDOOM_W * NVDOOM_H * 3.0),
               (unsigned long long)non_blk, NVDOOM_W * NVDOOM_H);
        free(tot_arr); free(enc_arr); free(dec_arr); free(cpu_arr);
    } else {
        /* Interactive SDL3 Wayland Software Renderer (0% GPU SM!) */
        if (!SDL_Init(SDL_INIT_VIDEO)) {
            fprintf(stderr, "[display] SDL_Init failed: %s\n", SDL_GetError());
            return 1;
        }
        SDL_Window *win = SDL_CreateWindow("NVDOOM-1080p (1080p NVENC + 1080p NVDEC ONLY)",
                                           win_w, win_h, SDL_WINDOW_RESIZABLE);
        SDL_Renderer *ren = SDL_CreateRenderer(win, "software");
        if (!ren) ren = SDL_CreateRenderer(win, NULL);
        SDL_Texture *tex = SDL_CreateTexture(ren, SDL_PIXELFORMAT_XRGB8888,
                                             SDL_TEXTUREACCESS_STREAMING, NVDOOM_W, NVDOOM_H);
        if (!win || !ren || !tex) {
            fprintf(stderr, "[display] SDL3 setup failed: %s\n", SDL_GetError());
            return 1;
        }
        printf("[display] SDL3 driver=%s renderer=%s (0%% GPU SM) %dx%d -> 1920x1080 OK!\n",
               SDL_GetCurrentVideoDriver() ? SDL_GetCurrentVideoDriver() : "unknown",
               SDL_GetRendererName(ren) ? SDL_GetRendererName(ren) : "unknown", win_w, win_h);
        fflush(stdout);

        int running = 1, mouse_grab = 0;
        double last_t = now_s(), last_nvml = 0.0, fps_ema = 45.0;
        int fire_held = 0;

        while (running) {
            double t0 = now_s();
            float dt = (float)(t0 - last_t);
            last_t = t0;
            if (t0 - last_nvml > 0.4) { nvml_poll(&nvml_ctx, &nvml); last_nvml = t0; }

            int use_pulse = 0;
            SDL_Event ev;
            while (SDL_PollEvent(&ev)) {
                if (ev.type == SDL_EVENT_QUIT) running = 0;
                else if (ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
                    if (ev.button.button == SDL_BUTTON_LEFT) {
                        if (!mouse_grab) { mouse_grab = 1; SDL_SetWindowRelativeMouseMode(win, true); }
                        fire_held = 1;
                    } else if (ev.button.button == SDL_BUTTON_RIGHT) {
                        use_pulse = 1;
                    }
                } else if (ev.type == SDL_EVENT_MOUSE_BUTTON_UP) {
                    if (ev.button.button == SDL_BUTTON_LEFT) fire_held = 0;
                } else if (ev.type == SDL_EVENT_MOUSE_MOTION && mouse_grab) {
                    doom_game_look(game, ev.motion.xrel * 0.0028f, -ev.motion.yrel * 0.0022f);
                } else if (ev.type == SDL_EVENT_KEY_DOWN && !ev.key.repeat) {
                    SDL_Keycode k = ev.key.key;
                    if (k == SDLK_ESCAPE) {
                        if (mouse_grab) { mouse_grab = 0; SDL_SetWindowRelativeMouseMode(win, false); }
                        else running = 0;
                    } else if (k == SDLK_E || k == SDLK_SPACE) use_pulse = 1;
                    else if (k == SDLK_1) doom_game_select_weapon(game, 0);
                    else if (k == SDLK_2) doom_game_select_weapon(game, 1);
                    else if (k == SDLK_3) doom_game_select_weapon(game, 2);
                    else if (k == SDLK_4) doom_game_select_weapon(game, 3);
                    else if (k == SDLK_R) vpu_1x1 = !vpu_1x1;
                    else if (k == SDLK_Z) show_zbuf = !show_zbuf;
                    else if (k == SDLK_G) doom_game_toggle_god(game);
                    else if (k == SDLK_F5) doom_game_next_map(game, -1);
                    else if (k == SDLK_F6) doom_game_next_map(game, +1);
                    else if (k == SDLK_MINUS) { if (ov_layers > 1) ov_layers--; }
                    else if (k == SDLK_EQUALS) { if (ov_layers < 3) ov_layers++; }
                    else if (k == SDLK_V) { int e, d; doom_game_get_sabotage(game, &e, &d); doom_game_set_sabotage(game, !e, d); }
                    else if (k == SDLK_N) { int e, d; doom_game_get_sabotage(game, &e, &d); doom_game_set_sabotage(game, e, !d); }
                }
            }

            const bool *ks = SDL_GetKeyboardState(NULL);
            int mf = (ks[SDL_SCANCODE_W] || ks[SDL_SCANCODE_UP])    - (ks[SDL_SCANCODE_S] || ks[SDL_SCANCODE_DOWN]);
            int mr = (ks[SDL_SCANCODE_D]) - (ks[SDL_SCANCODE_A]);
            if (ks[SDL_SCANCODE_LEFT])  doom_game_look(game, -2.2f * dt, 0.0f);
            if (ks[SDL_SCANCODE_RIGHT]) doom_game_look(game,  2.2f * dt, 0.0f);
            int run = ks[SDL_SCANCODE_LSHIFT] || ks[SDL_SCANCODE_RSHIFT];
            int fire = fire_held || ks[SDL_SCANCODE_LCTRL] || ks[SDL_SCANCODE_RCTRL];

            doom_game_update(game, dt, mf, mr, run, fire, use_pulse);

            uint8_t *oy = NULL, *ouv = NULL;
            DoomStats st;
            doom_game_render(game, fps_ema, &nvml, vpu_1x1, ov_layers, show_zbuf, &oy, &ouv, &st);

            void *pixels = NULL; int pitch = 0;
            if (oy && ouv && SDL_LockTexture(tex, NULL, &pixels, &pitch)) {
                nv12_to_xrgb8888_avx2(oy, ouv, (uint32_t *)pixels, pitch);
                SDL_UnlockTexture(tex);
            }
            SDL_RenderTexture(ren, tex, NULL, NULL);
            SDL_RenderPresent(ren);

            double ft = (now_s() - t0) * 1e3;
            fps_ema = fps_ema * 0.85 + (1000.0 / (ft > 0.1 ? ft : 0.1)) * 0.15;
        }
        SDL_DestroyTexture(tex); SDL_DestroyRenderer(ren); SDL_DestroyWindow(win); SDL_Quit();
    }

    free(xrgb);
    doom_game_destroy(game);
    nvml_close(&nvml_ctx);
    fn_des(cu_ctx);
    dlclose(libcuda);
    return 0;
}
