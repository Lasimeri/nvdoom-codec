# NVDOOM-1080p

Playable DOOM engine loading an authentic `DOOM.WAD` (Ultimate DOOM `E1M1..E4M9`) rendered strictly on **1080p NVENC** and **1080p NVDEC** fixed-function video coding silicon: **0 CUDA kernels**, **0 GPU 3D/GLSL/Vulkan shaders**, and **0% GPU SM** presentation (SDL3 `software` renderer with AVX2+FMA3 NV12->XRGB8888 blit).

## Silicon Architecture

```text
╔══════════════════════════════════════════════════════════════════════════════════════════════╗
║  NVDOOM-1080p: PLAYABLE DOOM ENGINE ON GA102 1080p NVENC + 1080p NVDEC ONLY (0 CUDA / 0 3D)  ║
║  Host: Ryzen 7 5800X (AVX2+FMA3) + RTX 3090 Ti (GA102) | Input: User-supplied DOOM.WAD       ║
╠══════════════════════════════════════════════════════════════════════════════════════════════╣
║  MAIN THREAD (CPU + GA102 ENGINE 1: 1080p NVENC)  ║  WORKER THREAD (GA102 ENGINE 2: NVDEC)   ║
║  ┌─────────────────────────────────────────────┐  ║  ┌────────────────────────────────────┐  ║
║  │ DOOM.WAD IWAD Loader (src/doom_wad.c)       │  ║  │ 16-Reg H.264 L5.1 DPB (1920x1080)  │  ║
║  │ 36 maps (E1M1..E4M9), 0-leak BSP polygen    │  ║  │ R0:STENCIL(4096 1x1) R2:CONST_255  │  ║
║  │ PLAYPAL, TEXTURE1/2, FLATS, SPRITES, STBAR  │  ║  │ R1/R3:WALLS(+8px) R7:FLATS(+8px)   │  ║
║  └──────────────────────┬──────────────────────┘  ║  │ R8/R9:SPR_RGB+1x1_MSK R10:6x STBAR │  ║
║                         ▼                         ║  │ R15:SKY1..4  R4:ZBUF  R5:COLOR_BUF │  ║
║  ┌─────────────────────────────────────────────┐  ║  └─────────────────┬──────────────────┘  ║
║  │ DOOM Gameplay + Physics (src/doom_game.c)   │  ║                    ▼                     ║
║  │ WASD+Mouse, Doors, Weapons 1-4, Monsters AI │  ║  ┌────────────────────────────────────┐  ║
║  └──────────────────────┬──────────────────────┘  ║  │ 1080p NVDEC VPU (doom_nvdec_vpu.c) │  ║
║                         ▼                         ║  │ 1. BASE P_8x8 (R1/R3/R7/R15 + WP)  │  ║
║  ┌─────────────────────────────────────────────┐  ║  │ 2. OV0 B_8x8(B_Bi_4x4) 1x1 Stencil │  ║
║  │ 1080p NVENC ME-Only VS (doom_nvenc_vs.c)    │  ║  │    + P_8x8 TEX + 4x B_Bi_16x16 MUX │  ║
║  │ 4117->1305 uniq verts, 2b, 4.79ms, 0 mv_err │  ║  │ 3. SPR R8/R9 1x1 Cutout + 4x MUX   │  ║
║  │ 13-bit base-64 WHT SATD, AVX2 MVP templates │  ║  │ 4. HUD B-frame (6x STBAR + PainWP) │  ║
║  └──────────────────────┬──────────────────────┘  ║  │ VPU-1x1: 49.99 FPS (14ops,DEC 84%) │  ║
║                         ▼                         ║  │ FAST-4x4:74.78 FPS (8ops, DEC 72%) │  ║
║  ┌─────────────────────────────────────────────┐  ║  │ HW-ZBUF: 89.75 FPS (7ops, DEC 74%) │  ║
║  │ AVX2 8-Wide 4x4 Binning + Dual-Track BASE   ├──┼─▶└─────────────────┬──────────────────┘  ║
║  │ Incremental UV + rcp_ss (2.53ms) -> Job[0/1]│  ║                    │ NV12 Pinned DMA     ║
║  └─────────────────────────────────────────────┘  ║                    ▼                     ║
║  ┌─────────────────────────────────────────────┐  ║  ┌────────────────────────────────────┐  ║
║  │ SDL3 Wayland Software Renderer (0% GPU SM)  │◀─┼──┤ AVX2+FMA3 NV12->XRGB8888 (0.81ms)  │  ║
║  │ 1280x720 -> 1920x1080 Live Window (main.c)  │  ║  │ Live NVML: SM=5-9% ENC=13-29%      │  ║
║  └─────────────────────────────────────────────┘  ║  └────────────────────────────────────┘  ║
╚══════════════════════════════════════════════════════════════════════════════════════════════╝
```

### How It Runs Without Shaders or CUDA
1. **1080p NVENC ME-Only 3D Vertex Shader (`src/doom_nvenc_vs.c`)**:
   - Computes `V_clip = MVP * [x, y, z, 1]^T` on GA102 H.264 Motion Estimation silicon via the 4x4 Walsh-Hadamard SATD identity with dual-corner Gold-code pilots (`mv_err = 0`).
   - Uses 13-bit signed base-64 (`hi + lo`, `0.38` DOOM-unit precision), float `(x,y,z)` VBO vertex deduplication (`4,117 -> 1,305` unique vertices = `2` batches on `E1M1`), AVX2 MVP sign-plane synthesis, persistent VRAM `d_ref` caching, and 16-buffer async FIFO pipelining.
2. **1080p NVDEC 16-Register H.264 Level 5.1 VPU (`src/doom_nvdec_vpu.c`)**:
   - **Dual-Band `1920x448` Atlases (`BAND0_Y=0`, `BAND1_Y=576`)** keep every vertical MV strictly inside H.264 Level 5.1 `[-2032, +1472]`.
   - **1x1-Pixel Polygon Rasterizer**: Evaluates all polygon edge stencils across 1080p in 1 single slice via `B_8x8(B_Bi_4x4)` (`L=0, w0=2, w1=2, o1=-1` hardware saturating addition) sampling `4,096` half-plane stencils in `R0`, paired with dual-track watertight `BASE` (`interior_z` on pure silhouettes, `center_z` on `seam_cnt >= 2` internal seams) and `+8 px` periodic wrap gutters eliminating 6-tap FIR edge bleed.
   - **1x1-Pixel Hardware Alpha-Cutout Sprites & Weapons**: Packs active map enemies, barrels, pickups, fireballs, and `3x` weapons into `R8` (`RGB`) + `R9` (`0=OPAQUE / 255=TRANSPARENT`) composited 100% on NVDEC via `4` `B_Bi_16x16` VRAM MUX ops.
   - **Genuine `DOOM.WAD` `STBAR` + `SKY1..4`**: `R10` holds `6x`-scaled `STBAR`, `STTNUM0..9/%/-`, `STFST` Doomguy mugshots, and `STKEYS`; `R15` holds yaw-scrolling `SKY1..4`; pain/pickup screen flashes run via hardware L0 Weighted Prediction offsets.
   - **Concurrent Double-Buffered Pipeline**: Main thread runs `1080p NVENC VS` + `AVX2 8-wide 4x4 binning` while a dedicated `pthread` simultaneously drives `CAVLC` (AVX2 32-byte zero-pair EPB scanner, `P_SKIP` empty-MB runs) + `1080p NVDEC`.

## Measured Performance (RTX 3090 Ti GA102 + Ryzen 7 5800X, `1920x1080`)

| Mode & Map | Sustained FPS | Frame ms (`min / med / p95 / max`) | `NVENC` / `NVDEC` / `CPU` med ms | Live `nvidia-smi dmon` |
| :--- | :---: | :---: | :---: | :--- |
| **`E1M1` `VPU-1x1` (`1-OV`, `14` ops)** | **49.99 FPS** | `11.047 / 19.260 / 23.838 / 45.344` | `4.795 / 14.464 / 8.263` | `SM=7% ENC=16% DEC=82-84%` |
| **`E1M1` `VPU-1x1` (`2-OV`, `20` ops)** | **38.50 FPS** | `9.013 / 25.912 / 26.891 / 38.374` | `4.793 / 20.182 / 9.339` | `SM=5-6% ENC=13% DEC=88-90%` |
| **`E1M1` `FAST-4x4` (`8` ops)** | **74.78 FPS** | `7.676 / 13.383 / 15.099 / 25.426` | `4.892 / 8.944 / 6.953` | `SM=9% ENC=22-24% DEC=69-72%` |
| **`E1M1` Live HW Z-Buffer (`R4`, `7` ops)** | **89.75 FPS** | `7.658 / 10.890 / 11.857 / 23.136` | `4.971 / 6.647 / 8.229` | `SM=11% ENC=29% DEC=74%` |
| **`E1M2` `VPU-1x1` (`1-OV`, `200` secs)** | **30.54 FPS** | `16.799 / 32.799 / 54.353 / 54.353` | `8.659 / 20.711 / 15.368` | `SM=9% ENC=14% DEC=73%` |

Causal hardware sabotage checks (`--sabotage-nvenc` -> `0 / 1,098` visible world prims; `--sabotage-nvdec` -> `0 / 2,073,600` non-black pixels, `mean_rgb = 0.00`) prove both video coding engines are causally in the render path.

## Build & Run

Requires Linux x86_64 with AVX2+FMA3, NVIDIA driver (`libcuda.so.1`, `libnvidia-encode.so.1`, `libnvcuvid.so.1`), `gcc`, `SDL3`, and your own `DOOM.WAD` (not included in this repository).

```bash
make -j8
./build/nvdoom --wad "/path/to/DOOM.WAD" --map E1M1 --mode vpu --layers 1
```

If `--wad` is omitted, `nvdoom` auto-checks `~/.steam/steam/steamapps/common/Ultimate Doom/base/DOOM.WAD`, `~/.local/share/Steam/steamapps/common/Ultimate Doom/base/DOOM.WAD`, and `./DOOM.WAD`.

### Headless Benchmarks & Sabotage Flags
```bash
./build/nvdoom --map E1M1 --mode vpu --layers 1 --headless 90 --dump frame.ppm
./build/nvdoom --map E1M1 --mode fast --headless 120
./build/nvdoom --map E1M1 --mode vpu --zbuf --headless 60
./build/nvdoom --map E1M1 --mode vpu --sabotage-nvenc --headless 4
./build/nvdoom --map E1M1 --mode vpu --sabotage-nvdec --headless 4
```

### Controls
- **WASD + Mouse-Look**: Move and aim (click window to lock mouse; `Esc` releases / quits)
- **LMB / Ctrl**: Fire weapon | **1-4**: Fist / Pistol / Shotgun / Chaingun
- **E / Space / RMB**: Open doors, switches, and level exits | **Shift**: Run
- **R**: Toggle `VPU-1x1` (`~50 FPS`) vs `FAST-4x4` (`~75 FPS`)
- **Z**: Toggle live `1x1`-pixel Hardware Z-Buffer (`R4`, `~90 FPS`)
- **- / =**: Adjust `1x1`-pixel overlay layers (`1..3`)
- **F5 / F6**: Previous / Next WAD map (`E1M1..E4M9`) | **G**: God mode
- **V / N**: Live NVENC / NVDEC causal sabotage toggles

## Credits & Licensing
- `third_party/nv-codec-headers` contains FFmpeg's MIT-licensed NVIDIA Video Codec SDK dynamic loader headers.
- Proprietary DOOM game assets (`DOOM.WAD`) are NOT distributed; supply your own legally owned copy.
