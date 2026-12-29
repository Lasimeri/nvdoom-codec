CC      = gcc
CFLAGS  = -O3 -mavx2 -mfma -funroll-loops -Wall -Werror -Ithird_party/nv-codec-headers/include
LDFLAGS = -lSDL3 -ldl -lm -lpthread

SRCS = src/doom_wad.c src/doom_nvenc_vs.c src/doom_nvdec_vpu.c src/doom_game.c src/main.c
OBJS = $(SRCS:src/%.c=build/%.o)
BIN  = build/nvdoom

all: $(BIN)

build/%.o: src/%.c src/nvdoom.h
	@mkdir -p build
	$(CC) $(CFLAGS) -c $< -o $@

$(BIN): $(OBJS)
	$(CC) $(CFLAGS) $(OBJS) -o $(BIN) $(LDFLAGS)

clean:
	rm -rf build/*.o $(BIN)

.PHONY: all clean
