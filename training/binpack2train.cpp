// Converts a Stockfish .binpack into the trainer's format (see src/datagen.hpp):
//     binpack2train <in.binpack> <out_dir> <keep_prob> <seed> [max_positions]
// Keeps quiet positions the way datagen does (not in check, best move not a capture or a
// promotion, |score| < 10000), each with probability keep_prob. Scores are written as
// stored (Stockfish internal units, White's point of view); rescale them afterwards.
// Needs the binpack reader from nnue-pytorch (data_loader/cpp/lib: binpack.h, chess.h,
// arithmetic.h, compressed_hash.h, nodchip.h, rng.h, training_data_entry.h) in tools/binpack/.
// Build: g++ -O2 -std=c++20 -march=native -Itools/binpack training/binpack2train.cpp
//            -o tools/binpack/binpack2train.exe
// Leela data used so far: linrock/test80-2024 on Hugging Face, Feb 2024 file
// (6.9 GB .zst, 3.16B positions), keep_prob 0.07 -> 134.7M quiet positions.
#include "binpack.h"

#include <cstdio>
#include <random>
#include <string>

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: binpack2train in.binpack out_dir keep_prob seed [max]\n");
        return 1;
    }
    std::string in = argv[1], out = argv[2];
    double keep = std::atof(argv[3]);
    std::mt19937_64 rng(std::strtoull(argv[4], nullptr, 10));
    unsigned long long max_n = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : ~0ull;
    std::uniform_real_distribution<double> u(0, 1);

    FILE* fb = std::fopen((out + "/boards.u8").c_str(), "wb");
    FILE* fs = std::fopen((out + "/scores.i16").c_str(), "wb");
    FILE* ft = std::fopen((out + "/stm.u8").c_str(), "wb");
    FILE* fr = std::fopen((out + "/results.u8").c_str(), "wb");
    if (!fb || !fs || !ft || !fr) { std::fprintf(stderr, "cannot open outputs in %s\n", out.c_str()); return 1; }

    binpack::CompressedTrainingDataEntryReader reader(in, std::ios_base::in | std::ios_base::binary);
    unsigned long long seen = 0, kept = 0;
    while (reader.hasNext() && kept < max_n) {
        auto e = reader.next();
        if (++seen % 100000000 == 0) std::fprintf(stderr, "%llu seen, %llu kept\n", seen, kept);
        if (u(rng) >= keep) continue;
        if (e.score >= 10000 || e.score <= -10000) continue;
        if (e.move.type == chess::MoveType::Promotion || e.isCapturingMove() || e.isInCheck()) continue;

        unsigned char board[32] = {0};
        for (int sq = 0; sq < 64; sq++) {
            chess::Piece p = e.pos.pieceAt(chess::Square(sq));
            if (p == chess::Piece::none()) continue;
            int code = 1 + static_cast<int>(p.type()) + (p.color() == chess::Color::Black ? 6 : 0);
            board[sq >> 1] |= static_cast<unsigned char>(code << ((sq & 1) * 4));
        }
        bool white = e.pos.sideToMove() == chess::Color::White;
        std::int16_t score = white ? e.score : static_cast<std::int16_t>(-e.score);
        int res_w = white ? e.result : -e.result;          // -1, 0, 1 from White's view
        unsigned char res = static_cast<unsigned char>(res_w + 1);
        unsigned char stm = white ? 1 : 0;
        std::fwrite(board, 1, 32, fb);
        std::fwrite(&score, 2, 1, fs);
        std::fwrite(&stm, 1, 1, ft);
        std::fwrite(&res, 1, 1, fr);
        kept++;
    }
    std::fclose(fb); std::fclose(fs); std::fclose(ft); std::fclose(fr);
    std::fprintf(stderr, "done: %llu seen, %llu kept\n", seen, kept);
    return 0;
}
