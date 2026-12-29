#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <vector>

using Fingerprint = std::array<std::uint64_t, 32>;

std::vector<Fingerprint> read_fingerprints(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size < 0 || size % sizeof(Fingerprint) != 0) {
        throw std::runtime_error("invalid fingerprint file");
    }
    std::vector<Fingerprint> values(size / sizeof(Fingerprint));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(values.data()), size)) {
        throw std::runtime_error("failed to read fingerprints");
    }
    return values;
}

int count_bits(const Fingerprint& value) {
    int total = 0;
    for (const auto word : value) total += __builtin_popcountll(word);
    return total;
}

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    auto train = read_fingerprints(argv[1]);
    const auto query = read_fingerprints(argv[2]);
    if (train.empty()) return 3;
    std::sort(train.begin(), train.end());
    train.erase(std::unique(train.begin(), train.end()), train.end());
    std::array<std::vector<Fingerprint>, 2049> buckets;
    for (const auto& fp : train) buckets[count_bits(fp)].push_back(fp);
    std::vector<float> scores(query.size());
    #pragma omp parallel for schedule(dynamic, 16)
    for (std::size_t row = 0; row < query.size(); ++row) {
        const auto& fp = query[row];
        if (std::binary_search(train.begin(), train.end(), fp)) {
            scores[row] = count_bits(fp) > 0 ? 1.0f : 0.0f;
            continue;
        }
        const int bits = count_bits(fp);
        int best_num = 0;
        int best_den = 1;
        for (int distance = 0; distance <= std::max(bits, 2048 - bits); ++distance) {
            const int candidates[] = {bits - distance, bits + distance};
            bool remaining = false;
            for (int index = 0; index < (distance == 0 ? 1 : 2); ++index) {
                const int count = candidates[index];
                if (count < 0 || count > 2048) continue;
                if (std::min(bits, count) * best_den <= std::max(bits, count) * best_num) continue;
                remaining = true;
                for (const auto& neighbor : buckets[count]) {
                    int overlap = 0;
                    for (std::size_t word = 0; word < fp.size(); ++word) {
                        overlap += __builtin_popcountll(fp[word] & neighbor[word]);
                    }
                    const int union_count = bits + count - overlap;
                    if (overlap * best_den > best_num * union_count) {
                        best_num = overlap;
                        best_den = union_count;
                    }
                }
            }
            if (!remaining) break;
        }
        scores[row] = static_cast<float>(best_num) / best_den;
    }
    std::ofstream output(argv[3], std::ios::binary);
    output.write(reinterpret_cast<const char*>(scores.data()), scores.size() * sizeof(float));
    return output ? 0 : 4;
}
