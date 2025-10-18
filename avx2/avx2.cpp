#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <opencv2/opencv.hpp>
#include <immintrin.h>  // AVX2

struct Image {
    int w, h;
    std::vector<unsigned char> p;
    unsigned char& at(int x, int y) { return p[y * w + x]; }
    const unsigned char& at(int x, int y) const { return p[y * w + x]; }
};

Image loadJPG(const std::string &f) {
    cv::Mat mat = cv::imread(f, cv::IMREAD_GRAYSCALE);
    if (mat.empty()) throw std::runtime_error("Failed to load image");
    
    Image img{mat.cols, mat.rows, std::vector<unsigned char>(mat.cols * mat.rows)};
    for (int y = 0; y < mat.rows; y++)
        for (int x = 0; x < mat.cols; x++)
            img.at(x, y) = mat.at<uchar>(y, x);
    return img;
}

void saveJPG(const Image &img, const std::string &f) {
    cv::Mat mat(img.h, img.w, CV_8UC1);
    for (int y = 0; y < img.h; y++)
        for (int x = 0; x < img.w; x++)
            mat.at<uchar>(y, x) = img.at(x, y);
    cv::imwrite(f, mat);
}

Image sobel(const Image &in, int mode, const std::vector<int> &thresholds) {
    int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
    int Gy[3][3] = {{1, 2, 1}, {0, 0, 0}, {-1, -2, -1}};
    Image out = in;

    for (int y = 1; y < in.h - 1; y++) {
        int x = 1;
        
        // Proses 16 piksel sekaligus dengan AVX2
        for (; x <= in.w - 1 - 16; x += 16) {
            // Akumulator untuk Gx dan Gy (split menjadi low dan high karena 16 piksel)
            __m256i sx_acc_lo = _mm256_setzero_si256();
            __m256i sx_acc_hi = _mm256_setzero_si256();
            __m256i sy_acc_lo = _mm256_setzero_si256();
            __m256i sy_acc_hi = _mm256_setzero_si256();
            
            // Konvolusi 3x3
            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    short gx_kernel = (short)Gx[ky + 1][kx + 1];
                    short gy_kernel = (short)Gy[ky + 1][kx + 1];
                    
                    // Skip jika kedua kernel adalah 0
                    if (gx_kernel == 0 && gy_kernel == 0) continue;
                    
                    // Load 16 piksel (8-bit unsigned char)
                    __m128i pixels_8bit = _mm_loadu_si128(
                        (const __m128i*)&in.at(x + kx, y + ky)
                    );
                    
                    // Konversi 16 x 8-bit -> 16 x 16-bit (split menjadi 2 register 256-bit)
                    __m256i pixels_16bit = _mm256_cvtepu8_epi16(pixels_8bit);
                    
                    // Broadcast kernel ke 16 elemen
                    __m256i k_gx = _mm256_set1_epi16(gx_kernel);
                    __m256i k_gy = _mm256_set1_epi16(gy_kernel);
                    
                    // Perkalian 16-bit: pixels * kernel
                    __m256i sx_mul = _mm256_mullo_epi16(pixels_16bit, k_gx);
                    __m256i sy_mul = _mm256_mullo_epi16(pixels_16bit, k_gy);
                    
                    // Konversi 16-bit -> 32-bit untuk akumulasi (split low/high 8 elemen)
                    __m256i sx_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(sx_mul));
                    __m256i sx_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(sx_mul, 1));
                    __m256i sy_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(sy_mul));
                    __m256i sy_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(sy_mul, 1));
                    
                    // Akumulasi
                    sx_acc_lo = _mm256_add_epi32(sx_acc_lo, sx_lo);
                    sx_acc_hi = _mm256_add_epi32(sx_acc_hi, sx_hi);
                    sy_acc_lo = _mm256_add_epi32(sy_acc_lo, sy_lo);
                    sy_acc_hi = _mm256_add_epi32(sy_acc_hi, sy_hi);
                }
            }
            
            // Konversi akumulator int32 -> float untuk sqrt
            __m256 sx_lo_f = _mm256_cvtepi32_ps(sx_acc_lo);
            __m256 sx_hi_f = _mm256_cvtepi32_ps(sx_acc_hi);
            __m256 sy_lo_f = _mm256_cvtepi32_ps(sy_acc_lo);
            __m256 sy_hi_f = _mm256_cvtepi32_ps(sy_acc_hi);
            
            // Hitung magnitude: sqrt(sx^2 + sy^2)
            __m256 sx_sq_lo = _mm256_mul_ps(sx_lo_f, sx_lo_f);
            __m256 sx_sq_hi = _mm256_mul_ps(sx_hi_f, sx_hi_f);
            __m256 sy_sq_lo = _mm256_mul_ps(sy_lo_f, sy_lo_f);
            __m256 sy_sq_hi = _mm256_mul_ps(sy_hi_f, sy_hi_f);
            
            __m256 sum_sq_lo = _mm256_add_ps(sx_sq_lo, sy_sq_lo);
            __m256 sum_sq_hi = _mm256_add_ps(sx_sq_hi, sy_sq_hi);
            
            __m256 mag_lo_f = _mm256_sqrt_ps(sum_sq_lo);
            __m256 mag_hi_f = _mm256_sqrt_ps(sum_sq_hi);
            
            // Clamp ke [0, 255]
            __m256 zero = _mm256_setzero_ps();
            __m256 max_val = _mm256_set1_ps(255.0f);
            mag_lo_f = _mm256_min_ps(_mm256_max_ps(mag_lo_f, zero), max_val);
            mag_hi_f = _mm256_min_ps(_mm256_max_ps(mag_hi_f, zero), max_val);
            
            // Konversi float -> int32
            __m256i mag_lo_i = _mm256_cvtps_epi32(mag_lo_f);
            __m256i mag_hi_i = _mm256_cvtps_epi32(mag_hi_f);
            
            // Pack 32-bit -> 16-bit (8 + 8 = 16 elemen)
            __m256i mag_16bit = _mm256_packus_epi32(mag_lo_i, mag_hi_i);
            
            // Permute untuk urutan yang benar (AVX2 quirk)
            mag_16bit = _mm256_permute4x64_epi64(mag_16bit, 0xD8); // 0xD8 = 11011000
            
            // Pack 16-bit -> 8-bit (16 elemen)
            __m128i mag_8bit = _mm_packus_epi16(
                _mm256_castsi256_si128(mag_16bit),
                _mm256_extracti128_si256(mag_16bit, 1)
            );
            
            // Store hasil sementara ke array
            unsigned char mag_vals[16];
            _mm_storeu_si128((__m128i*)mag_vals, mag_8bit);
            
            // Apply threshold per piksel
            for (int i = 0; i < 16; i++) {
                int g = mag_vals[i];
                
                if (mode == 0) {
                    out.at(x + i, y) = (unsigned char)g;
                } else if (mode == 1) {
                    out.at(x + i, y) = (g > thresholds[0]) ? 0 : 255;
                } else {
                    int bins = thresholds.size() + 1;
                    int idx = 0;
                    while (idx < (int)thresholds.size() && g > thresholds[idx]) idx++;
                    out.at(x + i, y) = (unsigned char)((255 * idx) / (bins - 1));
                }
            }
        }
        
        // Loop serial untuk sisa piksel
        for (; x < in.w - 1; x++) {
            int sx = 0, sy = 0;
            for (int ky = -1; ky <= 1; ky++)
                for (int kx = -1; kx <= 1; kx++) {
                    int px = in.at(x + kx, y + ky);
                    sx += px * Gx[ky + 1][kx + 1];
                    sy += px * Gy[ky + 1][kx + 1];
                }
            int g = (int)std::sqrt((double)sx * sx + (double)sy * sy);
            if (g > 255) g = 255;
            
            if (mode == 0) {
                out.at(x, y) = (unsigned char)g;
            } else if (mode == 1) {
                out.at(x, y) = (g > thresholds[0]) ? 0 : 255;
            } else {
                int bins = thresholds.size() + 1;
                int idx = 0;
                while (idx < (int)thresholds.size() && g > thresholds[idx]) idx++;
                out.at(x, y) = (unsigned char)((255 * idx) / (bins - 1));
            }
        }
    }
    return out;
}

int main(int argc, char *argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: ./avx2 n input.jpg output.jpg > output.txt\n";
        return 1;
    }

    int n = std::stoi(argv[1]);
    std::string inputFile = argv[2];
    std::string outputFile = argv[3];

    int mode;
    std::vector<int> thresholds;

    if (n == 0) {
        mode = 0;
    } else if (n == 1) {
        mode = 1;
        thresholds.push_back(128);
    } else {
        mode = 2;
        for (int i = 1; i < n; i++) {
            thresholds.push_back((255 * i) / n);
        }
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    Image img = loadJPG(inputFile);
    auto t1 = std::chrono::high_resolution_clock::now();
    Image res = sobel(img, mode, thresholds);
    auto t2 = std::chrono::high_resolution_clock::now();
    saveJPG(res, outputFile);
    auto t3 = std::chrono::high_resolution_clock::now();

    auto tInput = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    auto tProc = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();
    auto tOutput = std::chrono::duration_cast<std::chrono::milliseconds>(t3 - t2).count();

    std::cout << "================ Sobel Edge Detection ================\n";
    std::cout << "Program Type : AVX2 Parallel\n";
    std::cout << "------------------------------------------------------\n";
    std::cout << "Mode         : " << mode << "\n";
    if (!thresholds.empty()) {
        std::cout << "Threshold(s) : ";
        for (auto t : thresholds) std::cout << t << " ";
        std::cout << "\n";
    }
    std::cout << "------------------------------------------------------\n";
    std::cout << "Timing (ms)\n";
    std::cout << "  Input      : " << tInput << "\n";
    std::cout << "  Processing : " << tProc << "\n";
    std::cout << "  Output     : " << tOutput << "\n";
    std::cout << "======================================================\n";

    return 0;
}