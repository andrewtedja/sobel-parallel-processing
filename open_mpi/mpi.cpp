#include <mpi.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <fstream>
#include <string>
#include <opencv2/opencv.hpp>

// image struct
struct Image {
    int w, h;
    std::vector<unsigned char> p;
    unsigned char& at(int x, int y) { return p[y * w + x]; }
    const unsigned char& at(int x, int y) const { return p[y * w + x]; }
};

Image loadJPG(const std::string &f) {
    cv::Mat mat = cv::imread(f, cv::IMREAD_GRAYSCALE);
    if(mat.empty()) throw std::runtime_error("Failed to load image");
    Image img{mat.cols, mat.rows, std::vector<unsigned char>(mat.cols * mat.rows)};
    for(int y=0; y<mat.rows; y++)
        for(int x=0; x<mat.cols; x++)
            img.at(x,y) = mat.at<uchar>(y,x);
    return img;
}

void saveJPG(const Image &img, const std::string &f) {
    cv::Mat mat(img.h, img.w, CV_8UC1);
    for(int y=0; y<img.h; y++)
        for(int x=0; x<img.w; x++)
            mat.at<uchar>(y,x) = img.at(x,y);
    cv::imwrite(f, mat);
}

Image sobel(const Image &in, int mode, const std::vector<int>& thresholds) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);

    // broadcast ukuran dulu
    int W = 0, H = 0;
    if (rank == 0) { W = in.w; H = in.h; }
    MPI_Bcast(&W, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&H, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (W<=0 || H<=0) return Image{0,0,{}};

    // hitung rows & start
    int base = H / size;
    int rem  = H % size;
    int rows = base + (rank < rem ? 1 : 0);
    int start = (rank < rem) ? rank * (base+1) : rank * base + rem;

    // halo (ato padding) untuk tiap rank
    int halo_up  = (start > 0) ? 1 : 0;
    int halo_down= (start + rows < H) ? 1 : 0;
    int recv_rows = rows + halo_up + halo_down;

    std::vector<unsigned char> local(recv_rows * W);

    // rank 0 kirim potongan ke tiap rank
    if (rank == 0) {
        for (int r = 0; r < size; ++r) {
            int r_rows = base + (r < rem ? 1 : 0);
            int r_start = (r < rem) ? r * (base+1) : r * base + rem;
            int r_up = (r_start > 0) ? 1 : 0;
            int r_down = (r_start + r_rows < H) ? 1 : 0;
            int send_rows = r_rows + r_up + r_down;
            const unsigned char* ptr = in.p.data() + (r_start - r_up) * W;

            if (r == 0) {
                // simpan potongan untuk rank 0
                std::copy(ptr, ptr + send_rows * W, local.begin());
            } else {
                MPI_Send(&r_rows, 1, MPI_INT, r, 0, MPI_COMM_WORLD);
                MPI_Send(&r_start,1, MPI_INT, r, 0, MPI_COMM_WORLD);
                MPI_Send(ptr, send_rows * W, MPI_UNSIGNED_CHAR, r, 0, MPI_COMM_WORLD);
            }
        }
    } else {
        // worker terima ingpo
        int r_rows=0, r_start=0;
        MPI_Recv(&r_rows, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(&r_start,1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        
        // bikin halo ama recv_rows
        halo_up  = (r_start > 0) ? 1 : 0;
        halo_down= (r_start + r_rows < H) ? 1 : 0;
        recv_rows = r_rows + halo_up + halo_down;
        local.resize(recv_rows * W);
        MPI_Recv(local.data(), recv_rows * W, MPI_UNSIGNED_CHAR, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        
        // update local rows ama start
        rows = r_rows;
        start = r_start;
    }

    std::vector<unsigned char> out_local(rows * W, 0);

    int Gx[3][3] = {{-1,0,1},{-2,0,2},{-1,0,1}};
    int Gy[3][3] = {{1,2,1},{0,0,0},{-1,-2,-1}};

    for (int y_local = halo_up; y_local < halo_up + rows; ++y_local) {
        for (int x = 1; x < W - 1; ++x) {
            if (y_local - 1 < 0 || y_local + 1 >= recv_rows) continue;

            int sx = 0, sy = 0;
            for (int ky = -1; ky <= 1; ++ky)
                for (int kx = -1; kx <= 1; ++kx) {
                    int pix = local[(y_local + ky) * W + (x + kx)];
                    sx += pix * Gx[ky + 1][kx + 1];
                    sy += pix * Gy[ky + 1][kx + 1];
                }
            int g = (int)std::sqrt((double)sx * sx + (double)sy * sy);
            if (g > 255) g = 255;

            unsigned char val;
            if (mode == 0) val = (unsigned char)g;
            else if (mode == 1) val = (g > thresholds[0]) ? 0 : 255;
            else {
                int idx = 0;
                while (idx < (int)thresholds.size() && g > thresholds[idx]) ++idx;
                int bins = (int)thresholds.size() + 1;
                val = (unsigned char)((255 * idx) / (bins - 1));
            }

            out_local[(y_local - halo_up) * W + x] = val;
        }
    }

    // merge ke rank 0
    Image out;
    if (rank == 0) {
        out.w = W; out.h = H; out.p.assign(W * H, 0);
        if (rows > 0) std::copy(out_local.begin(), out_local.end(), out.p.begin() + start * W);
        for (int r = 1; r < size; ++r) {
            int r_rows = 0, r_start = 0;
            MPI_Recv(&r_rows, 1, MPI_INT, r, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Recv(&r_start,1, MPI_INT, r, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            if (r_rows > 0) {
                std::vector<unsigned char> tmp(r_rows * W);
                MPI_Recv(tmp.data(), r_rows * W, MPI_UNSIGNED_CHAR, r, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                std::copy(tmp.begin(), tmp.end(), out.p.begin() + r_start * W);
            }
        }
    } else {
        MPI_Send(&rows, 1, MPI_INT, 0, 1, MPI_COMM_WORLD);
        MPI_Send(&start,1, MPI_INT, 0, 1, MPI_COMM_WORLD);
        if (rows > 0) MPI_Send(out_local.data(), rows * W, MPI_UNSIGNED_CHAR, 0, 1, MPI_COMM_WORLD);
    }

    return out;
}

int main(int argc,char*argv[]){
    MPI_Init(&argc,&argv);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);

    if(argc<4){
        if(rank==0) std::cerr<<"Usage: ./main n input.jpg output.jpg > output.txt\n";
        MPI_Finalize();
        return 1;
    }

    int n = std::stoi(argv[1]);
    std::string inputFile  = argv[2];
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
        for (int i = 1; i < n; i++) thresholds.push_back((255 * i) / n);
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    Image img;
    if(rank==0) img=loadJPG(inputFile);

    auto t1 = std::chrono::high_resolution_clock::now();
    Image res=sobel(img,mode,thresholds);
    auto t2 = std::chrono::high_resolution_clock::now();

    if(rank==0){
        saveJPG(res,outputFile);
        auto t3 = std::chrono::high_resolution_clock::now();
        auto tInput  = std::chrono::duration_cast<std::chrono::milliseconds>(t1-t0).count();
        auto tProc   = std::chrono::duration_cast<std::chrono::milliseconds>(t2-t1).count();
        auto tOutput = std::chrono::duration_cast<std::chrono::milliseconds>(t3-t2).count();

        std::cout << "================ Sobel Edge Detection ================\n";
        std::cout << "Program Type : MPI Parallel\n";
        std::cout << "------------------------------------------------------\n";
        std::cout << "Mode         : " << mode << "\n";
        if (!thresholds.empty()) {
            std::cout << "Threshold(s) : ";
            for (auto t : thresholds) std::cout << t << " ";
            std::cout << "\n";
        }
        std::cout << "------------------------------------------------------\n";
        std::cout << "Timing (ms)\n";
        std::cout << "  Input      : " << tInput  << "\n";
        std::cout << "  Processing : " << tProc   << "\n";
        std::cout << "  Output     : " << tOutput << "\n";
        std::cout << "======================================================\n";
    }

    MPI_Finalize();
    return 0;
}
