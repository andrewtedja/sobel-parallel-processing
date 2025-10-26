#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <opencv2/opencv.hpp>

// Constant memory bwt kernels biar read cepet
__constant__ int Gx[9];
__constant__ int Gy[9];

// image struct
struct Image
{
    int w, h;
    std::vector<unsigned char> p;
    unsigned char &at(int x, int y) { return p[y * w + x]; }
    const unsigned char &at(int x, int y) const { return p[y * w + x]; }
};

// ini buat iamge load dan save (yang diproses jpg), ini mau di serial atau paralel gaadabedanya
Image loadJPG(const std::string &f)
{
    cv::Mat mat = cv::imread(f, cv::IMREAD_GRAYSCALE);
    if (mat.empty())
        throw std::runtime_error("Failed to load image");
    Image img{mat.cols, mat.rows, std::vector<unsigned char>(mat.cols * mat.rows)};
    for (int y = 0; y < mat.rows; y++)
        for (int x = 0; x < mat.cols; x++)
            img.at(x, y) = mat.at<uchar>(y, x);
    return img;
}

void saveJPG(const Image &img, const std::string &f)
{
    cv::Mat mat(img.h, img.w, CV_8UC1);
    for (int y = 0; y < img.h; y++)
        for (int x = 0; x < img.w; x++)
            mat.at<uchar>(y, x) = img.at(x, y);
    cv::imwrite(f, mat);
}

__global__ void sobel_kernel(int in_w, int in_h, const unsigned char *in_data, int mode,
                             int n_thresholds, const int *thresholds, unsigned char *out_data) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(x < 1 || x >= in_w-1 || y < 1 || y >= in_h-1) return;

    int sx=0, sy=0;
    for(int ky=-1; ky<=1; ky++) {
        for(int kx=-1; kx<=1; kx++){
            int px = in_data[(y+ky)*in_w + (x+kx)];
            sx += px * Gx[(ky+1)*3 + (kx+1)];
            sy += px * Gy[(ky+1)*3 + (kx+1)];
        }
    }

    int g = sqrtf(float(sx*sx + sy*sy));
    if(g>255) g=255;

    if (mode==0) {
        out_data[y*in_w + x] = g;
    }
    else if (mode==1) {
        out_data[y*in_w + x] = (g > thresholds[0] ? 0 : 255);
    }
    else {
        int idx=0;
        while(idx<n_thresholds && g>thresholds[idx]) {
            idx++;
        }
        out_data[y*in_w + x] = (255*idx)/n_thresholds;
    }
}

Image sobel(const Image &in, int mode, const std::vector<int> &thresholds) {
    Image out = in;
    size_t img_size = in.p.size() * sizeof(unsigned char);
    size_t thresh_size = thresholds.size() * sizeof(int);

    unsigned char *d_in, *d_out;
    int *d_thresh = nullptr;

    cudaMalloc(&d_in, img_size);
    cudaMalloc(&d_out, img_size);
    if(!thresholds.empty()) cudaMalloc(&d_thresh, thresh_size);

    cudaMemcpy(d_in, in.p.data(), img_size, cudaMemcpyHostToDevice);
    if(!thresholds.empty())
        cudaMemcpy(d_thresh, thresholds.data(), thresh_size, cudaMemcpyHostToDevice);

    dim3 block(16,16);
    dim3 grid((in.w + 15)/16, (in.h + 15)/16);

    sobel_kernel<<<grid, block>>>(in.w, in.h, d_in, mode, thresholds.size(), d_thresh, d_out);
    cudaDeviceSynchronize();

    cudaMemcpy(out.p.data(), d_out, img_size, cudaMemcpyDeviceToHost);

    cudaFree(d_in);
    cudaFree(d_out);
    if(d_thresh) cudaFree(d_thresh);

    return out;
}

int main(int argc,char*argv[]){
    if (argc < 4){
        std::cerr << "Usage: ./cuda n input.jpg output.jpg > output.txt\n";
        return 1;
    }
    
    int n = std::stoi(argv[1]);
    std::string inputFile  = argv[2];
    std::string outputFile = argv[3];

    if (n < 0)
    {
        std::cerr << "Error: n must be greater than or equal to 0\n";
        return 1;
    }

    int mode;
    std::vector<int> thresholds;
    
    if (n == 0){
        mode = 0; // gradient magnitude
    }
    else if (n == 1){
        mode = 1; // Binary threshold
        thresholds.push_back(128);
    }
    else{
        mode = 2; // Multi-level thresholds
        for (int i = 1; i < n; i++)
        {
            int threshold = (255 * i) / n;
            thresholds.push_back(threshold);
        }
    }

    // init kernel x, y dan copy host ke constant memory gpu
    int Gx_data[]={-1,0,1,-2,0,2,-1,0,1};
    int Gy_data[]={1,2,1,0,0,0,-1,-2,-1};
    cudaMemcpyToSymbol(Gx,Gx_data,9*sizeof(int));
    cudaMemcpyToSymbol(Gy,Gy_data,9*sizeof(int));

    auto t0 = std::chrono::high_resolution_clock::now();
    Image img = loadJPG(inputFile);
    auto t1 = std::chrono::high_resolution_clock::now();
    Image res = sobel(img, mode, thresholds);
    auto t2 = std::chrono::high_resolution_clock::now();
    saveJPG(res, outputFile);
    auto t3 = std::chrono::high_resolution_clock::now();

    auto tInput  = std::chrono::duration_cast<std::chrono::milliseconds>(t1-t0).count();
    auto tProc   = std::chrono::duration_cast<std::chrono::milliseconds>(t2-t1).count();
    auto tOutput = std::chrono::duration_cast<std::chrono::milliseconds>(t3-t2).count();

    std::cout<<"================ Sobel Edge Detection ================\n";
    std::cout<<"Program Type : CUDA\n";
    std::cout<<"------------------------------------------------------\n";
    std::cout<<"Mode         : "<<mode<<"\n";
    if (!thresholds.empty()) {
        std::cout << "Threshold(s) : ";
        for (auto t : thresholds) std::cout << t << " ";
        std::cout << "\n";
    }
    std::cout<<"------------------------------------------------------\n";
    std::cout<<"Timing (ms)\n";
    std::cout<<"  Input      : "<<tInput<<"\n";
    std::cout<<"  Processing : "<<tProc<<"\n";
    std::cout<<"  Output     : "<<tOutput<<"\n";
    std::cout<<"======================================================\n";
}
