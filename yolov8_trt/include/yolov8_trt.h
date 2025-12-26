#pragma once

#include <opencv2/opencv.hpp>
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>
#include <vector>
#include <string>
#include <iostream>
#include <memory>
#include <fstream>

// YOLO detection result struct
struct OutputParams {
    int id;                                    // Class ID
    float confidence;                          // Confidence
    cv::Rect box;                             // Bounding box
    cv::RotatedRect rotatedBox;               // Rotated bounding box (OBB)
    cv::Mat boxMask;                          // Segmentation mask
    std::vector<cv::Point2f> keyPoints;       // Key points
};

// TensorRT Logger
class TRTLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cout << msg << std::endl;
        }
    }
};

class YOLOv8TRT {
public:
    // Constructor
    YOLOv8TRT(bool isSegmentation,
              const std::string& modelPath,
              int inputWidth = 640,
              int inputHeight = 640,
              float confThreshold = 0.25,
              float iouThreshold = 0.45
              );

    ~YOLOv8TRT();

    // Inference interface
    bool detect(const cv::Mat& image, std::vector<OutputParams>& results);

    // Get class name
    void setClassNames(const std::vector<std::string>& names);
    std::string getClassName(int id) const;

    // Print detection results
    void printResults(const std::vector<OutputParams>& results) const;

    // Visualize results
    void drawResults(cv::Mat& image, const std::vector<OutputParams>& results, const std::vector<int>& maskClassIds = {});

    // Merge masks of specified classes
    cv::Mat mergeMask(const std::vector<OutputParams>& results,
                      const std::vector<int>& class_ids);

private:
    // TensorRT related
    TRTLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    // CUDA related
    cudaStream_t stream_;
    void* buffers_[4];  // Support up to 4 input/output tensors
    int inputIndex_;
    int outputIndex_;
    int maskProtoIndex_;  // Mask prototype output for segmentation model

    // Model parameters
    bool isSegmentation_;
    std::string modelPath_;
    int inputWidth_;
    int inputHeight_;
    float confThreshold_;
    float iouThreshold_;

    // Input/output information
    size_t inputSize_;
    size_t outputSize_;
    size_t maskProtoSize_;
    std::vector<float> inputData_;
    std::vector<float> outputData_;
    std::vector<float> maskProtoData_;

    // Class names
    std::vector<std::string> classNames_;

    // Random colors
    std::vector<cv::Scalar> colors_;

    // Helper functions
    void initializeEngine();
    bool buildEngineFromONNX();
    bool loadEngineFromFile(const std::string& engineFile);
    bool saveEngineToFile(const std::string& engineFile);

    void preprocessImage(const cv::Mat& image, std::vector<float>& inputTensor);
    void postprocessResults(const cv::Mat& originalImage,
                           std::vector<OutputParams>& results);

    // NMS function - returns retained indices
    std::vector<int> nms(const std::vector<OutputParams>& proposals, float iouThreshold);

    // Calculate IoU
    float calculateIoU(const cv::Rect& box1, const cv::Rect& box2);

    // LetterBox processing
    cv::Mat letterBox(const cv::Mat& image, cv::Size newShape,
                     cv::Scalar color = cv::Scalar(114, 114, 114),
                     bool auto_ = false, bool scaleFill = false,
                     bool scaleUp = true, int stride = 32);

    // Segmentation mask generation
    void generateMask(const cv::Mat& maskProposals, const cv::Mat& maskProtos,
                     OutputParams& output, const cv::Size& originalSize,
                     float maskThreshold = 0.5f);

    // Scaling parameters
    float scale_;
    int padW_;
    int padH_;

    // Segmentation related
    int numMaskCoeffs_;  // Number of mask coefficients, typically 32

    // Last processed image size
    cv::Size lastImageSize_;
};
