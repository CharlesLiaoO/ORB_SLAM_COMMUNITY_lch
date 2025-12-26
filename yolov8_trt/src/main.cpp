#include "yolov8_trt.h"
#include <iostream>
#include <chrono>
#include <thread>
#include <iomanip>
#include <filesystem>
#include <vector>
#include <algorithm>

#include "ElapsedTimer.h"

int main() {
    std::string imageDirPath = "../../yolo_test_images/frames";
    bool isSegmentation = true;  // object detection / semantic segmentation
    std::string modelPath = isSegmentation ? "../models/yolov8n-seg.onnx" : "../models/yolov8n.onnx";
    float confThreshold = 0.25f;
    float iouThreshold = 0.45f;
    int inputWidth = 640;
    int inputHeight = 640;

    std::cout << "\n========== YOLOv8 TensorRT Demo ==========" << std::endl;
    std::cout << "Image Dir Path:   " << imageDirPath << std::endl;
    std::cout << "Model Path:       " << modelPath << std::endl;
    std::cout << "Backend:          TensorRT (CUDA)" << std::endl;
    std::cout << "Conf Threshold:   " << confThreshold << std::endl;
    std::cout << "IoU Threshold:    " << iouThreshold << std::endl;
    std::cout << "Input Size:       " << inputWidth << "x" << inputHeight << std::endl;
    std::cout << "============================================\n" << std::endl;

    // Get all jpg files in directory
    std::vector<std::string> jpgFiles;
    namespace fs = std::filesystem;
    try {
        if (!fs::exists(imageDirPath)) {
            std::cerr << "Error: Directory does not exist: " << imageDirPath << std::endl;
            return -1;
        }

        for (const auto& entry : fs::directory_iterator(imageDirPath)) {
            if (entry.is_regular_file()) {
                std::string ext = entry.path().extension().string();
                // Convert to lowercase for comparison
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
                if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") {
                    jpgFiles.push_back(entry.path().string());
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Error reading directory: " << e.what() << std::endl;
        return -1;
    }

    // Sort filenames
    std::sort(jpgFiles.begin(), jpgFiles.end());

    if (jpgFiles.empty()) {
        std::cerr << "Error: No jpg files found in: " << imageDirPath << std::endl;
        return -1;
    }

    std::cout << "Found " << jpgFiles.size() << " jpg files to process." << std::endl;

    try {
        // Create detector
        std::cout << "\nInitializing YOLOv8 TensorRT detector..." << std::endl;
        YOLOv8TRT detector(isSegmentation, modelPath, inputWidth, inputHeight,
                          confThreshold, iouThreshold);

        const int targetIntervalMs = 33;  // target frame interval 33ms
        std::vector<OutputParams> results;

        std::cout << "\nRunning inference on " << jpgFiles.size() << " images..." << std::endl;
        std::cout << "====================================\n" << std::endl;

        double totalDealenceTime = 0.0;
        int successCount = 0;

        // Create visualization window outside loop
        cv::namedWindow("detector.mergeMask()", cv::WINDOW_AUTOSIZE);

        for (size_t idx = 0; idx < jpgFiles.size(); ++idx) {
            auto frameStart = std::chrono::high_resolution_clock::now();

            // Read image
            cv::Mat imageBGR = cv::imread(jpgFiles[idx]);
            if (imageBGR.empty()) {
                std::cerr << "Warning: Could not read image: " << jpgFiles[idx] << std::endl;
                continue;
            }

            // Convert to RGB order immediately
            cv::Mat imageRGB;
            cv::cvtColor(imageBGR, imageRGB, cv::COLOR_BGR2RGB);

            // Execute inference (using RGB image)
            auto dealStart = std::chrono::high_resolution_clock::now();
            bool success = detector.detect(imageRGB, results);

            // Create merged mask for person class
            std::vector<int> personClassIds = {0};  // person class ID is 0
            cv::Mat personMask = detector.mergeMask(results, personClassIds);

            auto dealEnd = std::chrono::high_resolution_clock::now();

            if (!success) {
                std::cerr << "Detection failed for: " << jpgFiles[idx] << std::endl;
                continue;
            }

            successCount++;

            // Calculate processing time
            auto dealDuration = std::chrono::duration_cast<std::chrono::microseconds>(dealEnd - dealStart);
            double dealTimeMs = dealDuration.count() / 1000.0;
            totalDealenceTime += dealTimeMs;

            // Print per-frame processing time
            std::cout << fmt::format("Image {:3d}: {:6.2f} ms ({:6.2f} FPS)\n",
                                     idx + 1, dealTimeMs, 1000.0 / dealTimeMs);

            // Calculate wait time to maintain 33ms interval
            auto frameEnd = std::chrono::high_resolution_clock::now();
            auto frameDuration = std::chrono::duration_cast<std::chrono::milliseconds>(frameEnd - frameStart);
            int remainingTime = targetIntervalMs - frameDuration.count();

            if (remainingTime > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(remainingTime));
            }

            // viz with detector.mergeMask()
            {
            // Create visualization image with merged mask (using BGR image)
            cv::Mat mergeMaskViz = imageBGR.clone();
            cv::Mat colorMask;
            cv::cvtColor(personMask, colorMask, cv::COLOR_GRAY2BGR);
            // Set mask area to green
            colorMask.setTo(cv::Scalar(0, 255, 0), personMask);
            // Overlay on original image
            cv::addWeighted(mergeMaskViz, 0.6, colorMask, 0.4, 0, mergeMaskViz);
            cv::imshow("detector.mergeMask()", mergeMaskViz);
            cv::waitKey(1);
            }
        }

        // Print statistics
        double avgDealenceTime = successCount > 0 ? totalDealenceTime / successCount : 0.0;
        std::cout << "\n========== Statistics ==========" << std::endl;
        std::cout << "Total files:      " << jpgFiles.size() << std::endl;
        std::cout << "Successful:       " << successCount << std::endl;
        std::cout << "Failed:           " << (jpgFiles.size() - successCount) << std::endl;
        std::cout << "Avg:    " << std::fixed << std::setprecision(2)
                  << avgDealenceTime << " ms" << std::endl;
        std::cout << "Avg FPS:          " << std::fixed << std::setprecision(2)
                  << (successCount > 0 ? 1000.0 / avgDealenceTime : 0.0) << std::endl;
        std::cout << "================================\n" << std::endl;


        cv::waitKey(0);
        cv::destroyAllWindows();

        std::cout << "\nDetection completed successfully!" << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
