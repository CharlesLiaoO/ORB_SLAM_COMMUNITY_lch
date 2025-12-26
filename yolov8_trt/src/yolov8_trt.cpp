#include "yolov8_trt.h"
#include <algorithm>
#include <numeric>
#include <cmath>
#include <fmt/core.h>
#include "ElapsedTimer.h"

YOLOv8TRT::YOLOv8TRT(bool isSegmentation,
                     const std::string& modelPath,
                     int inputWidth,
                     int inputHeight,
                     float confThreshold,
                     float iouThreshold
                     ) :
    stream_(nullptr),
    inputIndex_(-1),
    outputIndex_(-1),
    maskProtoIndex_(-1),
    isSegmentation_(isSegmentation),
    modelPath_(modelPath),
    inputWidth_(inputWidth),
    inputHeight_(inputHeight),
    confThreshold_(confThreshold),
    iouThreshold_(iouThreshold),
    scale_(1.0f),
    padW_(0),
    padH_(0),
    numMaskCoeffs_(32) {

    // Initialize buffers
    for (int i = 0; i < 4; i++) {
        buffers_[i] = nullptr;
    }

    // Initialize TensorRT engine
    initializeEngine();

    // Generate random colors
    srand(time(0));
    for (int i = 0; i < 80; i++) {
        colors_.push_back(cv::Scalar(rand() % 256, rand() % 256, rand() % 256));
    }

    // Default COCO class names
    classNames_ = {
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
        "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
        "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
        "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
        "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
        "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
    };
}

YOLOv8TRT::~YOLOv8TRT() {
    // Release CUDA resources
    for (int i = 0; i < 4; i++) {
        if (buffers_[i]) {
            cudaFree(buffers_[i]);
        }
    }

    if (stream_) {
        cudaStreamDestroy(stream_);
    }
}

void YOLOv8TRT::initializeEngine() {
    try {
        // Try to load existing engine file
        std::string engineFile = modelPath_ + ".engine";

        if (!loadEngineFromFile(engineFile)) {
            std::cout << "Building engine from ONNX model..." << std::endl;
            if (!buildEngineFromONNX()) {
                throw std::runtime_error("Failed to build engine from ONNX");
            }
            // Save engine for next use
            saveEngineToFile(engineFile);
        }

        // Create execution context
        context_.reset(engine_->createExecutionContext());
        if (!context_) {
            throw std::runtime_error("Failed to create execution context");
        }

        // Create CUDA stream
        cudaStreamCreate(&stream_);

        // Get input/output indices and sizes (TensorRT 10.x API)
        int numIOTensors = engine_->getNbIOTensors();

        for (int i = 0; i < numIOTensors; i++) {
            const char* name = engine_->getIOTensorName(i);
            auto dims = engine_->getTensorShape(name);

            size_t size = 1;
            for (int j = 0; j < dims.nbDims; j++) {
                size *= dims.d[j];
            }
            size *= sizeof(float);  // Assume all tensors are float type

            nvinfer1::TensorIOMode ioMode = engine_->getTensorIOMode(name);

            if (ioMode == nvinfer1::TensorIOMode::kINPUT) {
                inputIndex_ = i;
                inputSize_ = size;
                inputData_.resize(size / sizeof(float));
                std::cout << "Input tensor " << i << ": " << name << " [";
                for (int j = 0; j < dims.nbDims; j++) {
                    std::cout << dims.d[j];
                    if (j < dims.nbDims - 1) std::cout << ", ";
                }
                std::cout << "]" << std::endl;
            } else {
                if (outputIndex_ == -1) {
                    outputIndex_ = i;
                    outputSize_ = size;
                    outputData_.resize(size / sizeof(float));
                } else if (isSegmentation_ && maskProtoIndex_ == -1) {
                    maskProtoIndex_ = i;
                    maskProtoSize_ = size;
                    maskProtoData_.resize(size / sizeof(float));
                }
                std::cout << "Output tensor " << i << ": " << name << " [";
                for (int j = 0; j < dims.nbDims; j++) {
                    std::cout << dims.d[j];
                    if (j < dims.nbDims - 1) std::cout << ", ";
                }
                std::cout << "]" << std::endl;
            }

            // Allocate CUDA memory
            cudaMalloc(&buffers_[i], size);
        }

        if (isSegmentation_) {
            std::cout << "Segmentation mode enabled" << std::endl;
            std::cout << "Number of mask coefficients: " << numMaskCoeffs_ << std::endl;
        } else {
            std::cout << "Detection mode (bbox mask generation enabled)" << std::endl;
        }

        std::cout << "TensorRT engine initialized successfully!" << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error initializing TensorRT engine: " << e.what() << std::endl;
        throw;
    }
}

bool YOLOv8TRT::buildEngineFromONNX() {
    // Create builder
    auto builder = std::unique_ptr<nvinfer1::IBuilder>(
        nvinfer1::createInferBuilder(logger_));
    if (!builder) {
        return false;
    }

    // Create network (TensorRT 10.x uses explicit batch by default)
    auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(
        builder->createNetworkV2(0U));
    if (!network) {
        return false;
    }

    // Create ONNX parser
    auto parser = std::unique_ptr<nvonnxparser::IParser>(
        nvonnxparser::createParser(*network, logger_));
    if (!parser) {
        return false;
    }

    // Parse ONNX model
    if (!parser->parseFromFile(modelPath_.c_str(),
        static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        std::cerr << "Failed to parse ONNX file" << std::endl;
        return false;
    }

    // Create builder configuration
    auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(
        builder->createBuilderConfig());
    if (!config) {
        return false;
    }

    // Set memory pool size (1GB) - TensorRT 10.x API
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);

    // Enable FP16 mode if supported
    if (builder->platformHasFastFp16()) {
        config->setFlag(nvinfer1::BuilderFlag::kFP16);
        std::cout << "FP16 mode enabled" << std::endl;
    }

    // Build serialized network - TensorRT 10.x API
    std::cout << "Building TensorRT engine... This may take a while..." << std::endl;
    auto serializedModel = std::unique_ptr<nvinfer1::IHostMemory>(
        builder->buildSerializedNetwork(*network, *config));

    if (!serializedModel) {
        std::cerr << "Failed to build serialized network" << std::endl;
        return false;
    }

    // Create runtime and deserialize engine
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    engine_.reset(runtime_->deserializeCudaEngine(
        serializedModel->data(), serializedModel->size()));

    if (!engine_) {
        std::cerr << "Failed to deserialize engine" << std::endl;
        return false;
    }

    std::cout << "Engine built successfully" << std::endl;
    return true;
}

bool YOLOv8TRT::loadEngineFromFile(const std::string& engineFile) {
    std::ifstream file(engineFile, std::ios::binary);
    if (!file.good()) {
        return false;
    }

    file.seekg(0, file.end);
    size_t size = file.tellg();
    file.seekg(0, file.beg);

    std::vector<char> engineData(size);
    file.read(engineData.data(), size);
    file.close();

    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    engine_.reset(runtime_->deserializeCudaEngine(engineData.data(), size));

    if (!engine_) {
        return false;
    }

    std::cout << "Loaded engine from file: " << engineFile << std::endl;
    return true;
}

bool YOLOv8TRT::saveEngineToFile(const std::string& engineFile) {
    if (!engine_) {
        return false;
    }

    auto serialized = std::unique_ptr<nvinfer1::IHostMemory>(
        engine_->serialize());

    std::ofstream file(engineFile, std::ios::binary);
    if (!file.good()) {
        return false;
    }

    file.write(reinterpret_cast<const char*>(serialized->data()),
               serialized->size());
    file.close();

    std::cout << "Saved engine to file: " << engineFile << std::endl;
    return true;
}

cv::Mat YOLOv8TRT::letterBox(const cv::Mat& image, cv::Size newShape,
                             cv::Scalar color, bool auto_, bool scaleFill,
                             bool scaleUp, int stride) {
    cv::Size shape = image.size();
    float r = std::min((float)newShape.height / (float)shape.height,
                      (float)newShape.width / (float)shape.width);

    if (!scaleUp) {
        r = std::min(r, 1.0f);
    }

    int newUnpad[2] = {(int)std::round((float)shape.width * r),
                       (int)std::round((float)shape.height * r)};

    auto dw = (float)(newShape.width - newUnpad[0]);
    auto dh = (float)(newShape.height - newUnpad[1]);

    if (auto_) {
        dw = (float)((int)dw % stride);
        dh = (float)((int)dh % stride);
    } else if (scaleFill) {
        dw = 0.0f;
        dh = 0.0f;
        newUnpad[0] = newShape.width;
        newUnpad[1] = newShape.height;
    }

    dw /= 2.0f;
    dh /= 2.0f;

    // Save scale parameters
    scale_ = r;
    padW_ = (int)std::round(dw);
    padH_ = (int)std::round(dh);

    cv::Mat result;
    if (shape.width != newUnpad[0] || shape.height != newUnpad[1]) {
        cv::resize(image, result, cv::Size(newUnpad[0], newUnpad[1]));
    } else {
        result = image.clone();
    }

    int top = (int)std::round(dh - 0.1f);
    int bottom = (int)std::round(dh + 0.1f);
    int left = (int)std::round(dw - 0.1f);
    int right = (int)std::round(dw + 0.1f);

    cv::copyMakeBorder(result, result, top, bottom, left, right,
                      cv::BORDER_CONSTANT, color);

    return result;
}

void YOLOv8TRT::preprocessImage(const cv::Mat& image, std::vector<float>& inputTensor) {
    // LetterBox processing
    cv::Mat resizedImage = letterBox(image, cv::Size(inputWidth_, inputHeight_));

    // Normalize to [0, 1] and convert to CHW format
    cv::Mat floatImage;
    resizedImage.convertTo(floatImage, CV_32FC3, 1.0f / 255.0f);

    // Fill input tensor (CHW format)
    inputTensor.resize(inputWidth_ * inputHeight_ * 3);
    std::vector<cv::Mat> channels(3);
    cv::split(floatImage, channels);

    for (int c = 0; c < 3; c++) {
        std::memcpy(inputTensor.data() + c * inputWidth_ * inputHeight_,
                   channels[c].data,
                   inputWidth_ * inputHeight_ * sizeof(float));
    }
}

float YOLOv8TRT::calculateIoU(const cv::Rect& box1, const cv::Rect& box2) {
    int x1 = std::max(box1.x, box2.x);
    int y1 = std::max(box1.y, box2.y);
    int x2 = std::min(box1.x + box1.width, box2.x + box2.width);
    int y2 = std::min(box1.y + box1.height, box2.y + box2.height);

    int intersectionArea = std::max(0, x2 - x1) * std::max(0, y2 - y1);
    int box1Area = box1.width * box1.height;
    int box2Area = box2.width * box2.height;
    int unionArea = box1Area + box2Area - intersectionArea;

    return static_cast<float>(intersectionArea) / static_cast<float>(unionArea);
}

std::vector<int> YOLOv8TRT::nms(const std::vector<OutputParams>& proposals, float iouThreshold) {
    // Create index array
    std::vector<int> indices(proposals.size());
    for (size_t i = 0; i < indices.size(); i++) {
        indices[i] = i;
    }

    // Sort indices by confidence
    std::sort(indices.begin(), indices.end(),
              [&proposals](int a, int b) {
                  return proposals[a].confidence > proposals[b].confidence;
              });

    std::vector<bool> suppressed(proposals.size(), false);

    for (size_t i = 0; i < indices.size(); i++) {
        int idx_i = indices[i];
        if (suppressed[idx_i]) continue;

        for (size_t j = i + 1; j < indices.size(); j++) {
            int idx_j = indices[j];
            if (suppressed[idx_j]) continue;

            if (proposals[idx_i].id == proposals[idx_j].id) {
                float iou = calculateIoU(proposals[idx_i].box, proposals[idx_j].box);
                if (iou > iouThreshold) {
                    suppressed[idx_j] = true;
                }
            }
        }
    }

    std::vector<int> result;
    for (int idx : indices) {
        if (!suppressed[idx]) {
            result.push_back(idx);
        }
    }

    return result;
}

void YOLOv8TRT::generateMask(const cv::Mat& maskProposals, const cv::Mat& maskProtos,
                             OutputParams& output, const cv::Size& originalSize,
                             float maskThreshold) {
    // maskProposals: [32] - mask coefficients
    // maskProtos: [32, 160, 160] - mask prototypes
    // Generate final mask through matrix multiplication

    int maskHeight = maskProtos.rows / numMaskCoeffs_;  // 160

    // Reshape maskProtos to [32, 160*160]
    cv::Mat protos = maskProtos.reshape(1, numMaskCoeffs_);

    // Calculate maskProposals * maskProtos
    cv::Mat matmulRes = (maskProposals * protos).t();
    cv::Mat maskMat = matmulRes.reshape(1, maskHeight);

    // Sigmoid activation
    cv::Mat mask;
    cv::exp(-maskMat, mask);
    mask = 1.0 / (1.0 + mask);

    // Scale to input image size
    cv::resize(mask, mask, cv::Size(inputWidth_, inputHeight_));

    // Crop to original image area (remove padding)
    cv::Rect roi(padW_, padH_,
                inputWidth_ - 2 * padW_,
                inputHeight_ - 2 * padH_);
    mask = mask(roi);

    // Scale to original size
    cv::resize(mask, mask, originalSize);

    // Crop to bbox area (with boundary check)
    cv::Rect imageRect(0, 0, originalSize.width, originalSize.height);
    cv::Rect temp_rect = output.box & imageRect;  // Ensure bbox is within image bounds

    if (temp_rect.width <= 0 || temp_rect.height <= 0) {
        output.boxMask = cv::Mat();
        return;
    }

    mask = mask(temp_rect);

    // Binarize mask in bbox area
    cv::threshold(mask, mask, maskThreshold, 1.0, cv::THRESH_BINARY);
    mask.convertTo(output.boxMask, CV_8UC1, 255.0);
}

void YOLOv8TRT::postprocessResults(const cv::Mat& originalImage,
                                   std::vector<OutputParams>& results) {
    // Get output data
    const float* rawOutput = outputData_.data();

    // YOLOv8 output format:
    // Detection: [1, 84, 8400] - 84 = 4(bbox) + 80(classes)
    // Segmentation: [1, 116, 8400] - 116 = 4(bbox) + 80(classes) + 32(mask coeffs)
    int numDetections = 8400;
    int numClasses = 80;
    int maskCoeffsOffset = 0;

    if (isSegmentation_) {
        maskCoeffsOffset = 4 + numClasses;  // Mask coefficients start from column 84
    }

    std::vector<OutputParams> proposals;
    std::vector<std::vector<float>> maskCoeffs;  // Store mask coefficients

    // Parse detection results
    for (int i = 0; i < numDetections; i++) {
        // Get maximum class probability
        float maxClassProb = 0.0f;
        int maxClassId = -1;

        for (int c = 0; c < numClasses; c++) {
            float classProb = rawOutput[(c + 4) * numDetections + i];
            if (classProb > maxClassProb) {
                maxClassProb = classProb;
                maxClassId = c;
            }
        }

        // Confidence filtering
        if (maxClassProb < confThreshold_) continue;

        // Get bbox coordinates (cx, cy, w, h)
        float cx = rawOutput[0 * numDetections + i];
        float cy = rawOutput[1 * numDetections + i];
        float w = rawOutput[2 * numDetections + i];
        float h = rawOutput[3 * numDetections + i];

        // Convert to (x1, y1, x2, y2)
        float x1 = cx - w / 2.0f;
        float y1 = cy - h / 2.0f;

        // Map coordinates back to original image
        x1 = (x1 - padW_) / scale_;
        y1 = (y1 - padH_) / scale_;
        w = w / scale_;
        h = h / scale_;

        // Boundary check
        x1 = std::max(0.0f, std::min(x1, (float)originalImage.cols));
        y1 = std::max(0.0f, std::min(y1, (float)originalImage.rows));
        w = std::min(w, (float)originalImage.cols - x1);
        h = std::min(h, (float)originalImage.rows - y1);

        OutputParams result;
        result.id = maxClassId;
        result.confidence = maxClassProb;
        result.box = cv::Rect((int)x1, (int)y1, (int)w, (int)h);

        proposals.push_back(result);

        // Save mask coefficients (if segmentation model)
        if (isSegmentation_) {
            std::vector<float> maskCoeff(numMaskCoeffs_);
            for (int k = 0; k < numMaskCoeffs_; k++) {
                maskCoeff[k] = rawOutput[(maskCoeffsOffset + k) * numDetections + i];
            }
            maskCoeffs.push_back(maskCoeff);
        }
    }

    // NMS - return retained indices
    std::vector<int> nmsIndices = nms(proposals, iouThreshold_);

    // Build final output based on NMS results
    std::vector<OutputParams> finalResults;
    cv::Rect imageRect(0, 0, originalImage.cols, originalImage.rows);

    for (int idx : nmsIndices) {
        OutputParams result = proposals[idx];
        result.box = result.box & imageRect;  // Ensure bbox is within image bounds
        finalResults.push_back(result);
    }

    // Generate mask
    if (isSegmentation_ && maskProtoIndex_ != -1 && !nmsIndices.empty()) {
        // Segmentation model: generate fine mask using mask prototypes
        const float* protoData = maskProtoData_.data();

        int protoH = 160;
        int protoW = 160;
        int protoC = 32;

        // Convert to cv::Mat [32*160, 160]
        cv::Mat maskProtos(protoC * protoH, protoW, CV_32F);
        std::memcpy(maskProtos.data, protoData, protoC * protoH * protoW * sizeof(float));

        // Generate mask for each detection after NMS
        for (size_t i = 0; i < nmsIndices.size(); i++) {
            int idx = nmsIndices[i];
            cv::Mat maskCoeffMat(1, numMaskCoeffs_, CV_32F, maskCoeffs[idx].data());
            generateMask(maskCoeffMat, maskProtos, finalResults[i],
                        originalImage.size(), 0.5f);
        }
    } else if (!isSegmentation_ && !nmsIndices.empty()) {
        // Detection model: generate rectangular mask for each bbox
        for (size_t i = 0; i < nmsIndices.size(); i++) {
            cv::Rect box = finalResults[i].box;
            if (box.width > 0 && box.height > 0) {
                finalResults[i].boxMask = cv::Mat(box.size(), CV_8UC1, cv::Scalar(255));
            }
        }
    }

    results = finalResults;
}

// Input image is RGB color image or grayscale
bool YOLOv8TRT::detect(const cv::Mat& image, std::vector<OutputParams>& results) {
    try {
        // Compatible with grayscale images: convert grayscale to RGB if input is grayscale
        cv::Mat img3c = image;
        if (image.channels() == 1) {
            cv::cvtColor(image, img3c, cv::COLOR_GRAY2RGB);
        } else if (image.channels() != 3) {
            std::cerr << fmt::format("Unsupported image format. Expected 1-channel (grayscale) or 3-channel (RGB) image, got {} channels\n", image.channels());
            return false;
        }

        // Save image size
        lastImageSize_ = img3c.size();

        // Preprocessing
        preprocessImage(img3c, inputData_);

        // Copy input data to GPU
        cudaMemcpyAsync(buffers_[inputIndex_], inputData_.data(),
                       inputSize_, cudaMemcpyHostToDevice, stream_);

        // Set tensor address (TensorRT 10.x API)
        int numIOTensors = engine_->getNbIOTensors();
        for (int i = 0; i < numIOTensors; i++) {
            const char* tensorName = engine_->getIOTensorName(i);
            context_->setTensorAddress(tensorName, buffers_[i]);
        }

        // Execute inference (TensorRT 10.x API)
        context_->enqueueV3(stream_);

        // Copy output data back to CPU
        cudaMemcpyAsync(outputData_.data(), buffers_[outputIndex_],
                       outputSize_, cudaMemcpyDeviceToHost, stream_);

        if (isSegmentation_ && maskProtoIndex_ != -1) {
            cudaMemcpyAsync(maskProtoData_.data(), buffers_[maskProtoIndex_],
                           maskProtoSize_, cudaMemcpyDeviceToHost, stream_);
        }

        // Synchronize stream
        cudaStreamSynchronize(stream_);

        // Post-processing
        postprocessResults(image, results);

        return true;

    } catch (const std::exception& e) {
        std::cerr << "Error during inference: " << e.what() << std::endl;
        return false;
    }
}

void YOLOv8TRT::setClassNames(const std::vector<std::string>& names) {
    classNames_ = names;
}

std::string YOLOv8TRT::getClassName(int id) const {
    if (id >= 0 && id < static_cast<int>(classNames_.size())) {
        return classNames_[id];
    }
    return "Unknown";
}

void YOLOv8TRT::printResults(const std::vector<OutputParams>& results) const {
    std::cout << "\n========== Detection Results ==========" << std::endl;
    std::cout << "Total detections: " << results.size() << std::endl;
    std::cout << "========================================" << std::endl;

    for (size_t i = 0; i < results.size(); i++) {
        const auto& result = results[i];
        std::cout << "\n[Detection " << i + 1 << "]" << std::endl;
        std::cout << "  Class ID:    " << result.id << std::endl;
        std::cout << "  Class Name:  " << getClassName(result.id) << std::endl;
        std::cout << "  Confidence:  " << std::fixed << std::setprecision(3)
                  << result.confidence << std::endl;
        std::cout << "  BBox:        x=" << result.box.x
                  << ", y=" << result.box.y
                  << ", w=" << result.box.width
                  << ", h=" << result.box.height << std::endl;

        if (!result.boxMask.empty()) {
            std::cout << "  Mask:        " << result.boxMask.size() << std::endl;
        }

        if (!result.keyPoints.empty()) {
            std::cout << "  KeyPoints:   " << result.keyPoints.size() << " points" << std::endl;
        }
    }
    std::cout << "========================================\n" << std::endl;
}

void YOLOv8TRT::drawResults(cv::Mat& image, const std::vector<OutputParams>& results, const std::vector<int>& maskClassIds) {
    cv::Mat mask = image.clone();

    for (const auto& result : results) {
        // Get color
        cv::Scalar color = colors_[result.id % colors_.size()];

        // Draw bounding box
        cv::rectangle(image, result.box, color, 2);

        // Check if mask should be displayed for this class
        bool showMask = maskClassIds.empty();  // Empty list means show all masks
        if (!showMask) {
            for (int classId : maskClassIds) {
                if (result.id == classId) {
                    showMask = true;
                    break;
                }
            }
        }

        // If there is a mask and it should be displayed, apply mask to image (only within bbox area)
        if (showMask && !result.boxMask.empty()) {
            mask(result.box).setTo(color, result.boxMask);
        }

        // Draw label
        std::string label = getClassName(result.id) + " " +
                          std::to_string(result.confidence).substr(0, 4);

        int baseLine;
        cv::Size labelSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                             0.5, 1, &baseLine);

        int top = std::max(result.box.y, labelSize.height);
        cv::rectangle(image,
                     cv::Point(result.box.x, top - labelSize.height),
                     cv::Point(result.box.x + labelSize.width, top + baseLine),
                     color, cv::FILLED);

        cv::putText(image, label,
                   cv::Point(result.box.x, top),
                   cv::FONT_HERSHEY_SIMPLEX, 0.5,
                   cv::Scalar(255, 255, 255), 1);
    }

    // Overlay mask on original image (0.3/0.7 weight makes contour color darker)
    cv::addWeighted(image, 0.3, mask, 0.7, 0, image);
}

cv::Mat YOLOv8TRT::mergeMask(const std::vector<OutputParams>& results,
                             const std::vector<int>& class_ids) {
    // Use last processed image size
    if (lastImageSize_.width <= 0 || lastImageSize_.height <= 0) {
        return cv::Mat();  // If there is no valid image size, return empty mask
    }

    // Create empty merged mask (all black)
    cv::Mat mergedMask = cv::Mat::zeros(lastImageSize_, CV_8UC1);

    // Iterate through all detection results
    for (const auto& result : results) {
        // Check if it is the specified class
        bool isTargetClass = false;
        for (int class_id : class_ids) {
            if (result.id == class_id) {
                isTargetClass = true;
                break;
            }
        }

        // If it is target class and has mask, merge it into the total mask
        if (isTargetClass && !result.boxMask.empty()) {
            // result.box has been clipped to image bounds in postprocessResults
            // result.boxMask size matches result.box
            cv::Mat roi = mergedMask(result.box);
            cv::bitwise_or(roi, result.boxMask, roi);
        }
    }

    return mergedMask;
}
