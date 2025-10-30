/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Custom implementation of thresholding functions WITHOUT OpenCV
 * built-ins for separating objects from background in real-time video.
 * Includes custom Gaussian blur, BGR to grayscale/HSV conversions,
 * ISODATA threshold computation, and saturation enhancement.
 */

 #include "threshold.h"
 #include <algorithm>
 #include <vector>
 #include <cmath>
 #include <random>
 
 /**
  * Generate 1D Gaussian kernel for separable filtering.
  * Uses standard Gaussian formula with automatic sigma calculation.
  * 
  * @param size Kernel size (number of elements)
  * @param sigma Standard deviation (auto-computed if <= 0)
  * @return Vector of normalized kernel weights
  */
 std::vector<float> generateGaussianKernel1D(int size, float sigma) {
   std::vector<float> kernel(size);
   int radius = size / 2;
   float sum = 0.0f;
   
   // Auto-compute sigma if not provided
   if (sigma <= 0) {
     sigma = 0.3f * ((size - 1) * 0.5f - 1) + 0.8f;
   }
   
   // Generate kernel values using Gaussian formula
   for (int i = 0; i < size; i++) {
     int x = i - radius;
     float value = std::exp(-(x * x) / (2.0f * sigma * sigma));
     kernel[i] = value;
     sum += value;
   }
   
   // Normalize so kernel sums to 1.0
   for (int i = 0; i < size; i++) {
     kernel[i] /= sum;
   }
   
   return kernel;
 }
 
 int blurPreprocess(cv::Mat &src, cv::Mat &dst, int kernel_size) {
   // Ensure odd kernel size
   if (kernel_size % 2 == 0) {
     kernel_size++;
   }
   
   std::vector<float> kernel = generateGaussianKernel1D(kernel_size, 0);
   int radius = kernel_size / 2;
   
   cv::Mat temp(src.rows, src.cols, src.type());
   
   // Horizontal pass: apply 1D kernel across rows
   for (int row = 0; row < src.rows; row++) {
     for (int col = 0; col < src.cols; col++) {
       cv::Vec3f sum(0, 0, 0);
       
       // Convolve with horizontal kernel
       for (int k = -radius; k <= radius; k++) {
         int sample_col = col + k;
         sample_col = std::max(0, std::min(src.cols - 1, sample_col));
         
         cv::Vec3b pixel = src.at<cv::Vec3b>(row, sample_col);
         float weight = kernel[k + radius];
         
         for (int c = 0; c < 3; c++) {
           sum[c] += pixel[c] * weight;
         }
       }
       
       // Store intermediate result
       cv::Vec3b result;
       for (int c = 0; c < 3; c++) {
         result[c] = static_cast<uchar>(std::min(255.0f, sum[c]));
       }
       temp.at<cv::Vec3b>(row, col) = result;
     }
   }
   
   // Vertical pass: apply 1D kernel down columns
   dst = cv::Mat(src.rows, src.cols, src.type());
   
   for (int row = 0; row < src.rows; row++) {
     for (int col = 0; col < src.cols; col++) {
       cv::Vec3f sum(0, 0, 0);
       
       // Convolve with vertical kernel
       for (int k = -radius; k <= radius; k++) {
         int sample_row = row + k;
         sample_row = std::max(0, std::min(src.rows - 1, sample_row));
         
         cv::Vec3b pixel = temp.at<cv::Vec3b>(sample_row, col);
         float weight = kernel[k + radius];
         
         for (int c = 0; c < 3; c++) {
           sum[c] += pixel[c] * weight;
         }
       }
       
       // Store final result
       cv::Vec3b result;
       for (int c = 0; c < 3; c++) {
         result[c] = static_cast<uchar>(std::min(255.0f, sum[c]));
       }
       dst.at<cv::Vec3b>(row, col) = result;
     }
   }
   
   return 0;
 }
 
 /**
  * Custom BGR to grayscale conversion WITHOUT OpenCV.
  * Uses ITU-R BT.601 standard: Gray = 0.114*B + 0.587*G + 0.299*R
  * 
  * @param src Input BGR image
  * @param dst Output grayscale image
  * @return 0 on success
  */
 int customBGR2Gray(cv::Mat &src, cv::Mat &dst) {
   dst = cv::Mat(src.rows, src.cols, CV_8UC1);
   
   for (int row = 0; row < src.rows; row++) {
     const cv::Vec3b *src_row = src.ptr<cv::Vec3b>(row);
     uchar *dst_row = dst.ptr<uchar>(row);
     
     for (int col = 0; col < src.cols; col++) {
       float b = src_row[col][0];
       float g = src_row[col][1];
       float r = src_row[col][2];
       
       // Apply standard luminance weights
       float gray = 0.114f * b + 0.587f * g + 0.299f * r;
       
       dst_row[col] = static_cast<uchar>(std::min(255.0f, std::max(0.0f, gray)));
     }
   }
   
   return 0;
 }
 
 /**
  * Custom BGR to HSV conversion WITHOUT OpenCV.
  * Implements standard RGB to HSV color space transformation.
  * 
  * @param src Input BGR image
  * @param dst Output HSV image (H: 0-180, S: 0-255, V: 0-255)
  * @return 0 on success
  */
 int customBGR2HSV(cv::Mat &src, cv::Mat &dst) {
   dst = cv::Mat(src.rows, src.cols, CV_8UC3);
   
   for (int row = 0; row < src.rows; row++) {
     const cv::Vec3b *src_row = src.ptr<cv::Vec3b>(row);
     cv::Vec3b *dst_row = dst.ptr<cv::Vec3b>(row);
     
     for (int col = 0; col < src.cols; col++) {
       // Normalize BGR to [0,1]
       float b = src_row[col][0] / 255.0f;
       float g = src_row[col][1] / 255.0f;
       float r = src_row[col][2] / 255.0f;
       
       float max_val = std::max({r, g, b});
       float min_val = std::min({r, g, b});
       float diff = max_val - min_val;
       
       float h = 0, s = 0, v = 0;
       
       // Compute Value (brightness)
       v = max_val;
       
       // Compute Saturation
       if (max_val > 0) {
         s = diff / max_val;
       }
       
       // Compute Hue
       if (diff > 0) {
         if (max_val == r) {
           h = 60.0f * (g - b) / diff;
           if (h < 0) h += 360.0f;
         } else if (max_val == g) {
           h = 60.0f * (2.0f + (b - r) / diff);
         } else {  // max_val == b
           h = 60.0f * (4.0f + (r - g) / diff);
         }
       }
       
       // Convert to OpenCV HSV format
       dst_row[col][0] = static_cast<uchar>(h / 2.0f);  // H: [0-360] -> [0-180]
       dst_row[col][1] = static_cast<uchar>(s * 255.0f); // S: [0-1] -> [0-255]
       dst_row[col][2] = static_cast<uchar>(v * 255.0f); // V: [0-1] -> [0-255]
     }
   }
   
   return 0;
 }
 
 int computeDynamicThreshold(cv::Mat &src, float sample_fraction) {
   cv::Mat grey;
   
   // Convert to grayscale if needed
   if (src.channels() == 3) {
     customBGR2Gray(src, grey);
   } else {
     grey = src;
   }
   
   // Sample random pixels for efficiency
   int total_pixels = grey.rows * grey.cols;
   int sample_size = static_cast<int>(total_pixels * sample_fraction);
   
   std::vector<int> samples;
   samples.reserve(sample_size);
   
   std::random_device rd;
   std::mt19937 gen(rd());
   std::uniform_int_distribution<> dis_row(0, grey.rows - 1);
   std::uniform_int_distribution<> dis_col(0, grey.cols - 1);
   
   for (int i = 0; i < sample_size; i++) {
     int r = dis_row(gen);
     int c = dis_col(gen);
     samples.push_back(grey.at<uchar>(r, c));
   }
   
   // ISODATA algorithm: k-means with k=2
   float mean1 = 85.0f;   // Initial guess for dark cluster
   float mean2 = 170.0f;  // Initial guess for light cluster
   
   std::vector<int> cluster1, cluster2;
   const int max_iterations = 100;
   const float epsilon = 0.1f;
   
   // Iterate until convergence
   for (int iter = 0; iter < max_iterations; iter++) {
     cluster1.clear();
     cluster2.clear();
     
     // Assignment step: assign each sample to nearest cluster
     for (int val : samples) {
       float dist1 = std::abs(val - mean1);
       float dist2 = std::abs(val - mean2);
       
       if (dist1 < dist2) {
         cluster1.push_back(val);
       } else {
         cluster2.push_back(val);
       }
     }
     
     // Update step: recompute cluster means
     float old_mean1 = mean1;
     float old_mean2 = mean2;
     
     if (!cluster1.empty()) {
       float sum1 = 0;
       for (int val : cluster1) sum1 += val;
       mean1 = sum1 / cluster1.size();
     }
     
     if (!cluster2.empty()) {
       float sum2 = 0;
       for (int val : cluster2) sum2 += val;
       mean2 = sum2 / cluster2.size();
     }
     
     // Check convergence
     if (std::abs(mean1 - old_mean1) < epsilon && 
         std::abs(mean2 - old_mean2) < epsilon) {
       break;
     }
   }
   
   // Threshold is midpoint between cluster means
   int threshold = static_cast<int>((mean1 + mean2) / 2.0);
   
   return threshold;
 }
 
 int enhanceSaturation(cv::Mat &src, cv::Mat &dst, int sat_threshold) {
   dst = src.clone();
   
   cv::Mat hsv;
   customBGR2HSV(src, hsv);
   
   // Darken highly saturated pixels to improve segmentation
   for (int i = 0; i < src.rows; i++) {
     cv::Vec3b *hsv_row = hsv.ptr<cv::Vec3b>(i);
     cv::Vec3b *dst_row = dst.ptr<cv::Vec3b>(i);
     
     for (int j = 0; j < src.cols; j++) {
       int saturation = hsv_row[j][1];
       
       if (saturation > sat_threshold) {
         // Compute darkening factor based on saturation
         float darken_factor = saturation / 255.0;
         darken_factor = 0.5 + (darken_factor * 0.5);
         
         // Apply darkening to all channels
         for (int c = 0; c < 3; c++) {
           dst_row[j][c] = static_cast<uchar>(dst_row[j][c] * (1.0 - darken_factor * 0.3));
         }
       }
     }
   }
   
   return 0;
 }
 
 int applyThreshold(cv::Mat &src, cv::Mat &dst, int threshold) {
   if (src.type() != CV_8UC1) {
     return -1;
   }
   
   dst = cv::Mat(src.rows, src.cols, CV_8UC1);
   
   // Apply inverse binary threshold: darker than threshold becomes white (object)
   for (int row = 0; row < src.rows; row++) {
     const uchar *src_row = src.ptr<uchar>(row);
     uchar *dst_row = dst.ptr<uchar>(row);
     
     for (int col = 0; col < src.cols; col++) {
       uchar pixel_value = src_row[col];
       
       if (pixel_value <= threshold) {
         dst_row[col] = 255;  // Object (white in binary image)
       } else {
         dst_row[col] = 0;    // Background (black in binary image)
       }
     }
   }
   
   return 0;
 }
 
 int thresholdPipeline(cv::Mat &src, cv::Mat &dst, bool use_saturation, 
                       int manual_threshold) {
   cv::Mat processed = src.clone();
   
   // Step 1: Blur preprocessing
   blurPreprocess(src, processed, 5);
   
   // Step 2: Optional saturation enhancement
   if (use_saturation) {
     cv::Mat enhanced;
     enhanceSaturation(processed, enhanced, 50);
     processed = enhanced;
   }
   
   // Step 3: Convert to grayscale
   cv::Mat grey;
   customBGR2Gray(processed, grey);
   
   // Step 4: Determine threshold value
   int threshold_value;
   if (manual_threshold > 0) {
     threshold_value = manual_threshold;
   } else {
     threshold_value = computeDynamicThreshold(grey, 0.0625);
   }
   
   // Step 5: Apply binary threshold
   applyThreshold(grey, dst, threshold_value);
   
   return 0;
 }