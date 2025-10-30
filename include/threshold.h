/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Thresholding functions for object/background separation.
 * Provides custom implementations without OpenCV built-ins for preprocessing,
 * dynamic threshold calculation using ISODATA, and saturation enhancement.
 */

 #ifndef THRESHOLD_H
 #define THRESHOLD_H
 
 #include <opencv2/opencv.hpp>
 
 /**
  * Applies custom Gaussian blur preprocessing to reduce noise.
  * Uses separable filter implementation for efficiency.
  * 
  * @param src Input color image (CV_8UC3)
  * @param dst Output blurred image (CV_8UC3)
  * @param kernel_size Size of Gaussian kernel (must be odd, e.g., 5, 7, 9)
  * @return 0 on success, -1 on error
  */
 int blurPreprocess(cv::Mat &src, cv::Mat &dst, int kernel_size = 5);
 
 /**
  * Computes dynamic threshold using ISODATA algorithm (k-means with k=2).
  * Samples random pixels and finds two dominant intensity clusters, then
  * returns the midpoint between cluster means as the threshold.
  * 
  * @param src Input image (CV_8UC3 or CV_8UC1)
  * @param sample_fraction Fraction of pixels to sample (default 1/16 = 0.0625)
  * @return Computed threshold value (0-255)
  */
 int computeDynamicThreshold(cv::Mat &src, float sample_fraction = 0.0625);
 
 /**
  * Enhances image by darkening highly saturated pixels.
  * Moves saturated colors away from white background to improve segmentation.
  * 
  * @param src Input color image (CV_8UC3)
  * @param dst Output enhanced image (CV_8UC3)
  * @param sat_threshold Minimum saturation value to enhance (0-255, default 50)
  * @return 0 on success
  */
 int enhanceSaturation(cv::Mat &src, cv::Mat &dst, int sat_threshold = 50);
 
 /**
  * Applies binary threshold to separate object from background.
  * Assumes darker objects on lighter background. Uses inverse binary
  * thresholding where values below threshold become white (object).
  * 
  * @param src Input grayscale image (CV_8UC1)
  * @param dst Output binary image (CV_8UC1, 255=object, 0=background)
  * @param threshold Threshold value (0-255)
  * @return 0 on success, -1 on invalid input
  */
 int applyThreshold(cv::Mat &src, cv::Mat &dst, int threshold);
 
 /**
  * Complete thresholding pipeline with preprocessing.
  * Combines blur, optional saturation enhancement, grayscale conversion,
  * and binary thresholding into a single pipeline.
  * 
  * @param src Input color image (CV_8UC3)
  * @param dst Output binary image (CV_8UC1)
  * @param use_saturation Whether to apply saturation enhancement (default false)
  * @param manual_threshold If > 0, use this value; else compute dynamically
  * @return 0 on success
  */
 int thresholdPipeline(cv::Mat &src, cv::Mat &dst, bool use_saturation = false, 
                       int manual_threshold = -1);
 
 #endif