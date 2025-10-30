/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Custom morphological filtering operations for cleaning binary images.
 * All operations implemented from scratch without OpenCV morphology functions.
 * Includes erosion, dilation, opening, closing, and cleanup pipeline.
 */

 #ifndef MORPHOLOGY_H
 #define MORPHOLOGY_H
 
 #include <opencv2/opencv.hpp>
 
 /**
  * Performs custom morphological erosion (shrinking operation).
  * Sets output pixel to white only if all pixels in kernel are white.
  * Removes small noise and thin protrusions from objects.
  * 
  * @param src Input binary image (CV_8UC1, 255=white, 0=black)
  * @param dst Output eroded image (CV_8UC1)
  * @param kernel_size Size of structuring element (e.g., 3, 5, 7)
  * @return 0 on success, -1 on invalid input
  */
 int erode(cv::Mat &src, cv::Mat &dst, int kernel_size = 3);
 
 /**
  * Performs custom morphological dilation (growing operation).
  * Sets output pixel to white if any pixel in kernel is white.
  * Fills small holes and gaps in objects.
  * 
  * @param src Input binary image (CV_8UC1, 255=white, 0=black)
  * @param dst Output dilated image (CV_8UC1)
  * @param kernel_size Size of structuring element (e.g., 3, 5, 7)
  * @return 0 on success, -1 on invalid input
  */
 int dilate(cv::Mat &src, cv::Mat &dst, int kernel_size = 3);
 
 /**
  * Performs morphological opening (erosion followed by dilation).
  * Removes small noise while preserving object size.
  * Good for eliminating salt noise and small bright artifacts.
  * 
  * @param src Input binary image (CV_8UC1)
  * @param dst Output opened image (CV_8UC1)
  * @param kernel_size Size of structuring element
  * @return 0 on success
  */
 int morphOpen(cv::Mat &src, cv::Mat &dst, int kernel_size = 3);
 
 /**
  * Performs morphological closing (dilation followed by erosion).
  * Fills small holes while preserving object size.
  * Good for eliminating pepper noise and small dark gaps.
  * 
  * @param src Input binary image (CV_8UC1)
  * @param dst Output closed image (CV_8UC1)
  * @param kernel_size Size of structuring element
  * @return 0 on success
  */
 int morphClose(cv::Mat &src, cv::Mat &dst, int kernel_size = 3);
 
 /**
  * Complete morphological cleanup pipeline.
  * Applies closing (fill holes) followed by opening (remove noise).
  * This order works well for objects with internal holes and external noise.
  * 
  * @param src Input binary image (CV_8UC1)
  * @param dst Output cleaned image (CV_8UC1)
  * @param close_size Kernel size for closing operation (0 to skip)
  * @param open_size Kernel size for opening operation (0 to skip)
  * @return 0 on success
  */
 int morphCleanup(cv::Mat &src, cv::Mat &dst, int close_size = 5, int open_size = 3);
 
 #endif