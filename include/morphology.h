/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Morphological filtering operations for cleaning binary images.
 * Includes erosion, dilation, opening, closing, and custom cleanup pipeline.
 */

 #ifndef MORPHOLOGY_H
 #define MORPHOLOGY_H
 
 #include <opencv2/opencv.hpp>
 
 /**
  * Performs morphological erosion (shrinking)
  * Removes small noise and thin protrusions
  * @param src Input binary image (CV_8UC1)
  * @param dst Output eroded image (CV_8UC1)
  * @param kernel_size Size of structuring element (e.g., 3, 5, 7)
  * @return 0 on success
  */
 int erode(cv::Mat &src, cv::Mat &dst, int kernel_size = 3);
 
 /**
  * Performs morphological dilation (growing)
  * Fills small holes and gaps
  * @param src Input binary image (CV_8UC1)
  * @param dst Output dilated image (CV_8UC1)
  * @param kernel_size Size of structuring element (e.g., 3, 5, 7)
  * @return 0 on success
  */
 int dilate(cv::Mat &src, cv::Mat &dst, int kernel_size = 3);
 
 /**
  * Performs morphological opening (erosion then dilation)
  * Removes small noise while preserving object size
  * @param src Input binary image (CV_8UC1)
  * @param dst Output opened image (CV_8UC1)
  * @param kernel_size Size of structuring element
  * @return 0 on success
  */
 int morphOpen(cv::Mat &src, cv::Mat &dst, int kernel_size = 3);
 
 /**
  * Performs morphological closing (dilation then erosion)
  * Fills small holes while preserving object size
  * @param src Input binary image (CV_8UC1)
  * @param dst Output closed image (CV_8UC1)
  * @param kernel_size Size of structuring element
  * @return 0 on success
  */
 int morphClose(cv::Mat &src, cv::Mat &dst, int kernel_size = 3);
 
 /**
  * Complete morphological cleanup pipeline
  * Strategy: Closing to fill holes, then opening to remove noise
  * @param src Input binary image (CV_8UC1)
  * @param dst Output cleaned image (CV_8UC1)
  * @param close_size Kernel size for closing operation (0 to skip)
  * @param open_size Kernel size for opening operation (0 to skip)
  * @return 0 on success
  */
 int morphCleanup(cv::Mat &src, cv::Mat &dst, int close_size = 5, int open_size = 3);
 
 #endif