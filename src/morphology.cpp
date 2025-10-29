/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Custom implementation of morphological filtering operations
 * WITHOUT OpenCV for cleaning binary images.
 * Includes erosion, dilation, opening, closing from scratch.
 */

 #include "morphology.h"
 #include <algorithm>
 
 /**
  * CUSTOM IMPLEMENTATION: Morphological erosion WITHOUT OpenCV
  * Erosion shrinks white regions by checking if all kernel pixels are white
  */
 int erode(cv::Mat &src, cv::Mat &dst, int kernel_size) {
   // Validate input
   if (src.type() != CV_8UC1) {
     return -1;
   }
   
   // Create output image (initialize to all black)
   dst = cv::Mat::zeros(src.rows, src.cols, CV_8UC1);
   
   // Calculate kernel radius
   int radius = kernel_size / 2;
   
   // CUSTOM EROSION: For each pixel in the image
   for (int row = radius; row < src.rows - radius; row++) {
     for (int col = radius; col < src.cols - radius; col++) {
       
       // Check if all pixels in the kernel neighborhood are white (255)
       bool all_white = true;
       
       // Scan the kernel area
       for (int kr = -radius; kr <= radius; kr++) {
         for (int kc = -radius; kc <= radius; kc++) {
           // Get pixel value in the neighborhood
           uchar pixel_value = src.at<uchar>(row + kr, col + kc);
           
           // If any pixel in kernel area is black, erosion fails
           if (pixel_value != 255) {
             all_white = false;
             break;
           }
         }
         if (!all_white) break;
       }
       
       // Set output pixel: white only if all kernel pixels were white
       if (all_white) {
         dst.at<uchar>(row, col) = 255;
       }
       // Otherwise dst pixel stays 0 (black) from initialization
     }
   }
   
   // Handle borders by copying them as-is (conservative approach)
   for (int row = 0; row < radius; row++) {
     for (int col = 0; col < src.cols; col++) {
       dst.at<uchar>(row, col) = 0;  // Top border
       dst.at<uchar>(src.rows - 1 - row, col) = 0;  // Bottom border
     }
   }
   for (int col = 0; col < radius; col++) {
     for (int row = 0; row < src.rows; row++) {
       dst.at<uchar>(row, col) = 0;  // Left border
       dst.at<uchar>(row, src.cols - 1 - col) = 0;  // Right border
     }
   }
   
   return 0;
 }
 
 /**
  * CUSTOM IMPLEMENTATION: Morphological dilation WITHOUT OpenCV
  * Dilation grows white regions by setting pixel white if any kernel pixel is white
  */
 int dilate(cv::Mat &src, cv::Mat &dst, int kernel_size) {
   // Validate input
   if (src.type() != CV_8UC1) {
     return -1;
   }
   
   // Create output image (initialize to all black)
   dst = cv::Mat::zeros(src.rows, src.cols, CV_8UC1);
   
   // Calculate kernel radius
   int radius = kernel_size / 2;
   
   // CUSTOM DILATION: For each pixel in the image
   for (int row = radius; row < src.rows - radius; row++) {
     for (int col = radius; col < src.cols - radius; col++) {
       
       // Check if any pixel in the kernel neighborhood is white (255)
       bool any_white = false;
       
       // Scan the kernel area
       for (int kr = -radius; kr <= radius; kr++) {
         for (int kc = -radius; kc <= radius; kc++) {
           // Get pixel value in the neighborhood
           uchar pixel_value = src.at<uchar>(row + kr, col + kc);
           
           // If any pixel in kernel area is white, dilation succeeds
           if (pixel_value == 255) {
             any_white = true;
             break;
           }
         }
         if (any_white) break;
       }
       
       // Set output pixel: white if any kernel pixel was white
       if (any_white) {
         dst.at<uchar>(row, col) = 255;
       }
       // Otherwise dst pixel stays 0 (black) from initialization
     }
   }
   
   // Handle borders conservatively (keep as black)
   for (int row = 0; row < radius; row++) {
     for (int col = 0; col < src.cols; col++) {
       dst.at<uchar>(row, col) = 0;  // Top border
       dst.at<uchar>(src.rows - 1 - row, col) = 0;  // Bottom border
     }
   }
   for (int col = 0; col < radius; col++) {
     for (int row = 0; row < src.rows; row++) {
       dst.at<uchar>(row, col) = 0;  // Left border
       dst.at<uchar>(row, src.cols - 1 - col) = 0;  // Right border
     }
   }
   
   return 0;
 }
 
 /**
  * CUSTOM IMPLEMENTATION: Morphological opening (erosion then dilation)
  * Removes small noise while preserving object size
  */
 int morphOpen(cv::Mat &src, cv::Mat &dst, int kernel_size) {
   cv::Mat temp;
   
   // Opening = Erosion followed by Dilation
   // First erode to remove small noise
   erode(src, temp, kernel_size);
   
   // Then dilate to restore object size
   dilate(temp, dst, kernel_size);
   
   return 0;
 }
 
 /**
  * CUSTOM IMPLEMENTATION: Morphological closing (dilation then erosion)
  * Fills small holes while preserving object size
  */
 int morphClose(cv::Mat &src, cv::Mat &dst, int kernel_size) {
   cv::Mat temp;
   
   // Closing = Dilation followed by Erosion
   // First dilate to fill holes
   dilate(src, temp, kernel_size);
   
   // Then erode to restore object size
   erode(temp, dst, kernel_size);
   
   return 0;
 }
 
 /**
  * Complete morphological cleanup pipeline using custom operations
  * Strategy: Closing to fill holes, then opening to remove noise
  */
 int morphCleanup(cv::Mat &src, cv::Mat &dst, int close_size, int open_size) {
   cv::Mat temp = src.clone();
   
   // Apply closing if requested (fill holes)
   if (close_size > 0) {
     morphClose(temp, temp, close_size);
   }
   
   // Apply opening if requested (remove noise)
   if (open_size > 0) {
     morphOpen(temp, dst, open_size);
   } else {
     dst = temp;
   }
   
   return 0;
 }