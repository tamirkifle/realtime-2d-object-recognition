/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Custom implementation of morphological filtering operations
 * WITHOUT OpenCV built-ins for cleaning binary images. All operations
 * (erosion, dilation, opening, closing) implemented from scratch using
 * basic pixel access and kernel operations.
 */

 #include "morphology.h"
 #include <algorithm>
 
 int erode(cv::Mat &src, cv::Mat &dst, int kernel_size) {
   if (src.type() != CV_8UC1) {
     return -1;
   }
   
   dst = cv::Mat::zeros(src.rows, src.cols, CV_8UC1);
   
   int radius = kernel_size / 2;
   
   // Erosion: output pixel is white only if ALL kernel pixels are white
   for (int row = radius; row < src.rows - radius; row++) {
     for (int col = radius; col < src.cols - radius; col++) {
       
       bool all_white = true;
       
       // Check if all pixels in kernel neighborhood are white
       for (int kr = -radius; kr <= radius; kr++) {
         for (int kc = -radius; kc <= radius; kc++) {
           uchar pixel_value = src.at<uchar>(row + kr, col + kc);
           
           if (pixel_value != 255) {
             all_white = false;
             break;
           }
         }
         if (!all_white) break;
       }
       
       // Set output pixel based on kernel check
       if (all_white) {
         dst.at<uchar>(row, col) = 255;
       }
     }
   }
   
   // Handle borders conservatively (set to black)
   for (int row = 0; row < radius; row++) {
     for (int col = 0; col < src.cols; col++) {
       dst.at<uchar>(row, col) = 0;
       dst.at<uchar>(src.rows - 1 - row, col) = 0;
     }
   }
   for (int col = 0; col < radius; col++) {
     for (int row = 0; row < src.rows; row++) {
       dst.at<uchar>(row, col) = 0;
       dst.at<uchar>(row, src.cols - 1 - col) = 0;
     }
   }
   
   return 0;
 }
 
 int dilate(cv::Mat &src, cv::Mat &dst, int kernel_size) {
   if (src.type() != CV_8UC1) {
     return -1;
   }
   
   dst = cv::Mat::zeros(src.rows, src.cols, CV_8UC1);
   
   int radius = kernel_size / 2;
   
   // Dilation: output pixel is white if ANY kernel pixel is white
   for (int row = radius; row < src.rows - radius; row++) {
     for (int col = radius; col < src.cols - radius; col++) {
       
       bool any_white = false;
       
       // Check if any pixel in kernel neighborhood is white
       for (int kr = -radius; kr <= radius; kr++) {
         for (int kc = -radius; kc <= radius; kc++) {
           uchar pixel_value = src.at<uchar>(row + kr, col + kc);
           
           if (pixel_value == 255) {
             any_white = true;
             break;
           }
         }
         if (any_white) break;
       }
       
       // Set output pixel based on kernel check
       if (any_white) {
         dst.at<uchar>(row, col) = 255;
       }
     }
   }
   
   // Handle borders conservatively (set to black)
   for (int row = 0; row < radius; row++) {
     for (int col = 0; col < src.cols; col++) {
       dst.at<uchar>(row, col) = 0;
       dst.at<uchar>(src.rows - 1 - row, col) = 0;
     }
   }
   for (int col = 0; col < radius; col++) {
     for (int row = 0; row < src.rows; row++) {
       dst.at<uchar>(row, col) = 0;
       dst.at<uchar>(row, src.cols - 1 - col) = 0;
     }
   }
   
   return 0;
 }
 
 int morphOpen(cv::Mat &src, cv::Mat &dst, int kernel_size) {
   cv::Mat temp;
   
   // Opening = Erosion followed by Dilation
   // Removes small noise while preserving object size
   erode(src, temp, kernel_size);
   dilate(temp, dst, kernel_size);
   
   return 0;
 }
 
 int morphClose(cv::Mat &src, cv::Mat &dst, int kernel_size) {
   cv::Mat temp;
   
   // Closing = Dilation followed by Erosion
   // Fills small holes while preserving object size
   dilate(src, temp, kernel_size);
   erode(temp, dst, kernel_size);
   
   return 0;
 }
 
 int morphCleanup(cv::Mat &src, cv::Mat &dst, int close_size, int open_size) {
   cv::Mat temp = src.clone();
   
   // Step 1: Apply closing to fill holes
   if (close_size > 0) {
     morphClose(temp, temp, close_size);
   }
   
   // Step 2: Apply opening to remove noise
   if (open_size > 0) {
     morphOpen(temp, dst, open_size);
   } else {
     dst = temp;
   }
   
   return 0;
 }