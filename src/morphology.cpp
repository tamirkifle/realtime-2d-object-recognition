/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Implementation of morphological filtering operations.
 * Uses OpenCV's efficient morphological operations with configurable
 * structuring elements.
 */

 #include "morphology.h"

 int erode(cv::Mat &src, cv::Mat &dst, int kernel_size) {
   cv::Mat kernel = cv::getStructuringElement(
     cv::MORPH_RECT, 
     cv::Size(kernel_size, kernel_size)
   );
   
   cv::erode(src, dst, kernel);
   return 0;
 }
 
 int dilate(cv::Mat &src, cv::Mat &dst, int kernel_size) {
   cv::Mat kernel = cv::getStructuringElement(
     cv::MORPH_RECT, 
     cv::Size(kernel_size, kernel_size)
   );
   
   cv::dilate(src, dst, kernel);
   return 0;
 }
 
 int morphOpen(cv::Mat &src, cv::Mat &dst, int kernel_size) {
   cv::Mat kernel = cv::getStructuringElement(
     cv::MORPH_RECT, 
     cv::Size(kernel_size, kernel_size)
   );
   
   cv::morphologyEx(src, dst, cv::MORPH_OPEN, kernel);
   return 0;
 }
 
 int morphClose(cv::Mat &src, cv::Mat &dst, int kernel_size) {
   cv::Mat kernel = cv::getStructuringElement(
     cv::MORPH_RECT, 
     cv::Size(kernel_size, kernel_size)
   );
   
   cv::morphologyEx(src, dst, cv::MORPH_CLOSE, kernel);
   return 0;
 }
 
 int morphCleanup(cv::Mat &src, cv::Mat &dst, int close_size, int open_size) {
   cv::Mat temp = src.clone();
   
   if (close_size > 0) {
     morphClose(temp, temp, close_size);
   }
   
   if (open_size > 0) {
     morphOpen(temp, dst, open_size);
   } else {
     dst = temp;
   }
   
   return 0;
 }