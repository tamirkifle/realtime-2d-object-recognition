/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 2
 *
 * Purpose: Implementation of thresholding functions for separating
 * objects from background in real-time video processing.
 */

 #include "threshold.h"
 #include <algorithm>
 #include <vector>
 #include <cmath>
 #include <random>
 
 int blurPreprocess(cv::Mat &src, cv::Mat &dst, int kernel_size) {
   if (kernel_size % 2 == 0) {
     kernel_size++;
   }
   
   cv::GaussianBlur(src, dst, cv::Size(kernel_size, kernel_size), 0);
   return 0;
 }
 
 int computeDynamicThreshold(cv::Mat &src, float sample_fraction) {
   cv::Mat grey;
   
   if (src.channels() == 3) {
     cv::cvtColor(src, grey, cv::COLOR_BGR2GRAY);
   } else {
     grey = src;
   }
   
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
   
   cv::Mat sample_mat(samples.size(), 1, CV_32F);
   for (size_t i = 0; i < samples.size(); i++) {
     sample_mat.at<float>(i, 0) = static_cast<float>(samples[i]);
   }
   
   cv::Mat labels, centers;
   cv::kmeans(sample_mat, 2, labels,
              cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 
                              100, 0.1),
              3, cv::KMEANS_PP_CENTERS, centers);
   
   float mean1 = centers.at<float>(0, 0);
   float mean2 = centers.at<float>(1, 0);
   
   int threshold = static_cast<int>((mean1 + mean2) / 2.0);
   
   return threshold;
 }
 
 int enhanceSaturation(cv::Mat &src, cv::Mat &dst, int sat_threshold) {
   dst = src.clone();
   
   cv::Mat hsv;
   cv::cvtColor(src, hsv, cv::COLOR_BGR2HSV);
   
   for (int i = 0; i < src.rows; i++) {
     cv::Vec3b *hsv_row = hsv.ptr<cv::Vec3b>(i);
     cv::Vec3b *dst_row = dst.ptr<cv::Vec3b>(i);
     
     for (int j = 0; j < src.cols; j++) {
       int saturation = hsv_row[j][1];
       
       if (saturation > sat_threshold) {
         float darken_factor = saturation / 255.0;
         darken_factor = 0.5 + (darken_factor * 0.5);
         
         for (int c = 0; c < 3; c++) {
           dst_row[j][c] = static_cast<uchar>(dst_row[j][c] * (1.0 - darken_factor * 0.3));
         }
       }
     }
   }
   
   return 0;
 }
 
 int applyThreshold(cv::Mat &src, cv::Mat &dst, int threshold) {
   cv::threshold(src, dst, threshold, 255, cv::THRESH_BINARY_INV);
   return 0;
 }
 
 int thresholdPipeline(cv::Mat &src, cv::Mat &dst, bool use_saturation, 
                       int manual_threshold) {
   cv::Mat processed = src.clone();
   
   blurPreprocess(src, processed, 5);
   
   if (use_saturation) {
     cv::Mat enhanced;
     enhanceSaturation(processed, enhanced, 50);
     processed = enhanced;
   }
   
   cv::Mat grey;
   cv::cvtColor(processed, grey, cv::COLOR_BGR2GRAY);
   
   int threshold_value;
   if (manual_threshold > 0) {
     threshold_value = manual_threshold;
   } else {
     threshold_value = computeDynamicThreshold(grey, 0.0625);
   }
   
   applyThreshold(grey, dst, threshold_value);
   
   return 0;
 }