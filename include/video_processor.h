/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Video processing pipeline for object recognition.
 * Handles thresholding, morphological filtering, segmentation,
 * and feature extraction.
 */

 #ifndef VIDEO_PROCESSOR_H
 #define VIDEO_PROCESSOR_H
 
 #include <opencv2/opencv.hpp>
 #include <vector>
 #include "features.h"
 #include "segmentation.h"
 
 struct ProcessingParameters {
   bool use_saturation = false;
   bool use_dynamic_threshold = true;
   int manual_threshold = 128;
   int morph_close_size = 5;
   int morph_open_size = 3;
   float min_area_percent = 0.5f;
 };
 
 struct ProcessedFrame {
   cv::Mat thresholded;
   cv::Mat cleaned;
   cv::Mat labels;
   cv::Mat region_map;
   std::vector<RegionStats> region_stats;
   std::vector<FeatureVector> feature_vectors;
   std::vector<cv::Mat> prepared_embeddings;
   int num_regions;
 };
 
 class VideoProcessor {
 public:
   VideoProcessor();
   
   ProcessedFrame process(cv::Mat &frame, const ProcessingParameters &params);
   
   cv::Mat createFeaturesView(cv::Mat &frame, cv::Mat &labels,
                               const std::vector<RegionStats> &region_stats,
                               const std::vector<FeatureVector> &feature_vectors);
   
   cv::Mat createAnnotatedView(cv::Mat &frame,
                                const std::vector<RegionStats> &region_stats);
 
 private:
   std::map<int, std::pair<cv::Point, cv::Vec3b>> color_memory_;
 };
 
 #endif