/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Video processing pipeline for object recognition.
 * Handles complete frame processing from raw camera input through
 * thresholding, morphological filtering, segmentation, and feature
 * extraction. Provides visualization views for each processing stage.
 */

 #ifndef VIDEO_PROCESSOR_H
 #define VIDEO_PROCESSOR_H
 
 #include <opencv2/opencv.hpp>
 #include <vector>
 #include "features.h"
 #include "segmentation.h"
 
 /**
  * Structure containing adjustable processing parameters.
  * Controls behavior of thresholding, morphology, and segmentation.
  */
 struct ProcessingParameters {
   bool use_saturation = false;       // Enable saturation enhancement
   bool use_dynamic_threshold = true; // Enable ISODATA auto-threshold
   int manual_threshold = 128;        // Manual threshold value (if not dynamic)
   int morph_close_size = 5;          // Closing kernel size for hole filling
   int morph_open_size = 3;           // Opening kernel size for noise removal
   float min_area_percent = 0.5f;     // Minimum region area as % of frame
 };
 
 /**
  * Structure containing all outputs from frame processing.
  * Bundles intermediate and final results for easy access.
  */
 struct ProcessedFrame {
   cv::Mat thresholded;                        // Binary threshold result
   cv::Mat cleaned;                            // Morphologically cleaned
   cv::Mat labels;                             // Region label map
   cv::Mat region_map;                         // Color-coded region visualization
   std::vector<RegionStats> region_stats;      // Region statistics
   std::vector<FeatureVector> feature_vectors; // Extracted features
   std::vector<cv::Mat> prepared_embeddings;   // 64x64 prepared for eigenspace
   std::vector<cv::Mat> embedding_debug_images;  // Debug view of rotated/extracted regions
   int num_regions;                            // Total region count
 };
 
 /**
  * Main video processing class handling frame pipeline.
  * Maintains state for temporal color consistency in region visualization.
  */
 class VideoProcessor {
 public:
   /**
    * Constructor initializing processor state.
    */
   VideoProcessor();
   
   /**
    * Processes single frame through complete pipeline.
    * Applies thresholding, morphology, segmentation, and feature extraction.
    * 
    * Pipeline stages:
    * 1. Thresholding (with optional saturation enhancement)
    * 2. Morphological cleanup (closing + opening)
    * 3. Connected components segmentation
    * 4. Region filtering by area
    * 5. Feature extraction for each region
    * 6. Embedding preparation (64x64 normalized images)
    * 
    * @param frame Input video frame
    * @param params Processing parameters
    * @return ProcessedFrame containing all pipeline outputs
    */
   ProcessedFrame process(cv::Mat &frame, const ProcessingParameters &params);
   
   /**
    * Creates features visualization view.
    * Overlays orientation axes and oriented bounding boxes on frame.
    * Shows feature values as text for each region.
    * 
    * @param frame Input frame
    * @param labels Region label map
    * @param region_stats Region statistics
    * @param feature_vectors Extracted features
    * @return Frame with feature visualizations
    */
   cv::Mat createFeaturesView(cv::Mat &frame, cv::Mat &labels,
                               const std::vector<RegionStats> &region_stats,
                               const std::vector<FeatureVector> &feature_vectors);
   
   /**
    * Creates annotated view with region information.
    * Draws bounding boxes, centroids, and area labels for each region.
    * 
    * @param frame Input frame
    * @param region_stats Region statistics to visualize
    * @return Frame with region annotations
    */
   cv::Mat createAnnotatedView(cv::Mat &frame,
                                const std::vector<RegionStats> &region_stats);
 
 private:
   // Maintains region color consistency across frames by tracking centroids
   std::map<int, std::pair<cv::Point, cv::Vec3b>> color_memory_;
 };
 
 #endif