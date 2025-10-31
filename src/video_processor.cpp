/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of video processing pipeline.
 * Executes complete frame processing from raw input through thresholding,
 * morphology, segmentation, and feature extraction. Generates visualization
 * views for each stage with consistent region coloring across frames.
 */

 #include "video_processor.h"
 #include "threshold.h"
 #include "morphology.h"
 #include "eigenspace.h"
 
 VideoProcessor::VideoProcessor() {}
 
 ProcessedFrame VideoProcessor::process(cv::Mat &frame, 
                                        const ProcessingParameters &params) {
   ProcessedFrame result;
   
   // Step 1: Apply thresholding pipeline
   int threshold_value = params.use_dynamic_threshold ? -1 : params.manual_threshold;
   thresholdPipeline(frame, result.thresholded, params.use_saturation, threshold_value);
   
   // Step 2: Morphological cleanup
   morphCleanup(result.thresholded, result.cleaned, 
                params.morph_close_size, params.morph_open_size);
   
   // Step 3: Connected components segmentation
   cv::Mat stats, centroids;
   result.num_regions = connectedComponents(result.cleaned, result.labels, 
                                            stats, centroids);
   
   // Step 4: Filter regions by minimum area
   int total_pixels = frame.rows * frame.cols;
   int min_region_area = static_cast<int>(total_pixels * params.min_area_percent / 100.0);
   
   std::vector<int> valid_labels;
   filterRegionsByArea(result.labels, stats, min_region_area, valid_labels);
   
   // Step 5: Extract region statistics
   extractRegionStats(result.labels, stats, centroids, valid_labels, 
                      result.region_stats);
   
   // Step 6: Create colored region map with temporal consistency
   createColoredRegionMap(result.labels, valid_labels, result.region_map,
                          &result.region_stats, &color_memory_);
   
   // Step 7: Prepare embeddings for eigenspace classification
   for (const auto &rs : result.region_stats) {
     // Compute orientation
     cv::Moments moments = computeCentralMoments(result.labels, rs.label);
     double angle = computeOrientationAngle(moments);
     cv::RotatedRect obb = computeOrientedBoundingBox(result.labels, rs.label,
                                                       rs.centroid, angle);
     
     // Extract features for baseline classification
     FeatureVector fv;
     extractFeatures(result.labels, rs.label, rs.bbox, rs.centroid, rs.area, fv);
     result.feature_vectors.push_back(fv);
     
     // Prepare embedding image for eigenspace
     float minE1, maxE1, minE2, maxE2;
     computeExtentsFromOBB(obb, minE1, maxE1, minE2, maxE2, 10.0f);
     
     cv::Mat clean_frame;
     createBackgroundRemovedImage(frame, result.labels, rs.label, clean_frame);
     
     cv::Mat embimage;
     prepEmbeddingImage(clean_frame, embimage, rs.centroid.x, rs.centroid.y, angle,
                       minE1, maxE1, minE2, maxE2, 0);
     
     // Ensure canonical orientation (always same side up)
     ensureCanonicalOrientation(embimage);
     
     cv::Mat image_vector;
     prepareForEigenspace(embimage, image_vector);
     
     cv::Mat final_64x64 = image_vector.reshape(1, 64);
     final_64x64.convertTo(final_64x64, CV_8U);
     
     // Store the final prepared 64x64 image for debug visualization
     // This matches what gets saved during training
     result.embedding_debug_images.push_back(final_64x64.clone());
     
     result.prepared_embeddings.push_back(final_64x64);
    }
   
   return result;
 }
 
 cv::Mat VideoProcessor::createFeaturesView(cv::Mat &frame, cv::Mat &labels,
                                            const std::vector<RegionStats> &region_stats,
                                            const std::vector<FeatureVector> &feature_vectors) {
   cv::Mat features_frame = frame.clone();
   
   // Draw features for each region
   for (size_t i = 0; i < region_stats.size() && i < feature_vectors.size(); i++) {
     // Compute orientation
     cv::Moments moments = computeCentralMoments(labels, region_stats[i].label);
     double angle = computeOrientationAngle(moments);
     cv::RotatedRect obb = computeOrientedBoundingBox(labels, region_stats[i].label,
                                                       region_stats[i].centroid, angle);
     
     // Draw orientation axis
     drawOrientationAxis(features_frame, region_stats[i].centroid, angle, 50);
     
     // Draw oriented bounding box
     drawOrientedBoundingBox(features_frame, obb);
     
     // Draw feature values as text
     cv::Point text_pos(region_stats[i].bbox.x, 
                        region_stats[i].bbox.y + region_stats[i].bbox.height + 15);
     FeatureVector fv_copy = feature_vectors[i];
     drawFeatureText(features_frame, fv_copy, text_pos);
   }
   
   return features_frame;
 }
 
 cv::Mat VideoProcessor::createAnnotatedView(cv::Mat &frame,
                                             const std::vector<RegionStats> &region_stats) {
   cv::Mat annotated = frame.clone();
   
   // Draw region information if any regions detected
   if (!region_stats.empty()) {
     std::vector<RegionStats> stats_copy = region_stats;
     drawRegionInfo(annotated, stats_copy, true, true, true);
   }
   
   return annotated;
 }