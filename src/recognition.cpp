/**
 * Author: Tamir Yirga
 * Date: October 2025
 * CS 5330 Computer Vision - Project 3
 *
 * Purpose: Implementation of nearest-neighbor classification with scaled
 * Euclidean distance. Normalizes features by standard deviation to give
 * equal weight to all dimensions. Provides robust object recognition
 * invariant to rotation, scale, and translation.
 */

 #include "recognition.h"
 #include <cmath>
 #include <algorithm>
 #include <limits>
 
 int computeStandardDeviations(const std::vector<LabeledFeature> &database,
                                std::vector<double> &std_devs) {
   std_devs.clear();
   
   if (database.empty()) {
     return -1;
   }
   
   // Compute mean for each feature
   std::vector<double> means(7, 0.0);
   
   for (const auto &lf : database) {
     means[0] += lf.features.percent_filled;
     means[1] += lf.features.aspect_ratio;
     means[2] += lf.features.hu_moment_1;
     means[3] += lf.features.hu_moment_2;
     means[4] += lf.features.hu_moment_3;
     means[5] += lf.features.compactness;
     means[6] += lf.features.extent;
   }
   
   for (int i = 0; i < 7; i++) {
     means[i] /= database.size();
   }
   
   // Compute variance for each feature
   std::vector<double> variances(7, 0.0);
   
   for (const auto &lf : database) {
     variances[0] += (lf.features.percent_filled - means[0]) * (lf.features.percent_filled - means[0]);
     variances[1] += (lf.features.aspect_ratio - means[1]) * (lf.features.aspect_ratio - means[1]);
     variances[2] += (lf.features.hu_moment_1 - means[2]) * (lf.features.hu_moment_1 - means[2]);
     variances[3] += (lf.features.hu_moment_2 - means[3]) * (lf.features.hu_moment_2 - means[3]);
     variances[4] += (lf.features.hu_moment_3 - means[4]) * (lf.features.hu_moment_3 - means[4]);
     variances[5] += (lf.features.compactness - means[5]) * (lf.features.compactness - means[5]);
     variances[6] += (lf.features.extent - means[6]) * (lf.features.extent - means[6]);
   }
   
   // Compute standard deviation with minimum threshold
   for (int i = 0; i < 7; i++) {
     variances[i] /= database.size();
     double stdev = std::sqrt(variances[i]);
     
     // Prevent division by zero for constant features
     if (stdev < 1e-6) {
       stdev = 1.0;
     }
     std_devs.push_back(stdev);
   }
   
   return 0;
 }
 
 double computeScaledEuclideanDistance(const FeatureVector &f1,
                                       const FeatureVector &f2,
                                       const std::vector<double> &std_devs) {
   if (std_devs.size() != 7) {
     return std::numeric_limits<double>::max();
   }
   
   double sum = 0.0;
   
   // Compute scaled squared differences for each feature
   double diff0 = (f1.percent_filled - f2.percent_filled) / std_devs[0];
   sum += diff0 * diff0;
   
   double diff1 = (f1.aspect_ratio - f2.aspect_ratio) / std_devs[1];
   sum += diff1 * diff1;
   
   double diff2 = (f1.hu_moment_1 - f2.hu_moment_1) / std_devs[2];
   sum += diff2 * diff2;
   
   double diff3 = (f1.hu_moment_2 - f2.hu_moment_2) / std_devs[3];
   sum += diff3 * diff3;
   
   double diff4 = (f1.hu_moment_3 - f2.hu_moment_3) / std_devs[4];
   sum += diff4 * diff4;
   
   double diff5 = (f1.compactness - f2.compactness) / std_devs[5];
   sum += diff5 * diff5;
   
   double diff6 = (f1.extent - f2.extent) / std_devs[6];
   sum += diff6 * diff6;
   
   return std::sqrt(sum);
 }
 
 int classifyNearestNeighbor(const FeatureVector &unknown,
                             const std::vector<LabeledFeature> &database,
                             const std::vector<double> &std_devs,
                             ClassificationResult &result) {
   if (database.empty()) {
     return -1;
   }
   
   double min_distance = std::numeric_limits<double>::max();
   std::string best_label = "";
   
   // Find nearest neighbor by minimum distance
   for (const auto &lf : database) {
     double distance = computeScaledEuclideanDistance(unknown, lf.features, std_devs);
     
     if (distance < min_distance) {
       min_distance = distance;
       best_label = lf.label;
     }
   }
   
   // Package result
   result.label = best_label;
   result.distance = min_distance;
   result.confidence = computeConfidence(min_distance);
   
   return 0;
 }
 
 bool isUnknownObject(double distance, double threshold) {
   return distance > threshold;
 }
 
 double computeConfidence(double distance) {
   // Exponential decay: closer = higher confidence
   return std::exp(-distance);
 }
 
 int findKNearestNeighbors(const FeatureVector &unknown,
                           const std::vector<LabeledFeature> &database,
                           const std::vector<double> &std_devs,
                           int K,
                           std::vector<ClassificationResult> &results) {
   results.clear();
   
   if (database.empty()) {
     return -1;
   }
   
   // Compute distance to all database entries
   std::vector<ClassificationResult> all_results;
   
   for (const auto &lf : database) {
     double distance = computeScaledEuclideanDistance(unknown, lf.features, std_devs);
     
     ClassificationResult cr;
     cr.label = lf.label;
     cr.distance = distance;
     cr.confidence = computeConfidence(distance);
     
     all_results.push_back(cr);
   }
   
   // Sort by distance (ascending)
   std::sort(all_results.begin(), all_results.end(),
             [](const ClassificationResult &a, const ClassificationResult &b) {
               return a.distance < b.distance;
             });
   
   // Return top K results
   int count = std::min(K, static_cast<int>(all_results.size()));
   for (int i = 0; i < count; i++) {
     results.push_back(all_results[i]);
   }
   
   return 0;
 }